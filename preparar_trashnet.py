"""Descarga, audita y prepara el conjunto de datos TrashNet."""

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
from PIL import Image, ImageChops, ImageOps, ImageStat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
ARCHIVE = DATASET / "dataset-resized.zip"
SOURCE = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
ARCHIVE_SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_TO_ID = {label: index for index, label in enumerate(CLASSES)}
SEED = 42
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
MAX_HASH_DISTANCE = 8
MAX_COLOR_DIFFERENCE = 4


@dataclass
class Photo:
    path: str
    label: str
    size: tuple[int, int]
    file_hash: str
    pixel_hash: str
    visual_hash: int
    thumbnail: Image.Image


def sha256_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def download_and_extract():
    DATASET.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        with TemporaryDirectory(dir=DATASET) as temp_dir:
            temp_zip = Path(temp_dir) / ARCHIVE.name
            with urlopen(SOURCE, timeout=60) as response, temp_zip.open("wb") as output:
                copyfileobj(response, output)
            if sha256_file(temp_zip) != ARCHIVE_SHA256:
                raise ValueError("SHA-256 inesperado para la descarga de TrashNet.")
            temp_zip.replace(ARCHIVE)
    if sha256_file(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError(f"SHA-256 inesperado para {ARCHIVE}.")

    with ZipFile(ARCHIVE) as archive:
        members = []
        for member in archive.infolist():
            relative = PurePosixPath(member.filename)
            if (len(relative.parts) == 3 and relative.parts[0] == "dataset-resized"
                    and relative.suffix.lower() == ".jpg"):
                members.append((member, relative))
        if {path.parts[1] for _, path in members} != set(CLASSES):
            raise ValueError("El ZIP debe contener las seis clases de TrashNet.")

        for member, relative in members:
            target = DATASET / relative.parts[1] / relative.name
            if target.exists():
                continue
            target.parent.mkdir(exist_ok=True)
            temporary = target.with_suffix(".part")
            temporary.write_bytes(archive.read(member))
            temporary.replace(target)


def visual_signature(image):
    gray = image.convert("L").resize((9, 9), Image.Resampling.LANCZOS)
    pixels = gray.load()
    bits = [
        pixels[x, y] > pixels[x + 1, y] for y in range(8) for x in range(8)
    ] + [
        pixels[x, y] > pixels[x, y + 1] for y in range(8) for x in range(8)
    ]
    return int("".join("1" if bit else "0" for bit in bits), 2)


def scan():
    labels = {path.name for path in DATASET.iterdir() if path.is_dir()}
    if labels != set(CLASSES):
        raise ValueError(f"Directorios de clase inesperados en dataset/: {sorted(labels)}")
    photos, issues = [], []
    found = Counter()
    for label in CLASSES:
        for path in sorted((DATASET / label).iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            found[label] += 1
            relative = path.relative_to(ROOT).as_posix()
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    size = image.size
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                pixels = sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes())
                thumbnail = rgb.resize((32, 32), Image.Resampling.LANCZOS)
                photos.append(Photo(relative, label, size, sha256_file(path),
                                    pixels.hexdigest(), visual_signature(rgb), thumbnail))
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                issues.append((relative, label, "damaged", "", str(error)))
    return photos, issues, found


def deduplicate(photos):
    neighbors = defaultdict(set)
    matches = Counter()
    for first, second in combinations(photos, 2):
        if first.file_hash == second.file_hash or first.pixel_hash == second.pixel_hash:
            kind = "exact"
        elif (first.visual_hash ^ second.visual_hash).bit_count() <= MAX_HASH_DISTANCE:
            diff = ImageChops.difference(first.thumbnail, second.thumbnail)
            if sum(ImageStat.Stat(diff).mean) / 3 > MAX_COLOR_DIFFERENCE:
                continue
            kind = "visual"
        else:
            continue
        matches[kind] += 1
        neighbors[first.path].add(second.path)
        neighbors[second.path].add(first.path)

    by_path = {photo.path: photo for photo in photos}
    seen, clean, issues = set(), [], []
    for photo in photos:
        if photo.path in seen:
            continue
        group = {photo.path}
        pending = [photo.path]
        while pending:
            new_paths = neighbors.get(pending.pop(), set()) - group
            group.update(new_paths)
            pending.extend(new_paths)
        seen.update(group)

        conflict = len({by_path[path].label for path in group}) > 1
        if not conflict:
            clean.append(photo)
            group.remove(photo.path)
        for path in sorted(group):
            reason = "conflicting_labels" if conflict else "duplicate"
            reference = photo.path if not conflict else ""
            issues.append((path, by_path[path].label, reason, reference, "; ".join(sorted(neighbors[path]))))
    return clean, issues, matches


def allocate(counts, size):
    """Distribuye un total por clase mediante el método de restos mayores."""
    total = sum(counts.values())
    quotas = {label: divmod(counts[label] * size, total) for label in CLASSES}
    allocation = {label: quotas[label][0] for label in CLASSES}
    order = sorted(CLASSES, key=lambda label: quotas[label][1], reverse=True)
    for label in order[:size - sum(allocation.values())]:
        allocation[label] += 1
    return allocation


def split_photos(photos):
    by_label = {label: [photo for photo in photos if photo.label == label] for label in CLASSES}
    counts = {label: len(items) for label, items in by_label.items()}
    train_size = round(len(photos) * 0.70)
    val_size = round(len(photos) * 0.15)
    train_counts = allocate(counts, train_size)
    remainder = {label: counts[label] - train_counts[label] for label in CLASSES}
    val_counts = allocate(remainder, val_size)
    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(SEED)
    for label, items in by_label.items():
        rng.shuffle(items)
        train_end = train_counts[label]
        val_end = train_end + val_counts[label]
        splits["train"].extend(items[:train_end])
        splits["val"].extend(items[train_end:val_end])
        splits["test"].extend(items[val_end:])

    combined = [photo for items in splits.values() for photo in items]
    for field in ("path", "file_hash", "pixel_hash"):
        if len({getattr(photo, field) for photo in combined}) != len(photos):
            raise ValueError(f"Solapamiento o cobertura incompleta al verificar {field}.")
    for name, items in splits.items():
        if {photo.label for photo in items} != set(CLASSES):
            raise ValueError(f"Faltan clases en {name}.")
        rng.shuffle(items)
    return splits


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def write_analysis(report_dir, photos, splits, found, issues, split_counts):
    valid = Counter(photo.label for photo in photos)
    usable = sum(split_counts.values(), Counter())
    total_usable = sum(usable.values())
    damaged = Counter(row[1] for row in issues if row[2] == "damaged")
    rows = []
    for label in CLASSES:
        sizes = Counter(photo.size for photo in photos if photo.label == label)
        formatted_sizes = "; ".join(f"{w}x{h}: {n}" for (w, h), n in sorted(sizes.items()))
        rows.append([label, CLASS_TO_ID[label], found[label], valid[label], damaged[label],
                     valid[label] - usable[label], usable[label], f"{usable[label] / total_usable:.4%}",
                     formatted_sizes, *(counts[label] for counts in split_counts.values())])
    write_csv(report_dir / "class_stats.csv",
              ("label", "class_id", "found", "valid", "damaged", "removed_as_duplicates",
               "usable", "usable_percentage", "dimensions_counts", "train", "val", "test"), rows)
    write_csv(report_dir / "integrity.csv",
              ("path", "label", "issue", "retained_path", "details"), sorted(issues))

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.bar(CLASSES, [usable[label] for label in CLASSES], color="#236D76")
    ax.bar_label(bars, padding=4)
    ax.set_ylim(0, max(usable.values()) * 1.15)
    ax.set(ylabel="Imágenes", title="TrashNet · Distribución de imágenes utilizables")
    fig.savefig(report_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(6, 3, figsize=(8, 12), layout="constrained")
    rng = random.Random(SEED)
    for label, row in zip(CLASSES, axes):
        examples = rng.sample([photo for photo in splits["train"] if photo.label == label], 3)
        for ax, photo in zip(row, examples):
            with Image.open(ROOT / photo.path) as image:
                ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
            ax.set_title(f"{label} · {Path(photo.path).name}", fontsize=10)
            ax.axis("off")
    fig.savefig(report_dir / "class_examples.png", dpi=150)
    plt.close(fig)


def write_config(split_counts):
    train = split_counts["train"]
    total = sum(train.values())
    config = {
        "framework": ["PyTorch", "Torchvision"],
        "dataset": {
            "paths_relative_to": "project_root",
            "splits": {name: f"splits/{name}.csv" for name in split_counts},
            "target_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "class_to_id": CLASS_TO_ID,
        },
        "input_size": [224, 224],
        "pretrained_weights": {
            "dataset": "ImageNet-1K",
            "mobilenet_v3_large": "MobileNet_V3_Large_Weights.IMAGENET1K_V1",
            "efficientnet_b0": "EfficientNet_B0_Weights.IMAGENET1K_V1",
            "resnet50": "ResNet50_Weights.IMAGENET1K_V1",
        },
        "normalization": {
            "color_mode": "RGB",
            "scale_to_unit_interval": True,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "batch_size": 32,
        "epochs": 10,
        "seed": SEED,
        "optimizer": {"name": "AdamW", "learning_rate": 0.0001},
        "loss": {
            "name": "CrossEntropyLoss",
            "weight_source": "splits/train.csv",
            "weight_formula": "N_train / (number_of_classes * N_train_class)",
            "weights_by_class_id": [total / (len(CLASSES) * train[label]) for label in CLASSES],
        },
        "transforms": {
            "train_augmentation": [
                {"name": "RandomResizedCrop", "size": [224, 224], "scale": [0.8, 1.0],
                 "interpolation": "from_pretrained_weights"},
                {"name": "RandomHorizontalFlip", "p": 0.5},
            ],
            "val": "weights.transforms()",
            "test": "weights.transforms()",
        },
        "early_stopping": {"patience": 3, "monitor": "val_f1_macro", "mode": "max"},
        "selection_metric": "val_f1_macro",
        "additional_metrics": ["accuracy", "precision_per_class", "recall_per_class", "f1_per_class"],
        "test_usage": "final_evaluation_only",
    }
    (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main():
    download_and_extract()
    photos, issues, found = scan()
    clean, duplicates, matches = deduplicate(photos)
    issues.extend(duplicates)
    if not clean:
        raise ValueError("No se encontraron imágenes utilizables.")
    splits = split_photos(clean)
    split_counts = {name: Counter(photo.label for photo in items) for name, items in splits.items()}

    split_dir = ROOT / "splits"
    report_dir = ROOT / "reports"
    split_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    for name, items in splits.items():
        write_csv(split_dir / f"{name}.csv", ("path", "label", "class_id"),
                  ((photo.path, photo.label, CLASS_TO_ID[photo.label]) for photo in items))
    write_analysis(report_dir, photos, splits, found, issues, split_counts)
    write_config(split_counts)

    print(f"Encontradas: {sum(found.values())}. Validas: {len(photos)}. Utilizables: {len(clean)}.")
    print(f"Danadas: {sum(found.values()) - len(photos)}. Exclusiones por duplicados: {len(duplicates)}.")
    print(f"Pares exactos: {matches['exact']}. Pares visuales: {matches['visual']}.")
    print("Dimensiones:", dict(Counter(photo.size for photo in photos)))
    for name, counts in split_counts.items():
        print(f"{name}: {sum(counts.values())} {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
