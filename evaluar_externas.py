"""Reproduce la evaluación externa con el manifiesto cerrado y los pesos locales."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image, ImageChops, ImageStat
import torch

from entrenar_analista2 import MODELS, ROOT, classification_metrics, digest, protocol_signature, save_csv, save_json
from evaluar_trashnet import matrix_report
from inferencia import LABELS, classify, load_model, open_image
from preparar_trashnet import DATASET, MAX_COLOR_DIFFERENCE, MAX_HASH_DISTANCE, visual_signature
from resultados import active_results

OUT = ROOT / "reports/external_validation"
PHOTOS = ROOT / "external_photos"
LEVELS = ("baja", "media", "alta")
OOD = ("organico", "mezcla", "no_residuo")
THRESHOLD = .60
USER_AGENT = "TrashNetAI-Academic-Evaluation/1.0 (https://github.com/RubenFC1/TrashNet-Computer-Vision)"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def download_missing(rows, photos=PHOTOS):
    photos.mkdir(exist_ok=True)
    for row in rows:
        target = photos / row["filename"]
        if target.is_file():
            continue
        url = row["download_url"]
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in {"upload.wikimedia.org", "thumb.wikimedia.org"}:
            raise ValueError(f"Origen de descarga inesperado: {url}")
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=30) as response:
            data = response.read()
        temporary = target.with_suffix(".part")
        temporary.write_bytes(data)
        if digest(temporary) != row["sha256"]:
            raise ValueError(f"La descarga difiere de la imagen evaluada: {target.name}")
        temporary.replace(target)


def fingerprint(path):
    image = open_image(path)
    return (digest(path), visual_signature(image), image.resize((32, 32), Image.Resampling.LANCZOS))


def matches(first, second):
    if first[0] == second[0]:
        return "sha256"
    if (first[1] ^ second[1]).bit_count() <= MAX_HASH_DISTANCE:
        diff = ImageChops.difference(first[2], second[2])
        if sum(ImageStat.Stat(diff).mean) / 3 <= MAX_COLOR_DIFFERENCE:
            return "visual"
    return None


def audit(rows):
    official = sorted(DATASET.glob("*/*.jpg"))
    if len(official) != 2527:
        raise ValueError("Se esperan las 2527 imágenes de la extracción oficial para cotejar duplicados.")
    external = [(r["id"], fingerprint(PHOTOS / r["filename"])) for r in rows]
    if any(fingerprint_[0] != row["sha256"] for row, (_, fingerprint_) in zip(rows, external)):
        raise ValueError("Alguna imagen cambió respecto del manifiesto.")
    if any(matches(a, b) for (_, a), (_, b) in combinations(external, 2)):
        raise ValueError("El cotejo detectó un duplicado interno.")
    nearest = dict.fromkeys((identifier for identifier, _ in external), 128)
    for path in official:
        source = fingerprint(path)
        for identifier, sample in external:
            nearest[identifier] = min(nearest[identifier], (source[1] ^ sample[1]).bit_count())
            if method := matches(sample, source):
                raise ValueError(f"Posible duplicado ({method}) entre {identifier} y {path}.")
    save_csv(OUT / "cotejo_duplicados.csv", ("id", "min_hamming_dhash128", "coincidencias"),
             [{"id": key, "min_hamming_dhash128": value, "coincidencias": 0} for key, value in nearest.items()])


def validate_manifest(rows):
    known = Counter((row["expected"], row["difficulty"]) for row in rows if not row["outside"])
    outside = Counter(row["outside"] for row in rows if row["outside"])
    if (known != Counter({(label, level): 2 for label in LABELS for level in LEVELS})
            or outside != Counter(dict.fromkeys(OOD, 2)) or len({row["id"] for row in rows}) != 42
            or any(row["outside"] and (row["expected"] or row["difficulty"]) for row in rows)):
        raise ValueError("El manifiesto no contiene la distribución fijada.")
    for row in rows:
        if row["filename"] != Path(row["filename"]).name:
            raise ValueError("Nombre de fotografía inválido.")


def evaluate(rows, run, photos=PHOTOS, *, config_path=None, model_names=None):
    original = config_path is None
    config_path = config_path or ROOT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    signature = protocol_signature(ROOT, config_path)
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    if original and selection["selected_model"] != "resnet50":
        raise ValueError("La entrega activa debe ser la selección final de ResNet-50.")
    if selection.get("protocol") != signature:
        raise ValueError("La entrega no coincide con el protocolo solicitado.")
    torch.set_num_threads(4)
    images = [open_image(photos / r["filename"]) for r in rows]
    all_predictions = []
    for name in model_names or MODELS:
        checkpoint = run / "models" / f"{name}.pt"
        if digest(checkpoint) != selection["models"][name]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint distinto al seleccionado en Colab: {name}")
        model, transform, _ = load_model(checkpoint, config, name, signature)
        classify(images[0], model, transform)  # Calentamiento de CPU fuera de cronometraje.
        for row, image in zip(rows, images):
            start = perf_counter()
            scores = classify(image, model, transform)
            latency = 1000 * (perf_counter() - start)
            predicted = max(scores, key=scores.get)
            all_predictions.append(
                {key: row[key] for key in ("id", "filename", "expected", "difficulty", "outside")}
                | {"model": name, "predicted": predicted, "confidence": scores[predicted],
                   "correct": "" if row["outside"] else predicted == row["expected"],
                   "low_confidence": scores[predicted] < THRESHOLD, "inference_ms": round(latency, 3)}
                | {f"p_{label}": p for label, p in scores.items()})
        del model
    return all_predictions


def chart(summary, difficulties):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    x = np.arange(len(summary))
    names = ["MobileNetV3-Large", "EfficientNet-B0", "ResNet-50"]
    for axis, metric, title in zip(axes, ("accuracy", "f1_macro"), ("Exactitud", "F1 macro")):
        for shift, key, label in ((-.18, "trashnet", "TrashNet · prueba (378)"),
                                  (.18, "external", "Externa · conocidas (36)")):
            bars = axis.bar(x + shift, [r[f"{key}_{metric}"] for r in summary], .36, label=label)
            axis.bar_label(bars, labels=[f"{bar.get_height():.1%}" for bar in bars], padding=3)
        axis.set(xticks=x, xticklabels=names, ylim=(0, 1.12), title=title)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.savefig(OUT / "comparativa.png", dpi=140)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for model, name in zip(MODELS, names):
        axis.plot(LEVELS, [r["accuracy"] for r in difficulties if r["model"] == model], "o-", label=name)
    axis.set(ylim=(0, 1.05), xlabel="Dificultad · 12 fotos por nivel", ylabel="Exactitud")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend()
    fig.savefig(OUT / "por_dificultad.png", dpi=140)
    plt.close(fig)


def report(predictions, run):
    save_csv(OUT / "predicciones.csv", predictions[0].keys(), predictions)
    outside = [p for p in predictions if p["outside"]]
    save_csv(OUT / "fuera_de_alcance.csv", predictions[0].keys(), outside)
    summary, difficulty, per_class = [], [], []
    for name in MODELS:
        known = [p for p in predictions if p["model"] == name and not p["outside"]]
        metric = classification_metrics([LABELS.index(p["expected"]) for p in known],
                                        [LABELS.index(p["predicted"]) for p in known], LABELS)
        official = json.loads((run / "reports" / name / "test.json").read_text(encoding="utf-8"))
        summary.append({"model": name, "external_n": len(known),
                        "external_correct": sum(p["correct"] for p in known), "trashnet_n": official["n_samples"],
                        **{f"{scope}_{key}": values[key] for scope, values in
                           (("external", metric), ("trashnet", official)) for key in ("accuracy", "f1_macro")}})
        for level in LEVELS:
            group = [p for p in known if p["difficulty"] == level]
            correct = sum(p["correct"] for p in group)
            difficulty.append({"model": name, "difficulty": level, "n": len(group), "correct": correct,
                               "accuracy": correct / len(group)})
        per_class.extend({"model": name, **row} for row in metric["per_class"])
        matrix_report(OUT, f"confusion_{name}", metric["confusion_matrix"], normalized=False)
    for file, rows in (("comparativa.csv", summary), ("por_dificultad.csv", difficulty),
                       ("por_categoria.csv", per_class)):
        save_csv(OUT / file, rows[0].keys(), rows)
    chart(summary, difficulty)


def evidence_report(predictions, sources):
    selected = [p for p in predictions if p["model"] == "resnet50"]
    captions = {
        "Aciertos": [p for p in selected if not p["outside"] and p["predicted"] == p["expected"]],
        "Errores": [p for p in selected if not p["outside"] and p["predicted"] != p["expected"]],
        "Fuera de alcance": [p for p in selected if p["outside"]],
    }
    sources = {row["id"]: row for row in sources}
    folder = OUT / "evidencias"
    folder.mkdir(exist_ok=True)
    report = ["# Evidencia visual de ResNet-50", "",
              "Estas son las versiones reducidas descargadas de Wikimedia Commons. Cada fotografía mantiene "
              "su licencia y la atribución indicada. La selección para ilustrar el informe se hizo después de "
              "evaluar las 42 fotos fijadas, sin retirar ninguna del conjunto.", ""]
    for title, items in captions.items():
        report.extend((f"## {title}", ""))
        taken = set()
        for p in sorted(items, key=lambda v: -float(v["confidence"])):
            group = p["expected"] or p["id"]
            if group in taken:
                continue
            taken.add(group)
            source = sources[p["id"]]
            photo = source["filename"]
            copyfile(PHOTOS / photo, folder / photo)
            expected = p["expected"] or p["outside"]
            alert = "sí" if float(p["confidence"]) < THRESHOLD else "no"
            report.extend((f"### {p['id']} · {expected} → {p['predicted']}", "",
                           f"![{source['visual_notes_before_inference']}](evidencias/{photo})", "",
                           f"Probabilidad máxima {float(p['confidence']):.1%} · Aviso {alert}. "
                           f"Foto de {source['author']}. [Archivo de Commons]({source['source_page']}) · "
                           f"[{source['license']}]({source['license_url']})", ""))
    (OUT / "evidencias.md").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descargar", action="store_true", help="Descarga las fotos faltantes del manifiesto.")
    args = parser.parse_args()
    manifest = OUT / "fuentes.csv"
    rows = read_csv(manifest)
    validate_manifest(rows)
    if args.descargar:
        download_missing(rows)
    audit(rows)
    run = active_results()
    if run is None:
        raise ValueError("Importa primero la entrega final de Colab.")
    predictions = evaluate(rows, run)
    report(predictions, run)
    evidence_report(predictions, rows)
    save_json(OUT / "ejecucion.json", {"manifest_sha256": digest(manifest), "device": "cpu",
              "torch": str(torch.__version__), "threads": 4, "warning_threshold": THRESHOLD,
              "completed_utc": datetime.now(timezone.utc).isoformat(),
              "inference_timing": "transformación, forward y softmax; excluye lectura y calentamiento"})


if __name__ == "__main__":
    main()
