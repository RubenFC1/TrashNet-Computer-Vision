"""Entrenador común de MobileNetV3-Large, EfficientNet-B0 y ResNet-50.

No existe una opción para evaluar test: se reserva para la evaluación final.
Ejemplo: python entrenar_analista2.py --model efficientnet_b0 --epochs 1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
RUN_SCHEMA = 1
MODELS = {
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
    "resnet50": (models.resnet50, models.ResNet50_Weights),
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def protocol_signature(root, config=None, include_test=False):
    config = config or root / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    splits = ("train", "val", "test") if include_test else ("train", "val")
    return {"config": text_digest(config), **{
        name: text_digest(resolve_inside(root, cfg["dataset"]["splits"][name])) for name in splits}}


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_csv(path, fieldnames, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_inside(root, relative):
    relative = Path(relative)
    target = (root / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to(root.resolve()):
        raise ValueError(f"Ruta fuera del proyecto: {relative}")
    return target


def read_split(root, csv_path, class_to_id):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["path", "label", "class_id"]:
            raise ValueError(f"Columnas inesperadas en {csv_path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Partición vacía: {csv_path}")
    seen = set()
    for row in rows:
        row["class_id"] = int(row["class_id"])
        if class_to_id.get(row["label"]) != row["class_id"]:
            raise ValueError(f"Etiqueta e id inconsistentes: {row}")
        path = resolve_inside(root, row["path"])
        if path in seen:
            raise ValueError(f"Imagen repetida en {csv_path}: {row['path']}")
        seen.add(path)
        if not path.is_file():
            raise FileNotFoundError(f"Falta {path}. Ejecuta descargar_datos_analista2.py")
    if {row["class_id"] for row in rows} != set(class_to_id.values()):
        raise ValueError(f"Faltan clases en {csv_path}")
    return rows


def load_protocol(config_path, model_name):
    config_path = Path(config_path).resolve()
    root = config_path.parent
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    mapping = cfg["dataset"]["class_to_id"]
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("class_id debe ser consecutivo desde cero.")
    if cfg["dataset"]["paths_relative_to"] != "project_root":
        raise ValueError("Se requieren rutas relativas a la raíz.")
    if cfg["optimizer"]["name"] != "AdamW" or cfg["loss"]["name"] != "CrossEntropyLoss":
        raise ValueError("El entrenador implementa AdamW y CrossEntropyLoss.")
    if (cfg["selection_metric"] != "val_f1_macro"
            or cfg["early_stopping"]["monitor"] != "val_f1_macro"
            or cfg["early_stopping"]["mode"] != "max"):
        raise ValueError("La selección debe maximizar val_f1_macro.")
    if cfg["test_usage"] != "final_evaluation_only":
        raise ValueError("Test debe permanecer reservado.")
    # Deliberadamente solo train y val; no se abre el archivo test.csv.
    split_paths = {name: resolve_inside(root, cfg["dataset"]["splits"][name]) for name in ("train", "val")}
    if resolve_inside(root, cfg["loss"]["weight_source"]) != split_paths["train"]:
        raise ValueError("Los pesos deben calcularse únicamente con train.csv.")
    if cfg["loss"]["weight_formula"] != "N_train / (number_of_classes * N_train_class)":
        raise ValueError("Fórmula de pesos de clase no soportada.")
    rows = {name: read_split(root, path, mapping) for name, path in split_paths.items()}
    train_paths = {resolve_inside(root, row["path"]) for row in rows["train"]}
    val_paths = {resolve_inside(root, row["path"]) for row in rows["val"]}
    if train_paths & val_paths:
        raise ValueError("Fuga de datos: entrenamiento y validación comparten rutas.")
    counts = np.bincount([r["class_id"] for r in rows["train"]], minlength=len(mapping))
    class_weights = len(rows["train"]) / (len(mapping) * counts.astype(float))
    if not np.allclose(class_weights, cfg["loss"]["weights_by_class_id"], rtol=1e-6):
        raise ValueError("Los conteos de train.csv no coinciden con los pesos de config.json.")
    weights = pretrained_weights(cfg, model_name)
    eval_transform = weights.transforms()
    normal = cfg["normalization"]
    if (normal["color_mode"] != "RGB" or not normal["scale_to_unit_interval"]
            or normal["mean"] != eval_transform.mean or normal["std"] != eval_transform.std):
        raise ValueError("Normalización incompatible con los pesos preentrenados.")
    crop_size = eval_transform.crop_size
    if crop_size * 2 != cfg["input_size"] and crop_size != cfg["input_size"]:
        raise ValueError("El tamaño de entrada no coincide con weights.transforms().")
    if cfg["transforms"]["val"] != "weights.transforms()":
        raise ValueError("Validación debe utilizar weights.transforms().")
    augmentation = cfg["transforms"]["train_augmentation"]
    if [step["name"] for step in augmentation] != ["RandomResizedCrop", "RandomHorizontalFlip"]:
        raise ValueError("Secuencia de aumentos no soportada.")
    crop, flip = augmentation
    if crop["size"] != cfg["input_size"] or crop["interpolation"] != "from_pretrained_weights":
        raise ValueError("Recorte incompatible con el protocolo.")
    train_steps = [
        transforms.RandomResizedCrop(crop["size"], scale=tuple(crop["scale"]),
                                     interpolation=eval_transform.interpolation, antialias=True),
        transforms.RandomHorizontalFlip(p=flip["p"]),
    ]
    additional = cfg.get("generalization_augmentation")
    if additional:
        color, geometry = additional["color"], additional["geometry"]
        blur = additional["blur"]
        fill = [128, 128, 128]
        train_steps += [
            transforms.RandomApply([transforms.ColorJitter(
                brightness=color["brightness"], contrast=color["contrast"],
                saturation=color["saturation"])], p=color["p"]),
            transforms.RandomApply([transforms.RandomChoice([
                transforms.RandomRotation(geometry["rotation_degrees"],
                                          interpolation=eval_transform.interpolation, fill=fill),
                transforms.RandomPerspective(distortion_scale=geometry["distortion_scale"], p=1,
                                             interpolation=eval_transform.interpolation, fill=fill),
            ])], p=geometry["p"]),
            transforms.RandomApply([transforms.GaussianBlur(blur["kernel_size"], tuple(blur["sigma"]))],
                                   p=blur["p"]),
        ]
    train_steps.append(transforms.ToTensor())
    if additional:
        erase = additional["occlusion"]
        train_steps.append(transforms.RandomErasing(p=erase["p"], scale=tuple(erase["scale"]),
                                                   ratio=tuple(erase["ratio"]), value=normal["mean"]))
    train_steps.append(transforms.Normalize(normal["mean"], normal["std"]))
    train_transform = transforms.Compose(train_steps)
    return cfg, root, rows, class_weights, weights, train_transform, eval_transform, split_paths


def pretrained_weights(cfg, model_name):
    _, enum = MODELS[model_name]
    if cfg["pretrained_weights"][model_name] != f"{enum.__name__}.IMAGENET1K_V1":
        raise ValueError(f"Pesos ImageNet incompatibles para {model_name}.")
    return enum.IMAGENET1K_V1


class TrashNetDataset(Dataset):
    def __init__(self, root, rows, transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, row["class_id"], row["path"]


def build_model(name, weights, classes):
    model = MODELS[name][0](weights=weights)
    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    # Ajuste fino completo. No congelamos capas de manera implícita.
    return model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=torch.cuda.is_available())


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def classification_metrics(targets, predictions, class_names):
    n = len(class_names)
    matrix = np.zeros((n, n), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    tp = matrix.diagonal().astype(float)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(n), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(n), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n), where=precision + recall != 0)
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "f1_macro": float(f1.mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "n_samples": int(matrix.sum()),
        "per_class": [{"class_id": i, "class": label, "precision": float(precision[i]),
                       "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
                      for i, label in enumerate(class_names)],
        "confusion_matrix": matrix.tolist(),
        "zero_division": 0,
    }


def run_epoch(model, loader, criterion, device, class_names, optimizer=None, progress=None, scaler=None):
    training = optimizer is not None
    amp = training and scaler is not None and scaler.is_enabled()
    model.train(training)
    total_loss = total_weight = 0.0
    targets, predictions, records = [], [], []
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch, (images, labels, paths) in enumerate(loader, 1):
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
            # Igual que CrossEntropyLoss(weight=..., reduction='mean'), pero
            # acumulamos numerador/denominador para informar bien la pérdida global.
            loss_sum = criterion(logits.float(), labels)
            denominator = criterion.weight[labels].sum()
            loss = loss_sum / denominator
            if not torch.isfinite(loss):
                raise FloatingPointError("Pérdida no finita; se detuvo el experimento.")
            if amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            elif training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss_sum.detach())
            total_weight += float(denominator)
            predicted = logits.detach().argmax(dim=1)
            targets.extend(labels.cpu().tolist())
            predictions.extend(predicted.cpu().tolist())
            if not training:
                probabilities = logits.detach().softmax(dim=1).cpu().tolist()
                for path, label, pred, probs in zip(paths, labels.cpu().tolist(), predicted.cpu().tolist(), probabilities):
                    records.append({"path": path, "true_class_id": label, "pred_class_id": pred,
                                    "true_label": class_names[label], "pred_label": class_names[pred],
                                    "confidence": max(probs),
                                    **{f"p_{name}": p for name, p in zip(class_names, probs)}})
            if progress:
                progress(batch, len(loader), len(targets), total_loss / total_weight,
                         time.perf_counter() - started)
    metrics = classification_metrics(targets, predictions, class_names)
    metrics["loss"] = total_loss / total_weight
    metrics["seconds"] = time.perf_counter() - started
    return metrics, records


def capture_rng(train_gen, val_gen):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "train_generator": train_gen.get_state(), "val_generator": val_gen.get_state()}


def restore_rng(state, train_gen, val_gen):
    random.setstate(state["python"])
    s = state["numpy"]
    np.random.set_state((s[0], np.array(s[1], dtype=np.uint32), s[2], s[3], s[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    train_gen.set_state(state["train_generator"])
    val_gen.set_state(state["val_generator"])


def save_checkpoint(path, data):
    temp = path.with_suffix(".pt.tmp")
    torch.save(data, temp)
    temp.replace(path)


def plot_reports(out, history, best, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    for axis, metric, title in zip(axes, ("loss", "accuracy", "f1_macro"),
                                   ("Pérdida ponderada", "Accuracy", "F1 macro")):
        for split, label in (("train", "Entrenamiento"), ("val", "Validación")):
            axis.plot(epochs, [r[f"{split}_{metric}"] for r in history], "o-", label=label)
        axis.set(title=title, xlabel="Época", xticks=epochs)
        axis.grid(alpha=.2)
        if metric != "loss":
            axis.set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    fig.suptitle("TrashNet | Entrenamiento y validación (test reservado)")
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)
    matrix = np.array(best["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
             xlabel="Clase predicha", ylabel="Clase real", title=f"Validación | Mejor época {best['epoch']}")
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for i in range(len(names)):
        for j in range(len(names)):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.savefig(out / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)


def train(args):
    config_path = args.config.resolve()
    cfg, root, rows, class_weights, weights, train_tf, val_tf, _ = load_protocol(config_path, args.model)
    epochs = args.epochs or cfg["epochs"]
    if not 1 <= epochs <= cfg["epochs"]:
        raise ValueError(f"Las épocas deben estar entre 1 y {cfg['epochs']}.")
    torch.set_num_threads(args.threads)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible; selecciona cpu o auto.")
    default_runs = "generalizacion-v2" if cfg.get("generalization_augmentation") else ""
    out = (args.output_dir or root / "runs" / default_runs / args.model).resolve()
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    automatic = getattr(args, "auto_resume", False)
    resume = args.resume or (automatic and last.is_file())
    if (out / "manifest.json").exists() and not (resume or automatic):
        raise FileExistsError("Ya existe una ejecución: usa --resume o un --output-dir nuevo.")
    torch.hub.set_dir(str(root / ".cache" / "torch"))
    class_names = [k for k, v in sorted(cfg["dataset"]["class_to_id"].items(), key=lambda item: item[1])]
    signature = protocol_signature(root, config_path)
    existing_manifest = out / "manifest.json"
    if existing_manifest.exists():
        stored = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if stored["signature"] != signature:
            raise ValueError("El directorio ya contiene otro protocolo. Elige una carpeta independiente.")
    amp = device.type == "cuda"
    settings = {"schema": RUN_SCHEMA, "amp": amp, "device": device.type, "workers": args.num_workers,
                "trainer": text_digest(__file__)}
    train_gen = torch.Generator().manual_seed(cfg["seed"])
    val_gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    loaders = {}
    for name, tf, gen in (("train", train_tf, train_gen), ("val", val_tf, val_gen)):
        loaders[name] = DataLoader(TrashNetDataset(root, rows[name], tf), batch_size=cfg["batch_size"],
                                   shuffle=name == "train", num_workers=args.num_workers,
                                   pin_memory=device.type == "cuda", drop_last=False,
                                   worker_init_fn=seed_worker, generator=gen)
    model = build_model(args.model, None if resume else weights, len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device), reduction="sum")
    history, best, bad_epochs, start_epoch = [], None, 0, 1
    best_predictions = []
    if resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if (checkpoint["signature"] != signature or checkpoint["model_name"] != args.model
                or checkpoint.get("settings") != settings):
            raise ValueError("Checkpoint incompatible con el modelo, protocolo o ejecución. Usa otra carpeta.")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        history, best, bad_epochs = checkpoint["history"], checkpoint["best_metrics"], checkpoint["bad_epochs"]
        best_predictions = checkpoint["best_predictions"]
        start_epoch = checkpoint["epoch"] + 1
        restore_rng(checkpoint["rng"], train_gen, val_gen)
        del checkpoint
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    manifest = {
        "model": args.model, "started_at_utc": timestamp(), "device": str(device),
        "python": platform.python_version(), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "platform": platform.platform(), "threads": args.threads, "num_workers": args.num_workers,
        "config": cfg, "signature": signature, "source_sha256": digest(__file__), "base_commit": commit,
        "weights": cfg["pretrained_weights"][args.model], "parameters": sum(p.numel() for p in model.parameters()),
        "class_weights_from_train": class_weights.tolist(), "train_samples": len(rows["train"]), "val_samples": len(rows["val"]),
        "test_used": False, "epochs_requested": epochs, "resumed_from_epoch": start_epoch - 1,
        "fine_tuning": "all_layers", "precision": "amp_fp16" if amp else "float32",
        "validation_precision": "float32", "scheduler": None, "settings": settings,
        "gpu": torch.cuda.get_device_name(device) if amp else None, "cuda": torch.version.cuda,
        "optimizer_defaults": {k: v for k, v in optimizer.defaults.items()},
        "train_transform": repr(train_tf), "val_transform": repr(val_tf),
        "unspecified_choices": {"RandomResizedCrop_ratio": [0.75, 4/3], "min_delta": 0.0,
                                "weight_decay": 0.01, "zero_division": 0, "antialias": True},
    }
    if resume and start_epoch <= epochs and bad_epochs < cfg["early_stopping"]["patience"]:
        save_json(out / f"resume_epoch_{start_epoch}.json", manifest)
    elif not resume:
        save_json(out / "manifest.json", manifest)
    def publish_reports():
        save_csv(out / "history.csv", history[0].keys(), history)
        save_json(out / "history.json", history)
        save_json(out / "validation_best.json", best)
        save_csv(out / "per_class_best.csv", best["per_class"][0].keys(), best["per_class"])
        save_csv(out / "val_predictions_best.csv", best_predictions[0].keys(), best_predictions)
        save_csv(out / "confusion_matrix_best.csv", ["true_class", *class_names],
                 [{"true_class": label, **dict(zip(class_names, best["confusion_matrix"][i]))}
                  for i, label in enumerate(class_names)])
        plot_reports(out, history, best, class_names)

    patience = cfg["early_stopping"]["patience"]
    print(f"{args.model} | {device} | train={len(rows['train'])} val={len(rows['val'])} | test reservado", flush=True)
    log = (out / "training.log").open("a", encoding="utf-8", buffering=1)
    def announce(message):
        line = f"{timestamp()} | {message}"
        print(line, flush=True)
        log.write(line + "\n")
    try:
        if start_epoch > epochs or bad_epochs >= patience:
            announce("La ejecución ya alcanzó el límite de épocas o early stopping.")
        epoch_range = range(start_epoch, epochs + 1) if bad_epochs < patience else range(0)
        for epoch in epoch_range:
            completed = {}
            predictions = []
            for split in ("train", "val"):
                def progress(batch, batches, samples, loss, seconds):
                    if batch == 1 or batch % 15 == 0 or batch == batches:
                        announce(f"época {epoch}/{epochs} {split} lote {batch}/{batches}, pérdida {loss:.4f}, {seconds:.1f}s")
                completed[split], predictions = run_epoch(model, loaders[split], criterion, device, class_names,
                                                          optimizer if split == "train" else None, progress, scaler)
            record = {"epoch": epoch}
            for split, metrics in completed.items():
                record.update({f"{split}_{key}": metrics[key] for key in ("loss", "accuracy", "f1_macro", "seconds")})
            history.append(record)
            improved = best is None or completed["val"]["f1_macro"] > best["f1_macro"]
            if improved:
                best = {**completed["val"], "epoch": epoch, "model": args.model, "split": "val", "test_used": False}
                bad_epochs = 0
                best_predictions = predictions
                save_checkpoint(out / f"best_epoch_{epoch}.pt", {
                    "model_name": args.model, "model_state": model.state_dict(),
                    "config": cfg, "signature": signature, "metrics": best, "schema": RUN_SCHEMA})
            else:
                bad_epochs += 1
            save_checkpoint(last, {"model_name": args.model, "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(), "config": cfg, "signature": signature,
                            "epoch": epoch, "history": history, "best_metrics": best, "bad_epochs": bad_epochs,
                            "best_predictions": best_predictions, "scaler_state": scaler.state_dict(),
                            "settings": settings, "rng": capture_rng(train_gen, val_gen)})
            publish_reports()
            for split, metrics in completed.items():
                announce(f"época {epoch} {split}: pérdida={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.4f}, "
                         f"F1 macro={metrics['f1_macro']:.4f}, duración={metrics['seconds']:.1f}s")
            if bad_epochs >= patience:
                announce("Early stopping: tres épocas sin mejora de F1 macro de validación.")
                break
        # last.pt confirma qué snapshot de mejor época es válido tras una interrupción.
        snapshot = out / f"best_epoch_{best['epoch']}.pt"
        final = out / "best.pt"
        if not final.exists() or digest(final) != digest(snapshot):
            temp = out / "best.pt.tmp"
            shutil.copyfile(snapshot, temp)
            temp.replace(final)
        publish_reports()
        save_json(out / "status.json", {"state": "completed", "model": args.model, "epochs_completed": history[-1]["epoch"],
                  "stop_reason": "early_stopping" if bad_epochs >= cfg["early_stopping"]["patience"] else "requested_epochs",
                  "best_epoch": best["epoch"], "best_val_f1_macro": best["f1_macro"], "test_used": False,
                  "updated_at_utc": timestamp()})
    except BaseException as error:
        save_json(out / "status.json", {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                  "error": str(error), "epochs_completed": len(history), "test_used": False, "updated_at_utc": timestamp()})
        raise
    finally:
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, help="Límite inicial hasta las 10 épocas del protocolo; al reanudar es el total.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", help="Exige un last.pt compatible.")
    resume.add_argument("--auto-resume", action="store_true", help="Reanuda si existe last.pt.")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs debe ser positivo")
    if args.threads < 1 or args.num_workers < 0:
        parser.error("--threads >= 1 y --num-workers >= 0")
    train(args)


if __name__ == "__main__":
    main()
