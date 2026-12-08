"""Fija la selección con validación, evalúa test y exporta la entrega de Colab."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from entrenar_analista2 import (
    MODELS, ROOT, TrashNetDataset, digest, protocol_signature, read_split, resolve_inside,
    run_epoch, save_csv, save_json, text_digest,
)
from inferencia import CLASS_IDS, LABELS, load_model
from resultados import FORMAT, VALIDATION_FILES, required_files

METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fix_selection(runs, cfg, signature):
    models = {}
    for name in MODELS:
        folder = runs / name
        metrics = read_json(folder / "validation_best.json")
        status = read_json(folder / "status.json")
        history = read_json(folder / "history.json")
        manifest = read_json(folder / "manifest.json")
        if (status["state"] != "completed" or not history or status["epochs_completed"] != len(history)
                or (len(history) < cfg["epochs"] and status["stop_reason"] != "early_stopping")
                or status["best_epoch"] != metrics["epoch"] or metrics.get("split") != "val"
                or status["best_val_f1_macro"] != metrics["f1_macro"]
                or manifest["signature"] != signature or manifest["config"] != cfg
                or manifest["precision"] != "amp_fp16"):
            raise ValueError(f"Corrida Colab incompleta o incompatible: {name}")
        models[name] = {"checkpoint_sha256": digest(folder / "best.pt"),
                        "val_f1_macro": metrics["f1_macro"], "best_epoch": metrics["epoch"],
                        "validation_sha256": digest(folder / "validation_best.json")}
    # El orden de MODELS resuelve empates exactos de forma predefinida.
    winner = max(models, key=lambda name: models[name]["val_f1_macro"])
    selection = {"selected_model": winner, "metric": "val_f1_macro",
                 "tie_order": list(MODELS), "models": models, "protocol": signature,
                 "reason": "Mayor F1 macro en validación. Los empates exactos siguen el orden de ejecución."}
    frozen = runs / "selection.json"
    if frozen.exists() and read_json(frozen) != selection:
        raise ValueError("La selección ya fue fijada con otros modelos. Usa otra carpeta de ejecuciones.")
    if not frozen.exists():
        save_json(frozen, selection)
    return selection


def matrix_report(folder, prefix, matrix, normalized):
    matrix = np.array(matrix)
    if normalized:
        counts = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, counts, out=np.zeros_like(matrix, dtype=float), where=counts > 0)
    save_csv(folder / f"{prefix}.csv", ["true_class", *LABELS],
             [{"true_class": label, **dict(zip(LABELS, row))} for label, row in zip(LABELS, matrix)])
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    scale = 1 if normalized else max(1, matrix.max())
    chart = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=scale)
    fig.colorbar(chart, ax=ax)
    ax.set(xticks=range(6), yticks=range(6), xticklabels=LABELS, yticklabels=LABELS,
           ylabel="Clase real", xlabel="Clase predicha", title=prefix.replace("_", " ").capitalize())
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in range(6):
        for j in range(6):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.0%}" if normalized else str(value),
                    ha="center", va="center", color="white" if value > scale / 2 else "black")
    fig.savefig(folder / f"{prefix}.png", dpi=140)
    plt.close(fig)


def error_report(root, folder, predictions, matrix):
    errors = [p for p in predictions if p["true_class_id"] != p["pred_class_id"]]
    correct = [p for p in predictions if p["true_class_id"] == p["pred_class_id"]]
    save_csv(folder / "errors.csv", predictions[0].keys(), errors)
    pairs = [{"real": real, "predicted": pred, "count": matrix[i][j]}
             for i, real in enumerate(LABELS) for j, pred in enumerate(LABELS) if i != j and matrix[i][j]]
    save_csv(folder / "confusions.csv", ("real", "predicted", "count"),
             sorted(pairs, key=lambda row: -row["count"]))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for row, title, examples in zip(axes, ("Correcta", "Incorrecta"), (correct, errors)):
        for ax in row:
            ax.axis("off")
        for ax, record in zip(row, sorted(examples, key=lambda p: -p["confidence"])[:4]):
            with Image.open(resolve_inside(root, record["path"])) as photo:
                ax.imshow(photo.convert("RGB"))
            ax.set_title(f"{title} · {record['true_label']} → {record['pred_label']}\n"
                         f"{Path(record['path']).name} · {record['confidence']:.0%}", fontsize=9)
        if not examples:
            row[0].text(.5, .5, f"Sin ejemplos · {title.lower()}", ha="center")
    fig.savefig(folder / "examples.png", dpi=140)
    plt.close(fig)


def comparison_chart(folder, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, metric, title in zip(axes, ("accuracy", "f1_macro"), ("Accuracy", "F1 macro")):
        positions = np.arange(len(rows))
        for split, shift, label in (("val", -.18, "Validación"), ("test", .18, "Prueba")):
            bars = axis.bar(positions + shift, [r[f"{split}_{metric}"] for r in rows], .36, label=label)
            axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        axis.set(xticks=positions, xticklabels=[r["model"] for r in rows], ylim=(0, 1.12), title=title)
        axis.legend()
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


def package(folder, output):
    paths = required_files()
    save_json(folder / "bundle.json", {"format": FORMAT, "files": {p: digest(folder / p) for p in sorted(paths)}})
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w") as archive:
        for path in sorted(paths | {"bundle.json"}):
            archive.write(folder / path, path, compress_type=ZIP_STORED if path.endswith(".pt") else ZIP_DEFLATED)
    temporary.replace(output)


def evaluate(runs, output, device="cuda", workers=2):
    cfg = read_json(ROOT / "config.json")
    signature = protocol_signature(ROOT)
    selection = fix_selection(runs, cfg, signature)
    # La selección queda fija en Drive antes de abrir test.csv.
    test_csv = resolve_inside(ROOT, cfg["dataset"]["splits"]["test"])
    rows = read_split(ROOT, test_csv, CLASS_IDS)
    selection = {**selection, "test_sha256": text_digest(test_csv)}
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible.")
    device = torch.device(device)
    summary = []
    with TemporaryDirectory(prefix="trashnet-entrega-") as staging:
        target = Path(staging)
        (target / "models").mkdir()
        shutil.copyfile(ROOT / "config.json", target / "config.json")
        save_json(target / "selection.json", selection)
        for name in MODELS:
            source = runs / name
            folder = target / "reports" / name
            folder.mkdir(parents=True)
            checkpoint = target / "models" / f"{name}.pt"
            shutil.copyfile(source / "best.pt", checkpoint)
            if digest(checkpoint) != selection["models"][name]["checkpoint_sha256"]:
                raise ValueError(f"El checkpoint cambió después de fijar la selección: {name}")
            model, transform, val = load_model(checkpoint, cfg, name, signature, device)
            for file in VALIDATION_FILES:
                shutil.copyfile(source / file, folder / file)
            if val != read_json(folder / "validation_best.json"):
                raise ValueError(f"Validación inconsistente: {name}")
            save_json(folder / "environments.json", [read_json(source / "manifest.json"), *[
                read_json(path) for path in sorted(source.glob("resume_epoch_*.json"))]])
            loader = DataLoader(TrashNetDataset(ROOT, rows, transform), batch_size=cfg["batch_size"],
                                num_workers=workers, pin_memory=device.type == "cuda")
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(cfg["loss"]["weights_by_class_id"], device=device),
                                            reduction="sum")
            test, predictions = run_epoch(model, loader, criterion, device, LABELS)
            test.update(model=name, split="test", epoch=val["epoch"])
            save_json(folder / "test.json", test)
            save_csv(folder / "test_per_class.csv", test["per_class"][0].keys(), test["per_class"])
            save_csv(folder / "test_predictions.csv", predictions[0].keys(), predictions)
            matrix_report(folder, "validation_matrix_normalizada", val["confusion_matrix"], True)
            for mode, normalized in (("absoluta", False), ("normalizada", True)):
                matrix_report(folder, f"test_matrix_{mode}", test["confusion_matrix"], normalized)
            error_report(ROOT, folder, predictions, test["confusion_matrix"])
            history = read_json(folder / "history.json")
            summary.append({"model": name, "selected": name == selection["selected_model"],
                            "epochs": len(history), "best_epoch": val["epoch"],
                            "train_seconds": sum(row["train_seconds"] for row in history),
                            "val_seconds": sum(row["val_seconds"] for row in history),
                            **{f"{split}_{m}": scores[m] for split, scores in (("val", val), ("test", test))
                               for m in METRICS}})
            print(f"{name} | prueba: accuracy={test['accuracy']:.4f}, F1 macro={test['f1_macro']:.4f}", flush=True)
            del model
        save_csv(target / "reports/comparison.csv", summary[0].keys(), summary)
        comparison_chart(target / "reports", summary)
        package(target, output)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    selected = evaluate(args.runs, args.output, args.device, workers=2 if args.device == "cuda" else 0)
    print(f"Modelo seleccionado por validación: {selected['selected_model']} · ZIP: {args.output}", flush=True)
