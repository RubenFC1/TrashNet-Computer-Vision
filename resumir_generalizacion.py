"""Publica tablas y gráficas a partir de las inferencias ya registradas."""
import argparse
import math
from pathlib import Path
from shutil import copyfile

from comparar_generalizacion import LOCAL, REPORT, RESERVED, manifests_signature
from evaluar_externas import MODELS, ROOT, THRESHOLD, digest, read_csv, save_csv, save_json
from evaluar_externas_v2 import MODEL_NAMES, metrics, table_row
from evaluar_trashnet import matrix_report, read_json
from exportar_generalizacion import open_experiment
from inferencia import LABELS
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def checked_predictions(path, groups, keys):
    rows = read_csv(path)
    pairs = [tuple(row[k] for k in keys) for row in rows]
    if len(set(pairs)) != len(rows) or len(rows) != groups:
        raise ValueError(f"Número de predicciones o claves incorrecto: {path}")
    for row in rows:
        values = [float(row[f"p_{label}"]) for label in LABELS]
        confidence = float(row["confidence"])
        if (not all(0 <= value <= 1 for value in values) or not math.isclose(sum(values), 1, abs_tol=1e-6)
                or confidence != max(values) or row["predicted"] != LABELS[values.index(max(values))]
                or row["expected"] not in LABELS or row["correct"] != str(row["expected"] == row["predicted"])
                or row["low_confidence"] != str(confidence < THRESHOLD)):
            raise ValueError(f"Predicción inconsistente: {row['id']}")
    return rows


def high_errors(folder, groups):
    summary, errors = [], []
    for tag, rows in groups:
        wrong = [p for p in rows if p["correct"] == "False"]
        high = [p for p in wrong if float(p["confidence"]) >= .90]
        summary.append(tag | {"n": len(rows), "errors": len(wrong),
                              "errors_without_warning": sum(p["low_confidence"] == "False" for p in wrong),
                              "errors_ge_90": len(high)})
        errors.extend(tag | p for p in high)
    save_csv(folder / "avisos_y_errores.csv", summary[0].keys(), summary)
    fields = list(dict.fromkeys(key for entry in errors for key in entry))
    save_csv(folder / "errores_alta_probabilidad.csv", fields or ("id", "expected", "predicted", "confidence"),
             sorted(errors, key=lambda row: -float(row["confidence"])))


def draw(axis, labels, before, after, legend, title):
    x = np.arange(len(labels))
    for shift, values, label, color in ((-.19, before, legend[0], "#355a7d"), (.19, after, legend[1], "#157b6c")):
        bars = axis.bar(x + shift, values, .38, label=label, color=color)
        axis.bar_label(bars, labels=[f"{value:.0%}" for value in values], fontsize=8, padding=2)
    axis.set(title=title, xticks=x, xticklabels=labels, ylim=(0, 1.1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))


def finish_chart(fig, axis, path):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def diagnostic_reports(source, output):
    output.mkdir(parents=True, exist_ok=True)
    predictions = checked_predictions(source / "predicciones.csv", 576, ("sample", "version", "model", "id"))
    for name in ("predicciones.csv", "comparativa.csv", "por_categoria.csv", "por_fondo.csv", "cambios.csv"):
        copyfile(source / name, output / name)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    groups = []
    for row, (sample, n) in enumerate((("externa_1", 36), ("externa_2", 60))):
        by_version = {}
        for version in ("original", "aumentos_v2"):
            by_version[version] = []
            for model in MODELS:
                items = [p for p in predictions if (p["sample"], p["version"], p["model"]) == (sample, version, model)]
                if len(items) != n:
                    raise ValueError("Grupo de diagnóstico incompleto.")
                scores = metrics(items)
                by_version[version].append(scores)
                groups.append(({"sample": sample, "version": version, "model": model}, items))
                matrix_report(output, f"confusion_{sample}_{model}_{version}", scores["confusion_matrix"], False)
        for col, (key, title) in enumerate((("accuracy", "Exactitud"), ("f1_macro", "F1 macro"))):
            draw(axes[row, col], MODEL_NAMES,
                 [s[key] for s in by_version["original"]], [s[key] for s in by_version["aumentos_v2"]],
                 ("V1 original", "V2 aumentos"), f"Externa {row+1} · {title} ({n} fotos)")
    high_errors(output, groups)
    finish_chart(fig, axes[0, 0], output / "comparativa.png")


def reserved_reports(source, output, selection):
    output.mkdir(parents=True, exist_ok=True)
    lock = read_json(source / "candidato_fijado.json")
    receipt = read_json(source / "resultados.json")
    original = read_json(ROOT / "reports/final/selection.json")
    winner = selection["selected_model"]
    if (lock["architecture"] != winner or lock["validation"] != selection["models"][winner]
            or lock["reference"]["validation"] != original["models"]["resnet50"]
            or lock["holdout_manifest"] != manifests_signature()["externa_3"]):
        raise ValueError("La evaluación no corresponde a los modelos y la muestra fijados.")
    truth = {r["id"]: (r["expected"], r["background"]) for r in read_csv(RESERVED / "fuentes.csv")}
    experiments = (("referencia_v1", "resnet50", "predicciones_referencia.csv", "reference_metrics"),
                   ("candidato_v2", winner, "predicciones.csv", "metrics"))
    summary, by_class, by_background, groups, scores = [], [], [], [], []
    pair = {}
    for version, model, file, key in experiments:
        rows = checked_predictions(source / file, len(truth), ("id",))
        if ({p["id"]: (p["expected"], p["background"]) for p in rows} != truth
                or any(p["model"] != model for p in rows)):
            raise ValueError("Predicciones fuera de la muestra o del modelo fijado.")
        current = metrics(rows)
        if current != receipt[key]:
            raise ValueError("Las métricas recalculadas difieren del registro.")
        scores.append(current)
        tag = {"version": version, "model": model}
        groups.append((tag, rows))
        summary.append(tag | table_row(model, "todas", current))
        by_class.extend(tag | p for p in current["per_class"])
        for bg in sorted({p["background"] for p in rows}):
            by_background.append(tag | table_row(model, bg, metrics([p for p in rows if p["background"] == bg])))
        for p in rows:
            pair.setdefault(p["id"], {"id": p["id"], "expected": p["expected"], "background": p["background"]}).update({
                f"{version}_predicted": p["predicted"], f"{version}_correct": p["correct"],
                f"{version}_confidence": p["confidence"], f"{version}_warning": p["low_confidence"]})
        copyfile(source / file, output / file)
        matrix_report(output, f"confusion_{version}", current["confusion_matrix"], False)
    for name, items in (("comparativa.csv", summary), ("por_categoria.csv", by_class),
                        ("por_fondo.csv", by_background), ("pares.csv", list(pair.values()))):
        save_csv(output / name, items[0].keys(), items)
    high_errors(output, groups)
    for name in ("candidato_fijado.json", "resultados.json"):
        copyfile(source / name, output / name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    legend = ("ResNet-50 V1", MODEL_NAMES[list(MODELS).index(winner)] + " V2")
    draw(axes[0], ("Exactitud", "F1 macro"), [scores[0][k] for k in ("accuracy", "f1_macro")],
         [scores[1][k] for k in ("accuracy", "f1_macro")], legend, "Muestra reservada · 60 fotos")
    draw(axes[1], LABELS, [r["recall"] for r in scores[0]["per_class"]],
         [r["recall"] for r in scores[1]["per_class"]], legend, "Recall por clase · 10 fotos por clase")
    finish_chart(fig, axes[0], output / "comparativa.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    archive_hash = digest(args.zip)
    output = REPORT / "resultados"
    with open_experiment(args.zip) as (bundle, selection):
        reserved_reports(LOCAL / "reservada", output / "reservada", selection)
        diagnostic_reports(LOCAL / "diagnostico" / archive_hash, output / "diagnostico")
        target = output / "validacion_colab"
        target.mkdir(exist_ok=True)
        copyfile(bundle / "selection.json", target / "selection.json")
        rows = []
        for name in MODELS:
            source = bundle / "reports" / name
            report = target / name
            report.mkdir(exist_ok=True)
            for file in ("manifest.json", "validation_best.json", "history.csv", "curves.png"):
                copyfile(source / file, report / file)
            best = read_json(report / "validation_best.json")
            rows.append({"model": name, "best_epoch": best["epoch"], "n": best["n_samples"],
                         "accuracy": best["accuracy"], "f1_macro": best["f1_macro"]})
        save_csv(target / "comparativa.csv", rows[0].keys(), rows)
        save_json(target / "integridad.json", {"zip_sha256": archive_hash,
                  "checkpoints": {name: record["checkpoint_sha256"] for name, record in selection["models"].items()}})
    print(f"Reportes: {output}")


if __name__ == "__main__":
    main()
