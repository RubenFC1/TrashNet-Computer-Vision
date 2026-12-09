"""Evalúa 60 fotos externas de residuos individuales y compara los tres conjuntos."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import re
from shutil import copyfile

import numpy as np
from PIL import Image, ImageOps
import torch

from evaluar_externas import (
    MODELS, OUT as PREVIOUS, PHOTOS as PREVIOUS_PHOTOS, ROOT, THRESHOLD,
    classification_metrics, digest, download_missing, evaluate, fingerprint, matches,
    matrix_report, read_csv, save_csv, save_json,
)
from inferencia import LABELS, open_image
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from preparar_trashnet import DATASET, visual_signature
from resultados import active_results

OUT = ROOT / "reports/external_validation_v2"
PHOTOS = ROOT / "external_photos_v2"
BACKGROUNDS = ("sencillo", "cotidiano")
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
MODEL_NAMES = ("MobileNetV3-Large", "EfficientNet-B0", "ResNet-50")


def validate_manifest(rows, previous):
    if (Counter((row["expected"], row["background"]) for row in rows)
            != Counter({(label, group): 5 for label in LABELS for group in BACKGROUNDS})):
        raise ValueError("La muestra debe tener cinco fotos por clase y fondo.")
    for key in ("id", "filename", "source_page", "sha256"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicado en el manifiesto nuevo: {key}")
    for key in ("source_page", "sha256"):
        if {row[key] for row in rows} & {row[key] for row in previous}:
            raise ValueError(f"El manifiesto anterior contiene la misma foto: {key}")
    for row in rows:
        if (row["filename"] != Path(row["filename"]).name or not row["author"]
                or not re.fullmatch(r"CC BY(?:-SA)? [234]\.\d|CC0", row["license"])):
            raise ValueError(f"Referencia o licencia inválida: {row['id']}")


def variants(path):
    original = fingerprint(path)
    mirror = ImageOps.mirror(open_image(path))
    return original, (original[0], visual_signature(mirror),
                      mirror.resize((32, 32), Image.Resampling.LANCZOS))


def audit_corpora(rows, photos, corpora):
    new = {row["id"]: variants(photos / row["filename"]) for row in rows}
    if any(new[row["id"]][0][0] != row["sha256"] for row in rows):
        raise ValueError("Las fotos nuevas no coinciden con el manifiesto fijado.")
    for a, b in combinations(new, 2):
        if any(matches(new[a][0], alternate) for alternate in new[b]):
            raise ValueError(f"Coincidencia interna: {a}, {b}")
    nearest = {key: {sample: 128 for sample in new} for key in corpora}
    for corpus, paths in corpora.items():
        for path in paths:
            base = fingerprint(path)
            for sample, alternatives in new.items():
                for other in alternatives:
                    distance = (base[1] ^ other[1]).bit_count()
                    nearest[corpus][sample] = min(nearest[corpus][sample], distance)
                    if method := matches(base, other):
                        raise ValueError(f"Coincidencia {method}: {sample} frente a {path}")
    return nearest


def audit(rows, previous):
    official = sorted(DATASET.glob("*/*.jpg"))
    if len(official) != 2527 or len(previous) != 42:
        raise ValueError("Faltan imágenes de los conjuntos anteriores.")
    v1 = [PREVIOUS_PHOTOS / row["filename"] for row in previous]
    if any(digest(path) != row["sha256"] for path, row in zip(v1, previous)):
        raise ValueError("Las fotos de la primera evaluación no coinciden con su manifiesto.")
    nearest = audit_corpora(rows, PHOTOS, {"trashnet": official, "external_v1": v1})
    save_csv(OUT / "cotejo_duplicados.csv", ("id", "min_hamming_trashnet", "min_hamming_externa_v1"),
             [{"id": key, "min_hamming_trashnet": nearest["trashnet"][key],
               "min_hamming_externa_v1": nearest["external_v1"][key]} for key in new])


def metrics(rows):
    return classification_metrics([LABELS.index(row["expected"]) for row in rows],
                                  [LABELS.index(row["predicted"]) for row in rows], LABELS)


def table_row(model, group, scores):
    return {"model": model, "group": group, "n": scores["n_samples"],
            "correct": sum(row[i] for i, row in enumerate(scores["confusion_matrix"])),
            **{key: scores[key] for key in METRICS}}


def comparison_chart(rows):
    groups = (("trashnet_test", "TrashNet · prueba (378)"),
              ("external_v1", "Externa 1 · conocidas (36)"), ("external_v2", "Externa 2 · individuales (60)"))
    titles = ("Exactitud", "Precisión macro", "Recall macro", "F1 macro")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), layout="constrained")
    x = np.arange(len(MODELS))
    by_key = {(row["model"], row["group"]): row for row in rows}
    for axis, key, title in zip(axes.flat, METRICS, titles):
        for i, ((group, label), color) in enumerate(zip(groups, ("#355A7D", "#CB622B", "#157B6C"))):
            values = [by_key[(model, group)][key] for model in MODELS]
            bars = axis.bar(x + (i - 1) * .25, values, .25, color=color, label=label)
            axis.bar_label(bars, labels=[f"{v:.0%}" for v in values], fontsize=8, padding=2)
        axis.set(title=title, xticks=x, xticklabels=MODEL_NAMES, ylim=(0, 1.12))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    fig.savefig(OUT / "comparativa.png", dpi=150)
    plt.close(fig)


def evidence(rows, sources):
    sources = {r["id"]: r for r in sources}
    examples = {}
    for model in MODELS:
        for result in (True, False):
            for group in BACKGROUNDS:
                candidates = [r for r in rows if r["model"] == model and r["correct"] == result
                              and r["background"] == group]
                if candidates:
                    chosen = max(candidates, key=lambda r: r["confidence"])
                    examples[chosen["id"]] = sources[chosen["id"]]
    folder = OUT / "evidencias"
    folder.mkdir(exist_ok=True)
    content = ["# Ejemplos de aciertos y errores", "",
               "Para cada arquitectura y fondo se muestra un acierto y un error con la mayor probabilidad "
               "entre los disponibles. Las fotografías que coinciden se muestran una vez. La muestra evaluada "
               "se fijó antes de la inferencia. Cada versión reducida conserva su atribución y licencia.", ""]
    for key, source in examples.items():
        filename = source["filename"]
        copyfile(PHOTOS / filename, folder / filename)
        content.extend((f"### {key} · {source['expected']} · fondo {source['background']}", "",
                        f"![{source['visual_notes_before_inference']}](evidencias/{filename})", ""))
        for p in (p for p in rows if p["id"] == key):
            content.append(f"- {p['model']} → {p['predicted']} ({p['confidence']:.1%})")
        content.extend(("", f"Foto de {source['author']}. [Archivo de Commons]({source['source_page']}) · "
                        f"[{source['license']}]({source['license_url']})", ""))
    (OUT / "evidencias.md").write_text("\n".join(content), encoding="utf-8")


def report(rows, sources, run):
    comparison, groups, categories = [], [], []
    prior = [p for p in read_csv(PREVIOUS / "predicciones.csv") if not p["outside"]]
    for model in MODELS:
        subset = [p for p in rows if p["model"] == model]
        overall = metrics(subset)
        official = json.loads((run / "reports" / model / "test.json").read_text(encoding="utf-8"))
        for group, scores in (("trashnet_test", official), ("external_v1", metrics([p for p in prior if p["model"] == model])),
                              ("external_v2", overall)):
            comparison.append(table_row(model, group, scores))
        for group in BACKGROUNDS:
            scores = metrics([p for p in subset if p["background"] == group])
            groups.append(table_row(model, group, scores))
        categories.extend({"model": model, **p} for p in overall["per_class"])
        matrix_report(OUT, f"confusion_{model}", overall["confusion_matrix"], normalized=False)
    confident_errors = sorted((r for r in rows if not r["correct"] and r["confidence"] >= .90),
                              key=lambda r: -r["confidence"])
    for name, data in (("predicciones.csv", rows), ("comparativa.csv", comparison), ("por_fondo.csv", groups),
                       ("por_categoria.csv", categories), ("errores_alta_probabilidad.csv", confident_errors)):
        save_csv(OUT / name, (data or rows)[0].keys(), data)
    comparison_chart(comparison)
    evidence(rows, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descargar", action="store_true", help="Descarga las fotos faltantes de ambos manifiestos.")
    args = parser.parse_args()
    manifest = OUT / "fuentes.csv"
    previous = read_csv(PREVIOUS / "fuentes.csv")
    sources = read_csv(manifest)
    validate_manifest(sources, previous)
    if args.descargar:
        download_missing(sources, PHOTOS)
        download_missing(previous, PREVIOUS_PHOTOS)
    audit(sources, previous)
    run = active_results()
    if run is None:
        raise ValueError("Importa primero la entrega Colab.")
    rows = evaluate([row | {"outside": "", "difficulty": row["background"]} for row in sources], run, PHOTOS)
    for row in rows:
        row["background"] = row.pop("difficulty")
        del row["outside"]
    report(rows, sources, run)
    save_json(OUT / "ejecucion.json", {"manifest_sha256": digest(manifest),
              "previous_manifest_sha256": digest(PREVIOUS / "fuentes.csv"),
              "device": "cpu", "torch": str(torch.__version__), "threads": 4,
              "warning_threshold": THRESHOLD, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "inference_timing": "transformación, forward y softmax, sin lectura ni calentamiento"})


if __name__ == "__main__":
    main()
