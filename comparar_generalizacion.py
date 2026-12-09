"""Compara en diagnóstico o evalúa una vez el candidato fijado sobre la muestra reservada."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from evaluar_externas import (
    MODELS, OUT as FIRST, PHOTOS as FIRST_PHOTOS, ROOT, THRESHOLD, digest, download_missing,
    evaluate, read_csv, save_csv, save_json,
)
from evaluar_externas_v2 import (
    OUT as SECOND, PHOTOS as SECOND_PHOTOS, audit_corpora, metrics, table_row,
)
from evaluar_trashnet import matrix_report, read_json
from exportar_generalizacion import CONFIG, open_experiment
from inferencia import LABELS
from preparar_trashnet import DATASET
from resultados import active_results

REPORT = ROOT / "reports/generalizacion_v2"
RESERVED = REPORT / "reservada"
THIRD_PHOTOS = ROOT / "external_photos_v3"
LOCAL = ROOT / "entrega/generalizacion_v2"
PRIOR = (("externa_1", FIRST, FIRST_PHOTOS), ("externa_2", SECOND, SECOND_PHOTOS))


def checked_sources(folder, photos, download):
    rows = read_csv(folder / "fuentes.csv")
    if (len({r["filename"] for r in rows}) != len(rows)
            or any(r["filename"] != Path(r["filename"]).name for r in rows)):
        raise ValueError(f"Manifiesto de fotos inválido: {folder}")
    if download:
        download_missing(rows, photos)
    for row in rows:
        path = photos / row["filename"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise ValueError(f"Falta la imagen fija o cambió el archivo: {path}. Usa --descargar si falta.")
    return rows


def manifests_signature():
    return {name: digest(folder / "fuentes.csv")
            for name, folder, _ in (*PRIOR, ("externa_3", RESERVED, THIRD_PHOTOS))}


def reserve_sources(download):
    sources = checked_sources(RESERVED, THIRD_PHOTOS, download)
    counts = Counter(r["expected"] for r in sources)
    if (set(counts) != set(LABELS) or min(counts.values()) < 10 or len(set(counts.values())) != 1
            or any(len({r[key] for r in sources}) != len(sources) for key in ("id", "source_page", "sha256"))):
        raise ValueError("La muestra reservada debe equilibrar las seis clases y tener al menos 60 fotos únicas.")
    return sources


def audit_reserved(download):
    sources = reserve_sources(download)
    official = sorted(DATASET.glob("*/*.jpg"))
    if len(official) != 2527:
        raise ValueError("Se requiere el dataset original local para realizar el cotejo.")
    corpora = {"trashnet": official}
    for name, folder, photos in PRIOR:
        old = checked_sources(folder, photos, download)
        for key in ("source_page", "sha256"):
            if {r[key] for r in sources} & {r[key] for r in old}:
                raise ValueError(f"Coincide una fuente de la muestra reservada con {name}.")
        corpora[name] = [photos / r["filename"] for r in old]
    nearest = audit_corpora(sources, THIRD_PHOTOS, corpora)
    entries = [{"id": row["id"], **{f"min_hamming_{key}": values[row["id"]] for key, values in nearest.items()}}
               for row in sources]
    output = RESERVED / "cotejo_duplicados.csv"
    save_csv(output, entries[0].keys(), entries)
    save_json(RESERVED / "auditoria.json", {"manifiestos": manifests_signature(), "cotejo_sha256": digest(output),
              "comparadas": {name: len(paths) for name, paths in corpora.items()}, "coincidencias": 0})
    print(f"{len(sources)} fotos reservadas y cotejadas, sin ejecutar inferencia.")


def run_inference(sources, photos, candidate, models=None, *, config_path=CONFIG):
    rows = [row | {"difficulty": row.get("background", row.get("difficulty", "")), "outside": ""}
            for row in sources]
    predictions = evaluate(rows, candidate, photos, config_path=config_path, model_names=models)
    return [p | {"background": p["difficulty"]} for p in predictions]


def diagnostic(candidate, output, download):
    output.mkdir(parents=True, exist_ok=True)
    backgrounds = {r["id"]: r["background"] for r in read_csv(REPORT / "fondos_diagnostico_v1.csv")}
    predictions, summary, by_class, by_background = [], [], [], []
    for sample, folder, photos in PRIOR:
        sources = [r for r in checked_sources(folder, photos, download) if r["expected"]]
        if sample == "externa_1":
            sources = [row | {"background": backgrounds[row["id"]]} for row in sources]
        by_id = {r["id"]: r for r in sources}
        baseline = [p | {"background": by_id[p["id"]]["background"]}
                    for p in read_csv(folder / "predicciones.csv") if p["id"] in by_id]
        updated = run_inference(sources, photos, candidate)
        for version, records in (("original", baseline), ("aumentos_v2", updated)):
            predictions.extend({**p, "sample": sample, "version": version} for p in records)
            for model in MODELS:
                items = [p for p in records if p["model"] == model]
                if (len(items) != len(by_id) or {p["id"] for p in items} != set(by_id)
                        or any(p["expected"] != by_id[p["id"]]["expected"] for p in items)):
                    raise ValueError(f"Predicciones no comparables: {sample}/{version}/{model}")
                tag = {"sample": sample, "version": version}
                scores = metrics(items)
                summary.append(tag | table_row(model, "todas", scores))
                by_class.extend(tag | {"model": model} | p for p in scores["per_class"])
                for group in sorted({p["background"] for p in items}):
                    group_scores = metrics([p for p in items if p["background"] == group])
                    by_background.append(tag | table_row(model, group, group_scores))
    fields = list(dict.fromkeys(key for row in predictions for key in row))
    save_csv(output / "predicciones.csv", fields, predictions)
    summaries = {(r["sample"], r["model"], r["version"]): r for r in summary}
    changes = []
    for sample, _, _ in PRIOR:
        for model in MODELS:
            before = summaries[sample, model, "original"]
            after = summaries[sample, model, "aumentos_v2"]
            changes.append({"sample": sample, "model": model, "n": before["n"],
                            "accuracy_original": before["accuracy"], "accuracy_v2": after["accuracy"],
                            "accuracy_delta": after["accuracy"] - before["accuracy"],
                            "f1_macro_original": before["f1_macro"], "f1_macro_v2": after["f1_macro"],
                            "f1_macro_delta": after["f1_macro"] - before["f1_macro"]})
    for file, rows in (("comparativa.csv", summary), ("por_categoria.csv", by_class), ("por_fondo.csv", by_background)):
        save_csv(output / file, rows[0].keys(), rows)
    save_csv(output / "cambios.csv", changes[0].keys(), changes)
    print(f"Diagnóstico, sin usar la muestra reservada: {output}")


def final_reserved(candidate, selection, download, reference=None):
    output = LOCAL / "reservada"
    if (output / "resultados.json").exists():
        raise ValueError("La evaluación reservada ya se completó en esta copia.")
    audit = read_json(RESERVED / "auditoria.json")
    if (audit["manifiestos"] != manifests_signature() or audit["coincidencias"] != 0
            or audit["cotejo_sha256"] != digest(RESERVED / "cotejo_duplicados.csv")):
        raise ValueError("La auditoría de la muestra fijada no coincide.")
    winner = selection["selected_model"]
    lock = {"architecture": winner, "validation": selection["models"][winner],
            "protocol": selection["protocol"], "holdout_manifest": audit["manifiestos"]["externa_3"],
            "rule": "Ganador por F1 macro de validación, fijado antes de inferir la muestra reservada"}
    if reference is not None:
        archived = read_json(ROOT / "reports/final/selection.json")
        if archived["selected_model"] != "resnet50" or read_json(reference / "selection.json") != archived:
            raise ValueError("La referencia debe ser la entrega histórica de ResNet-50 V1.")
        baseline = archived["models"]["resnet50"]
        for path, expected in ((candidate / f"models/{winner}.pt", lock["validation"]["checkpoint_sha256"]),
                               (reference / "models/resnet50.pt", baseline["checkpoint_sha256"])):
            if digest(path) != expected:
                raise ValueError(f"Checkpoint distinto al fijado: {path}")
        lock["reference"] = {"architecture": "resnet50", "validation": baseline,
                             "protocol": archived["protocol"]}
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "candidato_fijado.json"
    try:
        with lock_path.open("x", encoding="utf-8") as stream:
            json.dump(lock | {"fixed_utc": datetime.now(timezone.utc).isoformat()}, stream,
                      ensure_ascii=False, indent=2)
    except FileExistsError:
        if {k: v for k, v in read_json(lock_path).items() if k != "fixed_utc"} != lock:
            raise ValueError("La evaluación reservada fue bloqueada para otro candidato.")
    sources = reserve_sources(download)
    predictions = run_inference(sources, THIRD_PHOTOS, candidate, [winner])
    scores = metrics(predictions)
    save_csv(output / "predicciones.csv", predictions[0].keys(), predictions)
    save_csv(output / "por_categoria.csv", scores["per_class"][0].keys(), scores["per_class"])
    groups = [table_row(winner, group, metrics([p for p in predictions if p["background"] == group]))
              for group in sorted({p["background"] for p in predictions})]
    save_csv(output / "por_fondo.csv", groups[0].keys(), groups)
    matrix_report(output, "confusion_reservada", scores["confusion_matrix"], normalized=False)
    if reference is not None:
        baseline_predictions = run_inference(sources, THIRD_PHOTOS, reference, ["resnet50"], config_path=None)
        baseline_scores = metrics(baseline_predictions)
        save_csv(output / "predicciones_referencia.csv", baseline_predictions[0].keys(), baseline_predictions)
        matrix_report(output, "confusion_referencia", baseline_scores["confusion_matrix"], normalized=False)
        lock["reference_metrics"] = baseline_scores
    save_json(output / "resultados.json", lock | {"metrics": scores, "warning_threshold": THRESHOLD})
    print(f"Evaluación reservada del candidato {winner}: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    for task in ("auditar-reserva", "diagnostico", "reservada"):
        command = commands.add_parser(task)
        command.add_argument("--descargar", action="store_true")
        if task != "auditar-reserva":
            command.add_argument("zip", type=Path)
        if task == "reservada":
            command.add_argument("--referencia-v1", action="store_true",
                                 help="Evalúa también el ResNet-50 fijo de la entrega original.")
    args = parser.parse_args()
    if args.task == "auditar-reserva":
        audit_reserved(args.descargar)
        return
    with open_experiment(args.zip) as (candidate, selection):
        if args.task == "diagnostico":
            diagnostic(candidate, LOCAL / "diagnostico" / digest(args.zip), args.descargar)
        else:
            reference = active_results() if args.referencia_v1 else None
            if args.referencia_v1 and reference is None:
                parser.error("Importa primero la entrega original para usar su referencia.")
            final_reserved(candidate, selection, args.descargar, reference)


if __name__ == "__main__":
    main()
