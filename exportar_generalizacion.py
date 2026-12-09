"""Empaqueta los mejores pesos y resultados de validación del experimento v2."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from entrenar_analista2 import MODELS, ROOT, digest, protocol_signature
from evaluar_trashnet import fix_selection, read_json
from resultados import VALIDATION_FILES

CONFIG = ROOT / "config_generalizacion_v2.json"
EXPERIMENT = "generalizacion-v2"


def protocol():
    cfg = read_json(CONFIG)
    base = read_json(ROOT / "config.json")
    if ({k: v for k, v in cfg.items() if k != "generalization_augmentation"} != base
            or not cfg.get("generalization_augmentation")):
        raise ValueError("El protocolo v2 debe cambiar únicamente los aumentos de entrenamiento.")
    return cfg, protocol_signature(ROOT, CONFIG)


def file_map(runs):
    paths = {"config_generalizacion_v2.json": CONFIG, "selection.json": runs / "selection.json"}
    for name in MODELS:
        paths[f"models/{name}.pt"] = runs / name / "best.pt"
        for filename in VALIDATION_FILES:
            paths[f"reports/{name}/{filename}"] = runs / name / filename
    return paths


def export(runs, output):
    cfg, signature = protocol()
    selection = fix_selection(runs, cfg, signature)
    if output.exists():
        with open_experiment(output) as (_, existing):
            if existing != selection:
                raise ValueError("El ZIP existente pertenece a otros checkpoints. Usa otro nombre.")
        return selection["selected_model"]
    paths = file_map(runs)
    metadata = {"format": 1, "experiment": EXPERIMENT, "scope": "validation_only",
                "files": {name: digest(path) for name, path in paths.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".zip.tmp")
    with ZipFile(temp, "w") as archive:
        archive.writestr("experiment.json", json.dumps(metadata, indent=2) + "\n")
        for name, path in paths.items():
            archive.write(path, name, compress_type=ZIP_STORED if name.endswith(".pt") else ZIP_DEFLATED)
    temp.replace(output)
    return selection["selected_model"]


@contextmanager
def open_experiment(path, *, staging_parent=None):
    """Extrae en un directorio temporal, sin escribir en la entrega activa."""
    cfg, signature = protocol()
    expected = set(file_map(Path(".")))
    with TemporaryDirectory(prefix="trashnet-generalizacion-", dir=staging_parent) as temp, ZipFile(path) as archive:
        root = Path(temp)
        entries = archive.infolist()
        if (len(entries) != len(expected) + 1
                or {e.filename for e in entries} != expected | {"experiment.json"}
                or sum(e.file_size for e in entries) > 400 * 1024**2
                or archive.getinfo("experiment.json").file_size > 40_000):
            raise ValueError("Estructura de entrega v2 inesperada.")
        meta = json.loads(archive.read("experiment.json"))
        if (meta.get("format") != 1 or meta.get("experiment") != EXPERIMENT
                or meta.get("scope") != "validation_only" or set(meta["files"]) != expected):
            raise ValueError("Manifiesto de entrega v2 incompatible.")
        for name, sha256 in meta["files"].items():
            dst = root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, dst.open("wb") as output:
                copyfileobj(source, output)
            if digest(dst) != sha256:
                raise ValueError(f"Hash inválido: {name}")
        selection = read_json(root / "selection.json")
        if (read_json(root / CONFIG.name) != cfg or selection.get("protocol") != signature
                or selection.get("metric") != "val_f1_macro" or selection.get("tie_order") != list(MODELS)
                or set(selection["models"]) != set(MODELS)):
            raise ValueError("Protocolo o selección v2 incompatible.")
        scores = {}
        for name in MODELS:
            entry = selection["models"][name]
            validation = f"reports/{name}/validation_best.json"
            metrics = read_json(root / validation)
            if (entry["checkpoint_sha256"] != meta["files"][f"models/{name}.pt"]
                    or entry["validation_sha256"] != meta["files"][validation]
                    or entry["val_f1_macro"] != metrics["f1_macro"]
                    or entry["best_epoch"] != metrics["epoch"]
                    or metrics["n_samples"] != 378 or metrics["split"] != "val" or metrics["model"] != name
                    or not 0 <= metrics["f1_macro"] <= 1):
                raise ValueError(f"Selección de validación inconsistente: {name}")
            scores[name] = metrics["f1_macro"]
        if selection["selected_model"] != max(scores, key=scores.get):
            raise ValueError("El candidato debe coincidir con el ganador de validación.")
        yield root, selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    winner = export(args.runs, args.output)
    print(f"Candidato fijado por validación: {winner}. ZIP: {args.output}")
