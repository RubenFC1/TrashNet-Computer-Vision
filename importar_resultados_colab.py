"""Importa una entrega final de Colab y activa su modelo en la aplicación."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import torch

from entrenar_analista2 import MODELS, ROOT, digest, protocol_signature
from inferencia import load_model
from resultados import FORMAT, LOCAL_RESULTS, required_files


def import_results(archive_path, destination=LOCAL_RESULTS):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    identifier = digest(archive_path)
    target = destination / identifier
    paths = required_files()
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    signature = protocol_signature(ROOT, include_test=True)
    test_sha = signature.pop("test")
    with TemporaryDirectory(dir=destination, prefix="importando-") as temporary, ZipFile(archive_path) as archive:
        staged = Path(temporary) / "entrega"
        entries = archive.infolist()
        if (len(entries) != len(paths) + 1 or {i.filename for i in entries} != paths | {"bundle.json"}
                or sum(i.file_size for i in entries) > 512 * 1024**2
                or archive.getinfo("bundle.json").file_size > 50_000):
            raise ValueError("Estructura o tamaño del ZIP incompatible.")
        bundle = json.loads(archive.read("bundle.json"))
        if bundle["format"] != FORMAT or set(bundle["files"]) != paths:
            raise ValueError("Manifiesto de entrega incompatible.")
        for name in paths | {"bundle.json"}:
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)
            if name != "bundle.json" and digest(path) != bundle["files"][name]:
                raise ValueError(f"Archivo dañado o distinto del manifiesto: {name}")
        selection = json.loads((staged / "selection.json").read_text(encoding="utf-8"))
        selected = selection["selected_model"]
        if (json.loads((staged / "config.json").read_text(encoding="utf-8")) != cfg
                or selection["protocol"] != signature or selection["test_sha256"] != test_sha
                or selection["metric"] != "val_f1_macro" or selection["tie_order"] != list(MODELS)
                or set(selection["models"]) != set(MODELS)):
            raise ValueError("La entrega corresponde a otro protocolo o particiones.")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        scores = {}
        for name in MODELS:
            report = staged / "reports" / name
            best = selection["models"][name]
            path = staged / f"models/{name}.pt"
            if (digest(path) != best["checkpoint_sha256"]
                    or digest(report / "validation_best.json") != best["validation_sha256"]):
                raise ValueError(f"Selección y archivos incompatibles: {name}")
            model, _, metrics = load_model(path, cfg, name, signature)
            val = json.loads((report / "validation_best.json").read_text(encoding="utf-8"))
            test = json.loads((report / "test.json").read_text(encoding="utf-8"))
            if (metrics != val or best["val_f1_macro"] != val["f1_macro"]
                    or not 0 <= val["f1_macro"] <= 1 or val["epoch"] != best["best_epoch"]
                    or test["model"] != name or test["split"] != "test"
                    or test["epoch"] != val["epoch"] or test["n_samples"] != 378 or val["n_samples"] != 378):
                raise ValueError(f"Métricas y checkpoint incompatibles: {name}")
            scores[name] = val["f1_macro"]
            del model
        if selected != max(scores, key=scores.get):
            raise ValueError("El modelo activo debe ser el ganador de validación.")
        if target.exists():
            if (not target.is_dir() or any(not (target / p).is_file() or digest(target / p) != bundle["files"][p]
                                           for p in paths)):
                raise ValueError("La entrega anterior con este identificador fue alterada. Se conserva.")
        else:
            staged.rename(target)
        pointer = destination / "ACTIVO.tmp"
        pointer.write_text(identifier + "\n", encoding="utf-8")
        pointer.replace(destination / "ACTIVO")
    return target, selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    try:
        folder, model = import_results(args.zip)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, EOFError, BadZipFile) as error:
        parser.exit(1, f"Importación rechazada: {error}\n")
    print(f"Modelo activo: {model}\nResultados: {folder}")
