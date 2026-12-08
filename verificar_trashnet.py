"""Comprueba el dataset descargado y las particiones versionadas, sin regenerarlas."""
import csv
import hashlib
import json
from zipfile import ZipFile

from entrenar_analista2 import ROOT, digest, read_split, resolve_inside, protocol_signature
from preparar_trashnet import ARCHIVE, ARCHIVE_SHA256

ORIGINAL = {
    "config": "aef04c6b32908e62e42409ffaa3083a546131a1d891b7cac59bf446fbaf82c59",
    "train": "1793df88464a6c8ab59b3faa3334a648d76961a25f065cb075279ae220c3ecc1",
    "val": "2de4e96db95c75b9caa80d20630cbd9c9cb4fd885aced761073128bdf0a75146",
    "test": "bcc3a7a64bec91e161c893fdb333bae257457a2ae4271887a40610db423e1961",
}
COUNTS = {"train": 1765, "val": 378, "test": 378}


def verify_dataset():
    if protocol_signature(ROOT, include_test=True) != ORIGINAL or digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("El protocolo, las particiones o el ZIP difieren de los originales.")
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    dataset = cfg["dataset"]
    paths, hashes = set(), set()
    with ZipFile(ARCHIVE) as archive:
        for name, count in COUNTS.items():
            rows = read_split(ROOT, resolve_inside(ROOT, dataset["splits"][name]), dataset["class_to_id"])
            if len(rows) != count:
                raise ValueError(f"Conteo incorrecto en {name}.")
            for row in rows:
                path = row["path"]
                if not path.startswith(f"dataset/{row['label']}/"):
                    raise ValueError(f"Carpeta y etiqueta incompatibles: {path}")
                member = "dataset-resized/" + path.removeprefix("dataset/")
                content = hashlib.sha256(archive.read(member)).hexdigest()
                if path in paths or content in hashes or digest(ROOT / path) != content:
                    raise ValueError(f"Imagen repetida o distinta al ZIP oficial: {path}")
                paths.add(path)
                hashes.add(content)
        official = {"dataset/" + name.removeprefix("dataset-resized/") for name in archive.namelist()
                    if name.startswith("dataset-resized/") and name.lower().endswith(".jpg")}
    with (ROOT / "reports/integrity.csv").open(encoding="utf-8", newline="") as stream:
        excluded = {row["path"] for row in csv.DictReader(stream)}
    if len(excluded) != 6 or excluded & paths or paths | excluded != official:
        raise ValueError("La cobertura de las particiones y las seis exclusiones no coincide.")
    return {**COUNTS, "excluded": len(excluded)}


if __name__ == "__main__":
    print("TrashNet verificado:", verify_dataset())
