"""Comprueba la inferencia CPU de la entrega real con una foto del usuario."""
import argparse
import json
import math
from pathlib import Path

import torch

from entrenar_analista2 import ROOT, protocol_signature
from inferencia import LABELS, classify, load_model, open_image
from resultados import active_results


def verify_inference(image_path):
    run = active_results()
    if run is None:
        raise ValueError("Primero importa el ZIP de resultados de Colab.")
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    name = selection["selected_model"]
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, transform, _ = load_model(run / f"models/{name}.pt", config, name, protocol_signature(ROOT))
    probabilities = classify(open_image(image_path), model, transform)
    if (tuple(probabilities) != LABELS or any(not 0 <= p <= 1 for p in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6)):
        raise ValueError("La predicción no es una distribución válida de seis clases.")
    return name, probabilities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", type=Path)
    args = parser.parse_args()
    name, scores = verify_inference(args.imagen)
    print(f"Modelo: {name}\nCategoría predicha: {max(scores, key=scores.get)}")
    for label, probability in scores.items():
        print(f"{label}: {probability:.2%}")
