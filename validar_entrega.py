"""Comprueba la inferencia CPU de la entrega real con una foto del usuario."""
import argparse
import math
from pathlib import Path

from inferencia import LABELS, classify, load_delivery, open_image
from resultados import active_results, active_v2


def verify_inference(image_path, version=None):
    v2 = active_v2() if version != "V1" else None
    version = version or ("V2" if v2 else "V1")
    run = v2 if version == "V2" else active_results()
    if run is None:
        raise ValueError("Primero importa el ZIP de resultados de Colab.")
    name, model, transform = load_delivery(run, version)
    probabilities = classify(open_image(image_path), model, transform)
    if (tuple(probabilities) != LABELS or any(not 0 <= p <= 1 for p in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6)):
        raise ValueError("La predicción no es una distribución válida de seis clases.")
    return name, probabilities


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", type=Path)
    parser.add_argument("--version", choices=("V1", "V2"))
    args = parser.parse_args()
    name, scores = verify_inference(args.imagen, args.version)
    print(f"Modelo: {name}\nCategoría predicha: {max(scores, key=scores.get)}")
    for label, probability in scores.items():
        print(f"{label}: {probability:.2%}")
