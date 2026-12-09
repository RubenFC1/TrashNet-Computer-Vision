"""Estructura compartida del ZIP y ubicación local de resultados."""
from pathlib import Path

from entrenar_analista2 import MODELS, ROOT

FORMAT = 1
LOCAL_RESULTS = ROOT / "entrega" / "resultados"
LOCAL_RESULTS_V2 = ROOT / "entrega" / "resultados_v2"
REPORT_V2 = ROOT / "reports" / "generalizacion_v2" / "resultados"
VALIDATION_FILES = (
    "manifest.json", "status.json", "history.csv", "history.json", "curves.png",
    "validation_best.json", "per_class_best.csv", "val_predictions_best.csv",
    "confusion_matrix_best.csv", "confusion_matrix_best.png",
)
TEST_FILES = (
    "test.json", "test_per_class.csv", "test_predictions.csv", "errors.csv",
    "confusions.csv", "examples.png", "validation_matrix_normalizada.png",
    "validation_matrix_normalizada.csv", "test_matrix_absoluta.png", "test_matrix_absoluta.csv",
    "test_matrix_normalizada.png", "test_matrix_normalizada.csv", "environments.json",
)


def required_files():
    return {"config.json", "selection.json", "reports/comparison.csv", "reports/comparison.png"} | {
        f"models/{model}.pt" for model in MODELS} | {
        f"reports/{model}/{name}" for model in MODELS for name in VALIDATION_FILES + TEST_FILES}


def active_results(root=LOCAL_RESULTS):
    pointer = root / "ACTIVO"
    if not pointer.is_file():
        return None
    name = pointer.read_text(encoding="utf-8").strip()
    if not name or len(name) != 64 or any(char not in "0123456789abcdef" for char in name):
        raise ValueError("Identificador de resultados inválido.")
    run = Path(root) / name
    if not run.is_dir():
        raise FileNotFoundError("No se encontró la entrega activa.")
    return run


def active_v2():
    return active_results(LOCAL_RESULTS_V2)
