"""Copia únicamente evidencias ligeras de una ejecución a reports/analista2."""
import argparse
from pathlib import Path
import shutil

from entrenar_analista2 import ROOT

ALLOWED = {
    'manifest.json', 'status.json', 'training.log', 'history.csv', 'history.json',
    'validation_best.json', 'per_class_best.csv', 'val_predictions_best.csv',
    'confusion_matrix_best.csv', 'confusion_matrix_best.png', 'curves.png',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/efficientnet_b0_inicial')
    args = parser.parse_args()
    run = args.run.resolve()
    if not (run / 'manifest.json').is_file():
        parser.error('La carpeta no contiene una ejecución identificable.')
    destination = ROOT / 'reports/analista2' / run.name
    destination.mkdir(parents=True, exist_ok=True)
    for name in sorted(ALLOWED):
        path = run / name
        if path.is_file():
            if path.stat().st_size > 10 * 1024 * 1024:
                raise ValueError(f'Evidencia inesperadamente grande: {path}')
            shutil.copy2(path, destination / name)
    print(f'Evidencia ligera guardada en {destination}')


if __name__ == '__main__':
    main()
