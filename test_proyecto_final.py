"""Pruebas locales de extremo a extremo con archivos temporales y pesos sin entrenar."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

import evaluar_trashnet as evaluation
import importar_resultados_colab as importer
from entrenar_analista2 import (
    MODELS, ROOT, RUN_SCHEMA, build_model, pretrained_weights, protocol_signature, save_json,
)
from inferencia import CLASS_IDS, LABELS, classify, open_image
from resultados import VALIDATION_FILES, active_results
from test_analista2 import tiny_model
from verificar_trashnet import verify_dataset


class ProjectTests(unittest.TestCase):
    def test_original_dataset_and_splits(self):
        self.assertEqual(verify_dataset(), {"train": 1765, "val": 378, "test": 378, "excluded": 6})

    def test_probabilities_and_invalid_image(self):
        torch.set_num_threads(2)
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        stream = io.BytesIO()
        Image.new("RGBA", (300, 280), (20, 150, 75, 155)).save(stream, format="PNG")
        image = open_image(stream)
        self.assertEqual(image.mode, "RGB")
        with self.assertRaisesRegex(ValueError, "No se pudo leer"):
            open_image(io.BytesIO(b"invalid"))
        for name in MODELS:
            model = build_model(name, None, 6).eval()
            p = classify(image, model, pretrained_weights(config, name).transforms())
            self.assertEqual(tuple(p), LABELS)
            self.assertTrue(all(0 <= value <= 1 for value in p.values()))
            self.assertAlmostEqual(sum(p.values()), 1, places=6)

    def test_app_without_weights(self):
        with patch("resultados.active_results", return_value=None), patch("resultados.active_v2", return_value=None):
            page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        self.assertFalse(page.exception)
        self.assertTrue(any("Importa los resultados" in item.value for item in page.info))

    def test_evaluation_package_import_and_active_app(self):
        # Las métricas de esta prueba son sintéticas y quedan en el directorio temporal.
        torch.set_num_threads(2)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "splits").mkdir()
            (root / "dataset").mkdir()
            runs = root / "runs"
            cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
            cfg["epochs"] = 1
            save_json(root / "config.json", cfg)
            for split in ("train", "val", "test"):
                with (root / f"splits/{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("path", "label", "class_id"))
                    for i in range(378):
                        label = LABELS[i % 6]
                        path = f"dataset/{split}_{i}.png"
                        if split == "test":
                            Image.new("RGB", (224, 224), (i % 255, 100, 130)).save(root / path)
                        writer.writerow((path, label, CLASS_IDS[label]))
            signature = protocol_signature(root)
            for i, name in enumerate(MODELS):
                folder = runs / name
                folder.mkdir(parents=True)
                for file in VALIDATION_FILES:
                    (folder / file).write_bytes(b"test fixture")
                # PNG válidos para comprobar que la app también muestra evidencia.
                for file in ("curves.png", "confusion_matrix_best.png"):
                    Image.new("RGB", (32, 32)).save(folder / file)
                val = {"model": name, "split": "val", "epoch": 1, "n_samples": 378,
                       "accuracy": .5, "precision_macro": .5, "recall_macro": .5,
                       "f1_macro": .4 + .1*i, "confusion_matrix": torch.diag(torch.full((6,), 63)).tolist()}
                save_json(folder / "validation_best.json", val)
                save_json(folder / "status.json", {"state": "completed", "epochs_completed": 1,
                                                    "best_epoch": 1, "best_val_f1_macro": val["f1_macro"]})
                save_json(folder / "history.json", [{"train_seconds": 3, "val_seconds": 1}])
                save_json(folder / "manifest.json", {"signature": signature, "config": cfg, "precision": "amp_fp16"})
                torch.save({"model_name": name, "model_state": tiny_model().state_dict(), "schema": RUN_SCHEMA,
                            "metrics": val, "config": cfg, "signature": signature}, folder / "best.pt")
            zip_path = root / "resultados.zip"
            destination = root / "importados"
            with patch("inferencia.build_model", tiny_model), patch.object(evaluation, "ROOT", root), \
                    patch.object(importer, "ROOT", root):
                selection = evaluation.evaluate(runs, zip_path, device="cpu", workers=0)
                target, name = importer.import_results(zip_path, destination)
                self.assertEqual(name, "resnet50")
                self.assertEqual(name, selection["selected_model"])
                self.assertEqual(active_results(destination), target)
                self.assertEqual(importer.import_results(zip_path, destination), (target, name))
                bad_zip = root / "malformado.zip"
                with ZipFile(bad_zip, "w") as archive:
                    archive.writestr("../escape", "invalid")
                with self.assertRaisesRegex(ValueError, "Estructura"):
                    importer.import_results(bad_zip, destination)
                self.assertEqual(active_results(destination), target)
                selector_label = "Modelo para esta sesión"
                with patch("resultados.active_results", return_value=target), patch("resultados.active_v2", return_value=None):
                    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
                    self.assertFalse(page.exception)
                    selector = next(item for item in page.selectbox if item.label == selector_label)
                    self.assertEqual(selector.options, ["ResNet-50 V1 · respaldo"])
                v2_target = root / "importado-v2"
                v2_target.mkdir()
                save_json(v2_target / "selection.json", {"selected_model": "mobilenet_v3_large"})
                with patch("resultados.active_results", return_value=target), patch("resultados.active_v2", return_value=v2_target):
                    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
                    self.assertFalse(page.exception)
                    selector = next(item for item in page.selectbox if item.label == selector_label)
                    self.assertEqual(selector.options, ["MobileNetV3-Large V2 · definitivo", "ResNet-50 V1 · respaldo"])
                    self.assertEqual(selector.value, "V2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
