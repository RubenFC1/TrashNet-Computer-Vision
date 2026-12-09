"""Pruebas de protocolo y paquete, sin entrenar ni inferir la muestra reservada."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
import torch

import comparar_generalizacion as evaluation
from entrenar_analista2 import MODELS, ROOT, load_protocol, save_json
from evaluar_externas import read_csv
from exportar_generalizacion import CONFIG, export, file_map, open_experiment, protocol


class GeneralizationTests(unittest.TestCase):
    def test_augmentations_keep_validation_identical(self):
        cfg, _ = protocol()
        photo = Image.effect_noise((420, 340), 50).convert("RGB")
        torch.set_num_threads(2)

        def read_for_transform_test(_root, path, _classes):
            return [r | {"class_id": int(r["class_id"])} for r in read_csv(path)]

        with patch("entrenar_analista2.read_split", side_effect=read_for_transform_test):
            for name in MODELS:
                baseline = load_protocol(ROOT / "config.json", name)
                experiment = load_protocol(CONFIG, name)
                self.assertEqual(experiment[0], cfg)
                self.assertEqual(set(experiment[2]), {"train", "val"})
                self.assertTrue(torch.equal(baseline[6](photo), experiment[6](photo)))
                torch.manual_seed(42)
                samples = [experiment[5](photo) for _ in range(12)]
                self.assertTrue(all(x.shape == (3, 224, 224) and torch.isfinite(x).all() for x in samples))
                self.assertTrue(any(not torch.equal(samples[0], x) for x in samples[1:]))
                for kind in ("ColorJitter", "RandomRotation", "RandomPerspective", "GaussianBlur", "RandomErasing"):
                    self.assertIn(kind, repr(experiment[5]))

    def test_zip_is_validation_only_and_preserves_existing(self):
        cfg, signature = protocol()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = file_map(root)
            for name, path in paths.items():
                if name not in {CONFIG.name, "selection.json"}:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("fixture", encoding="utf-8")
            for index, model in enumerate(MODELS):
                folder = root / model
                f1 = .4 + index / 10
                save_json(folder / "validation_best.json", {"epoch": 1, "f1_macro": f1, "split": "val",
                                                            "n_samples": 378, "model": model})
                save_json(folder / "status.json", {"state": "completed", "epochs_completed": 1,
                                                   "stop_reason": "early_stopping", "best_epoch": 1,
                                                   "best_val_f1_macro": f1})
                save_json(folder / "history.json", [{"epoch": 1}])
                save_json(folder / "manifest.json", {"config": cfg, "signature": signature, "precision": "amp_fp16"})
            destination = root / "v2.zip"
            self.assertEqual(export(root, destination), "resnet50")
            old_bytes = destination.read_bytes()
            self.assertEqual(export(root, destination), "resnet50")
            self.assertEqual(destination.read_bytes(), old_bytes)
            with ZipFile(destination) as archive:
                names = archive.namelist()
                self.assertEqual(len([n for n in names if n.endswith(".pt")]), 3)
                self.assertFalse(any("test" in name or "last.pt" in name for name in names))
            with open_experiment(destination) as (unpacked, selection):
                self.assertEqual(selection["selected_model"], "resnet50")
                self.assertTrue((unpacked / "models/resnet50.pt").is_file())
            invalid = root / "original.zip"
            with ZipFile(invalid, "w") as archive:
                archive.writestr("baseline", "fixture")
            original_bytes = invalid.read_bytes()
            with self.assertRaises(ValueError):
                export(root, invalid)
            self.assertEqual(invalid.read_bytes(), original_bytes)

    def test_notebook_uses_t4_validation_and_independent_locations(self):
        path = ROOT / "notebooks/Generalizacion_TrashNet_Colab.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        source = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
        ast.parse(source)
        self.assertIn("proyecto_final_v2", source)
        self.assertIn("experimento/generalizacion-v2", source)
        self.assertIn(CONFIG.name, source)
        self.assertIn("exportar_generalizacion.py", source)
        self.assertNotIn("evaluar_trashnet.py", source)
        self.assertNotIn("comparar_generalizacion.py", source)

    def test_reserved_candidate_is_locked_before_reading_photos(self):
        audit = {"manifiestos": {"externa_3": "sample"}, "coincidencias": 0, "cotejo_sha256": "audit"}
        selection = {"selected_model": "resnet50", "models": {"resnet50": {"checkpoint_sha256": "old"}},
                     "protocol": {"config": "v2"}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with (patch.object(evaluation, "LOCAL", root), patch.object(evaluation, "digest", return_value="audit"),
                  patch.object(evaluation, "manifests_signature", return_value=audit["manifiestos"]),
                  patch.object(evaluation, "read_json", side_effect=lambda p: audit if p.name == "auditoria.json"
                               else json.loads(p.read_text(encoding="utf-8"))),
                  patch.object(evaluation, "reserve_sources", side_effect=RuntimeError("interrupted")) as read):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    evaluation.final_reserved(root, selection, False)
                self.assertTrue((root / "reservada/candidato_fijado.json").is_file())
                selection["models"]["resnet50"]["checkpoint_sha256"] = "new"
                with self.assertRaisesRegex(ValueError, "otro candidato"):
                    evaluation.final_reserved(root, selection, False)
                read.assert_called_once()

    def test_diagnostic_compares_paired_rows_and_never_opens_reserve(self):
        def sources(folder, _photos, _download):
            self.assertIn(folder, {evaluation.FIRST, evaluation.SECOND})
            return read_csv(folder / "fuentes.csv")

        def candidate_rows(rows, _photos, _candidate):
            return [{"id": row["id"], "expected": row["expected"], "predicted": row["expected"],
                     "background": row["background"], "model": model} for model in MODELS for row in rows]

        with TemporaryDirectory() as temp:
            root = Path(temp)
            with (patch.object(evaluation, "checked_sources", side_effect=sources),
                  patch.object(evaluation, "run_inference", side_effect=candidate_rows)):
                evaluation.diagnostic(root, root, False)
            changes = read_csv(root / "cambios.csv")
            self.assertEqual(len(changes), 6)
            self.assertEqual({int(r["n"]) for r in changes}, {36, 60})
            self.assertEqual(len(read_csv(root / "predicciones.csv")), (36 + 60) * 3 * 2)
            self.assertTrue(all(float(r["accuracy_v2"]) == 1.0 for r in changes))


if __name__ == "__main__":
    unittest.main()
