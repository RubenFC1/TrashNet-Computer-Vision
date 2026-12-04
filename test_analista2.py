"""Pruebas de protocolo y reanudación; datos artificiales, sin métricas experimentales."""
import argparse
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader

import entrenar_analista2 as training


def tiny_model(*_args):
    return nn.Sequential(nn.Conv2d(3, 4, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(.4), nn.Linear(4, 6))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        (training.ROOT / 'tmp').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=training.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.cfg = json.loads((training.ROOT / 'config.json').read_text(encoding='utf-8'))
        self.cfg['loss']['weights_by_class_id'] = [1.] * 6
        (self.root / 'splits').mkdir()
        (self.root / 'dataset').mkdir()
        for split in ('train', 'val'):
            with (self.root / f'splits/{split}.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['path', 'label', 'class_id'])
                for label, index in self.cfg['dataset']['class_to_id'].items():
                    path = f'dataset/{split}_{index}.png'
                    Image.new('RGB', (240, 250), (20 + index * 30, 150, 50)).save(self.root / path)
                    writer.writerow([path, label, index])
        # Este archivo deliberadamente inválido nunca debe abrirse.
        (self.root / 'splits/test.csv').write_text('NO ABRIR TEST', encoding='utf-8')
        self.write_config()

    def tearDown(self):
        self.temp.cleanup()

    def write_config(self):
        (self.root / 'config.json').write_text(json.dumps(self.cfg), encoding='utf-8')

    def test_loads_only_train_val_and_deterministic_validation(self):
        original_open = Path.open
        def guarded(path, *args, **kwargs):
            self.assertNotEqual(path.name, 'test.csv', 'Se intentó abrir test.csv')
            return original_open(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            for name in training.MODELS:
                cfg, root, rows, cw, weights, train_tf, val_tf, _ = training.load_protocol(self.root / 'config.json', name)
                self.assertEqual(set(rows), {'train', 'val'})
                np.testing.assert_allclose(cw, np.ones(6))
                dataset = training.TrashNetDataset(root, rows['val'], val_tf)
                a, target, _ = dataset[0]
                b, _, _ = dataset[0]
                self.assertEqual(tuple(a.shape), (3, 224, 224))
                self.assertTrue(torch.equal(a, b))
                with Image.open(root / rows['val'][0]['path']) as image:
                    self.assertTrue(torch.equal(a, weights.transforms()(image.convert('RGB'))))

    def test_rejects_train_validation_overlap(self):
        (self.root / 'splits/val.csv').write_bytes((self.root / 'splits/train.csv').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Fuga'):
            training.load_protocol(self.root / 'config.json', 'efficientnet_b0')

    def test_rejects_inconsistent_class_weight(self):
        self.cfg['loss']['weights_by_class_id'][0] = 9
        self.write_config()
        with self.assertRaisesRegex(ValueError, 'conteos'):
            training.load_protocol(self.root / 'config.json', 'efficientnet_b0')

    def test_rejects_wrong_label_and_path_escape(self):
        path = self.root / 'splits/train.csv'
        original = path.read_text(encoding='utf-8')
        path.write_text(original.replace('cardboard,0', 'glass,0'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'inconsistentes'):
            training.load_protocol(self.root / 'config.json', 'efficientnet_b0')
        with self.assertRaisesRegex(ValueError, 'fuera'):
            training.resolve_inside(self.root, '../otra_imagen.jpg')

    def test_metrics_with_missing_predictions(self):
        metrics = training.classification_metrics(list(range(6)), [0, 0, 2, 3, 4, 4], list('abcdef'))
        self.assertAlmostEqual(metrics['accuracy'], 4/6)
        self.assertAlmostEqual(metrics['f1_macro'], 5/9)
        self.assertEqual(metrics['per_class'][1]['precision'], 0)
        self.assertEqual(np.array(metrics['confusion_matrix']).sum(), 6)

    def test_weighted_loss_aggregation_incomplete_batch(self):
        logits = torch.tensor([[2., 0.], [0., 2.], [1., 2.]])
        labels = torch.tensor([0, 1, 0])
        loader = DataLoader([(logits[i], labels[i], str(i)) for i in range(3)], batch_size=2)
        weights = torch.tensor([3., 1.])
        criterion = nn.CrossEntropyLoss(weight=weights, reduction='sum')
        metrics, predictions = training.run_epoch(nn.Identity(), loader, criterion, torch.device('cpu'), ['a', 'b'])
        expected = nn.CrossEntropyLoss(weight=weights)(logits, labels)
        self.assertAlmostEqual(metrics['loss'], float(expected), places=6)
        self.assertEqual(len(predictions), 3)

    def test_both_real_architectures_forward_and_backward(self):
        torch.set_num_threads(2)
        for name in training.MODELS:
            model = training.build_model(name, None, 6)
            outputs = model(torch.randn(2, 3, 224, 224))
            self.assertEqual(tuple(outputs.shape), (2, 6))
            nn.CrossEntropyLoss()(outputs, torch.tensor([0, 5])).backward()
            head = model.classifier[1] if name == 'efficientnet_b0' else model.fc
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertTrue(next(model.parameters()).requires_grad)
            del model

    def test_resume_matches_uninterrupted_training(self):
        args = argparse.Namespace(config=self.root / 'config.json', model='efficientnet_b0', epochs=2,
                                  threads=2, num_workers=0, device='cpu', resume=False,
                                  output_dir=self.root / 'continuous')
        with patch.object(training, 'build_model', tiny_model), patch.object(training, 'plot_reports'):
            training.train(args)
            args.output_dir = self.root / 'resumed'
            args.epochs = 1
            training.train(args)
            args.epochs = 2
            args.resume = True
            training.train(args)
        a = torch.load(self.root / 'continuous/last.pt', weights_only=True)
        b = torch.load(self.root / 'resumed/last.pt', weights_only=True)
        for key in a['model_state']:
            self.assertTrue(torch.equal(a['model_state'][key], b['model_state'][key]), key)
        for x, y in zip(a['history'], b['history']):
            for key in ('train_loss', 'val_loss', 'val_accuracy', 'val_f1_macro'):
                self.assertEqual(x[key], y[key])


if __name__ == '__main__':
    unittest.main(verbosity=2)
