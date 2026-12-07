"""Run after installing requirements: python -m unittest -v test_lightweight.py"""
import tempfile
import unittest
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.transform import from_origin

from data import TreeFinderTiles, CachedTreeFinderTiles, split_table
from loss import treefinder_loss
from metrics import Confusion
from types import SimpleNamespace
from model import convert_dinov2_vitl14_to_vitl16, register_module_list_aliases
from scenario_data import scenario_tables, SCENARIOS


class TestTreeFinderBaseline(unittest.TestCase):
    def test_all_released_scenario_splits(self):
        csv_path = Path(__file__).resolve().parent / 'tile_info224_v3.csv'
        expected = {
            'random': (11152, 1239, 3097),
            'e_to_w': (8324, 925, 6240),
            'w_to_e': (5616, 624, 9249),
            'colorado': (971, 108, 14410),
            'climate': (5168, 575, 9746),
            'climate_hard': (2456, 273, 12760),
            'forest': (6825, 759, 7224),
            'forest_hard': (2185, 243, 12380),
        }
        self.assertEqual(set(expected), set(SCENARIOS))
        for scenario, sizes in expected.items():
            with self.subTest(scenario=scenario):
                tables = scenario_tables(csv_path, scenario, 42)
                self.assertEqual(tuple(len(tables[k]) for k in ('train', 'val', 'test')), sizes)
        random_42 = scenario_tables(csv_path, 'random', 42)
        for seed in (2025, 2026):
            other = scenario_tables(csv_path, 'random', seed)
            self.assertEqual(tuple(len(other[k]) for k in ('train', 'val', 'test')),
                             expected['random'])
            self.assertNotEqual(set(other['test'].FileName),
                                set(random_42['test'].FileName))

    def test_registered_module_aliases_preserve_layer_identity(self):
        class AliasBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)
                self.layers = [self.linear]

            def forward(self, x):
                return self.layers[0](x)

        model = AliasBlock()
        layer = model.linear
        before = model(torch.ones(1, 2))
        register_module_list_aliases(model)
        self.assertIsInstance(model.layers, torch.nn.ModuleList)
        self.assertIs(model.layers[0], layer)
        self.assertEqual(len(list(model.parameters())), 2)
        self.assertTrue(torch.equal(model(torch.ones(1, 2)), before))

    def test_metrics_aggregate_and_mask(self):
        c = Confusion()
        c.add(torch.tensor([[[[1, 1], [0, 0]]]]),
              torch.tensor([[[[1, 0], [1, 0]]]]),
              torch.tensor([[[[1, 1], [0, 1]]]]))
        c.add(torch.tensor([[[[0]]]]), torch.tensor([[[[1]]]]),
              torch.tensor([[[[1]]]]))
        metrics = c.compute()
        self.assertEqual(metrics['counts'], {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 1})
        self.assertAlmostEqual(metrics['f1'], 0.5)
        self.assertAlmostEqual(metrics['iou'], 1 / 3)

    def test_loss_shape_and_invalid_pixels(self):
        logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
        target = torch.tensor([[[[1., 0.], [0., 0.]]]])
        valid = torch.tensor([[[[1, 1], [0, 0]]]], dtype=torch.bool)
        loss, pieces = treefinder_loss(logits, target, valid)
        self.assertAlmostEqual(float(pieces['bce']), np.log(2), places=5)
        loss.backward()
        self.assertEqual(float(logits.grad[0, 0, 1, 0]), 0.0)

    def test_official_state_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'info.csv'
            pd.DataFrame({'FileName': [f'AL{i:05}.tif' for i in range(20)] +
                         [f'CO{i:05}.tif' for i in range(3)],
                         'State': ['AL'] * 20 + ['CO'] * 3}).to_csv(path, index=False)
            parts = split_table(path, 42)
            self.assertEqual([len(parts[k]) for k in ('train', 'val', 'test')], [18, 2, 3])
            self.assertEqual(set(parts['test'].State), {'CO'})

    def test_tile_rgb_label_and_valid_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            arr = np.zeros((5, 224, 224), dtype=np.uint8)
            arr[0] = 255
            arr[3] = 123
            arr[4, 0, 0] = 1
            arr[4, 0, 1] = 255
            with rasterio.open(directory / 'AL00000.tif', 'w', driver='GTiff',
                               height=224, width=224, count=5, dtype='uint8',
                               transform=from_origin(0, 0, 1, 1)) as dst:
                dst.write(arr)
            ds = TreeFinderTiles(pd.DataFrame({'FileName': ['AL00000.tif']}), directory)
            sample = ds[0]
            self.assertEqual(tuple(sample['rgb'].shape), (3, 224, 224))
            self.assertEqual(float(sample['rgb'][0, 0, 0]), 1.0)
            self.assertEqual(float(sample['label'][0, 0, 0]), 1.0)
            self.assertFalse(bool(sample['valid'][0, 0, 1]))
            self.assertEqual(float(sample['label'][0, 0, 1]), 0.0)
            np.save(directory / 'train.npy', arr[None])
            cached = CachedTreeFinderTiles(pd.DataFrame({'FileName': ['AL00000.tif']}),
                                           directory / 'train.npy', False)[0]
            for key in ('rgb', 'label', 'valid'):
                self.assertTrue(torch.equal(sample[key], cached[key]))

    def test_bundled_cache_order_digests(self):
        package = Path(__file__).resolve().parent
        reference = json.loads((package / 'cache_reference.json').read_text())
        ids = json.loads((package / 'cache_tile_ids.json').read_text())
        for split, names in ids.items():
            self.assertEqual(len(names), reference['counts'][split])
            paths = '\n'.join(reference['source_tile_dir'] + '/' + name for name in names)
            self.assertEqual(hashlib.sha256(paths.encode()).hexdigest(),
                             reference['digests'][split])


    def test_convert_dinov2_vitl14_to_vitl16(self):
        class DummyPatchEmbeddings(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = (14, 14)
                self.image_size = (518, 518)
                self.num_patches = 37 * 37
                self.projection = torch.nn.Conv2d(3, 1024, kernel_size=14, stride=14)

        class DummyEmbeddings(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 14
                self.patch_embeddings = DummyPatchEmbeddings()
                self.position_embeddings = torch.nn.Parameter(torch.randn(1, 1370, 1024))

        class DummyDino(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    patch_size=14, hidden_size=1024, num_hidden_layers=24, image_size=518
                )
                self.embeddings = DummyEmbeddings()

        dino = DummyDino()
        orig_cls = dino.embeddings.position_embeddings[:, :1].detach().clone()
        orig_bias = dino.embeddings.patch_embeddings.projection.bias.detach().clone()
        convert_dinov2_vitl14_to_vitl16(dino)

        proj = dino.embeddings.patch_embeddings.projection
        self.assertEqual(tuple(proj.weight.shape), (1024, 3, 16, 16))
        self.assertEqual(proj.kernel_size, (16, 16))
        self.assertEqual(proj.stride, (16, 16))
        self.assertTrue(torch.equal(proj.bias, orig_bias))
        self.assertEqual(tuple(dino.embeddings.position_embeddings.shape), (1, 1025, 1024))
        self.assertTrue(torch.equal(dino.embeddings.position_embeddings[:, :1], orig_cls))
        self.assertEqual(dino.config.patch_size, 16)
        self.assertEqual(dino.config.image_size, 512)
        self.assertEqual(dino.embeddings.patch_size, 16)
        self.assertEqual(dino.embeddings.patch_embeddings.patch_size, (16, 16))
        self.assertEqual(dino.embeddings.patch_embeddings.image_size, (512, 512))
        self.assertEqual(dino.embeddings.patch_embeddings.num_patches, 1024)
        out = proj(torch.zeros(2, 3, 224, 224))
        self.assertEqual(tuple(out.shape), (2, 1024, 14, 14))
        with self.assertRaises(ValueError):
            convert_dinov2_vitl14_to_vitl16(dino)

if __name__ == '__main__':
    unittest.main()
