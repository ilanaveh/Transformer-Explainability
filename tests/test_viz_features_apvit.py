"""Check direct weight exports and intermediate outputs independently of APViT."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from apvit_model_names import MODEL_DISPLAY_NAMES

from viz_features_apvit import (aggregate_spatial, aggregation_display, capture_feature_maps,
                                model_display_name, model_runs, save_aggregation, save_filters, save_model_comparison,
                                save_visualization)


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, return_loss=False):
        return self.relu(self.conv(x))


class FeatureVisualizationTests(unittest.TestCase):
    def test_all_blurs_cartesian_runs_and_comparison(self):
        args = SimpleNamespace(checkpoints=[Path('work_dirs/a/epoch.pth'), Path('work_dirs/b/epoch.pth')],
                               blurs=[0, 4, 8], all_blurs=True, p=2, border=1,
                               image=Path('face.jpg'))
        runs = list(model_runs(args))
        self.assertEqual([(r.model_index, r.blur) for r in runs],
                         [(0, 0), (0, 4), (0, 8), (1, 0), (1, 4), (1, 8)])
        with tempfile.TemporaryDirectory() as directory:
            args.output_dir = Path(directory)
            results = [dict(checkpoint=str(run.checkpoint), label='model{}'.format(run.model_index),
                            model_index=run.model_index, blur=run.blur, image=Image.new('RGB', (8, 8)),
                            maps={'body': np.ones((5, 5)) * (i + 1)}) for i, run in enumerate(runs)]
            save_model_comparison(results, args, 'body')
            prefix = Path(directory) / 'compare_models/all_blurs_input_sigmas_0_4_8/face_body_p2'
            with np.load(str(prefix) + '.npz') as data:
                np.testing.assert_array_equal(data['pairs'], [[0, 3], [1, 4], [2, 5]])
                self.assertEqual(data['display_maps'].shape, (6, 5, 5))
                np.testing.assert_allclose(data['differences'], 0)
            metadata = json.loads(Path(str(prefix) + '.json').read_text())
            self.assertTrue(metadata['all_blurs'])
            self.assertTrue(Path(str(prefix) + '_models.png').is_file())
            self.assertTrue(Path(str(prefix) + '_differences.png').is_file())

    def test_display_names(self):
        for name, label in MODEL_DISPLAY_NAMES.items():
            self.assertEqual(model_display_name('work_dirs/{}/epoch_40.pth'.format(name)), label)
        self.assertEqual(model_display_name('work_dirs/other_model/epoch_40.pth'), 'other_model')

    def test_model_comparison_exports_all_pairs_and_shared_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), p=2, border=1,
                                   image=Path('face.jpg'))
            raw_a = np.ones((5, 5))
            raw_b = np.full((5, 5), 1e9)
            raw_b[1:-1, 1:-1] = np.arange(1, 10).reshape(3, 3)
            results = [dict(checkpoint='{}.pth'.format(i), label='model{}_test{}'.format(i, i),
                            blur=i, image=Image.new('RGB', (8, 8)), maps={'body': raw})
                       for i, raw in enumerate((raw_a, raw_b, raw_a * 10))]
            save_model_comparison(results, args, 'body')
            prefix = Path(directory) / 'compare_models/input_sigmas_0_1_2/face_body_p2'
            with np.load(str(prefix) + '.npz') as data:
                np.testing.assert_array_equal(data['pairs'], [[0, 1], [0, 2], [1, 2]])
                np.testing.assert_allclose(data['display_maps'].sum(axis=(1, 2)), 1)
                np.testing.assert_allclose(data['differences'][0],
                                           data['display_maps'][0] - data['display_maps'][1])
                np.testing.assert_allclose(data['differences'][1], 0)
                self.assertFalse(data['differences'][:, ~data['valid_mask']].any())
                peak = float(data['display_maps'].max())
                diff_peak = float(np.abs(data['differences']).max())
            metadata = json.loads(Path(str(prefix) + '.json').read_text())
            np.testing.assert_allclose(metadata['color_limits'], [0, peak])
            np.testing.assert_allclose(metadata['difference_color_limits'], [-diff_peak, diff_peak])
            self.assertTrue(Path(str(prefix) + '_models.png').is_file())
            self.assertTrue(Path(str(prefix) + '_differences.png').is_file())
            results[1]['maps']['body'] = np.ones((4, 4))
            with self.assertRaises(ValueError):
                save_model_comparison(results, args, 'body')

    def test_model_blur_pairing(self):
        args = SimpleNamespace(checkpoints=[Path('a.pth'), Path('b.pth')], blurs=[8],
                               output_dir=Path('output'))
        runs = list(model_runs(args))
        self.assertEqual([run.blur for run in runs], [8, 8])
        self.assertEqual([run.checkpoint for run in runs], args.checkpoints)
        runs[0].output_dir = Path('changed')
        self.assertEqual(runs[1].output_dir, Path('output'))
        args.blurs = [0, 4]
        self.assertEqual([run.blur for run in model_runs(args)], [0, 4])
        args.blurs = [0, 4, 8]
        with self.assertRaises(ValueError):
            list(model_runs(args))

    def test_border_does_not_affect_scale_and_opacity_is_uniform(self):
        raw = np.full((5, 5), 1e8)
        raw[1:-1, 1:-1] = np.arange(9).reshape(3, 3)
        display, alpha, mask, limit = aggregation_display(raw)
        self.assertAlmostEqual(limit, 8 / 36)
        self.assertAlmostEqual(display.sum(), 1)
        self.assertFalse(alpha[~mask].any())
        np.testing.assert_array_equal(alpha[mask], 0.5)
        with self.assertRaises(ValueError):
            aggregation_display(np.ones((2, 2)))

    def test_aggregation_math_and_invariances(self):
        features = np.array([[[-1, 2]], [[3, -4]]], dtype=np.float32)
        raw, normalized = aggregate_spatial(features, p=2)
        np.testing.assert_allclose(raw, [[5, 10]])
        np.testing.assert_allclose(normalized, [[1/3, 2/3]])
        np.testing.assert_allclose(aggregate_spatial(features, p=1)[0], [[2, 3]])
        np.testing.assert_allclose(aggregate_spatial(features[::-1], p=2)[0], raw)
        np.testing.assert_allclose(aggregate_spatial(features * 10, p=2)[1], normalized)
        self.assertFalse(aggregate_spatial(np.zeros((3, 2, 2)))[1].any())
        np.testing.assert_allclose(aggregate_spatial(np.ones((2, 2, 2)))[1], 0.25)
        for p in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                aggregate_spatial(features, p)
        with self.assertRaises(ValueError):
            aggregate_spatial(np.full((2, 2, 2), np.nan))

    def test_aggregation_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), p=2, border=1,
                                   checkpoint=Path('work_dirs/RAF_blur8/epoch_40.pth'),
                                   image=Path('face.jpg'), image_size=8, blur=8)
            features = np.arange(60).reshape(3, 4, 5)
            save_aggregation(features, Image.new('RGB', (8, 8)), args, 'extractor.body.2')
            prefix = Path(directory) / 'face_extractor_body_2_aggregate_p2'
            with np.load(str(prefix) + '.npz') as data:
                np.testing.assert_allclose(data['raw_map'], np.mean(features ** 2, axis=0))
                self.assertAlmostEqual(float(data['normalized_map'].sum()), 1)
                self.assertFalse(data['overlay_alpha'][~data['valid_mask']].any())
                self.assertAlmostEqual(float(data['display_map'].sum()), 1)
            self.assertTrue(Path(str(prefix) + '.png').is_file())
            metadata = json.loads(Path(str(prefix) + '.json').read_text())
            self.assertEqual(metadata['p'], 2)
            self.assertEqual(metadata['feature_shape'], [3, 4, 5])

    def test_hooks_preserve_pre_activation_values_and_model(self):
        torch.manual_seed(1)
        model = SmallModel().eval()
        tensor = torch.randn(1, 3, 8, 8)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with torch.no_grad():
            expected = model.conv(tensor).clone()
        captured = capture_feature_maps(model, tensor, ['conv', 'relu'])
        np.testing.assert_allclose(captured['conv'], expected[0].numpy())
        np.testing.assert_allclose(captured['relu'], expected.clamp_min(0)[0].numpy())
        self.assertTrue((captured['conv'] < 0).any())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key])
        self.assertFalse(model.conv._forward_hooks)
        self.assertFalse(model.relu._forward_hooks)

    def test_failed_capture_removes_hooks(self):
        model = SmallModel().eval()
        with self.assertRaises(ValueError):
            capture_feature_maps(model, torch.zeros(2, 3, 8, 8), ['conv', 'relu'])
        self.assertFalse(model.conv._forward_hooks)
        self.assertFalse(model.relu._forward_hooks)

    def test_exports_keep_exact_weights_and_features(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), channels=[0, 2], top_k=3,
                                   input_channels=[0, 1], checkpoint=Path('test.pth'),
                                   image=Path('face.jpg'), image_size=8, blur=0)
            conv = nn.Conv2d(4, 4, 3, groups=2)
            save_filters(conv, 'conv', args)
            with np.load(Path(directory) / 'conv_filters.npz') as data:
                np.testing.assert_array_equal(data['weights'], conv.weight.detach().numpy())
                np.testing.assert_array_equal(data['bias'], conv.bias.detach().numpy())
                np.testing.assert_array_equal(data['input_channels'], [0, 1])
            metadata = json.loads((Path(directory) / 'conv_filters.json').read_text())
            self.assertEqual(metadata['groups'], 2)
            features = np.zeros((4, 8, 8), dtype=np.float32)
            features[2] = -2
            save_visualization(features, Image.new('RGB', (8, 8)), args, 'conv')
            with np.load(Path(directory) / 'face_conv_features.npz') as data:
                np.testing.assert_array_equal(data['features'], features)
            self.assertEqual(len(list(Path(directory).iterdir())), 6)
            with self.assertRaises(ValueError):
                save_filters(nn.ReLU(), 'relu', args)


if __name__ == '__main__':
    unittest.main()
