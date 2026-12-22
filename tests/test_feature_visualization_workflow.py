"""Batch/config tests without an external APViT installation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
from torch import nn

from feature_visualization.cli import collect_images, image_tags, parse_args
from feature_visualization.outputs import save_aggregation, save_filters, save_model_comparison, save_visualization
from feature_visualization.workflow import run


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x, return_loss=False):
        return self.conv(x)


class WorkflowTests(unittest.TestCase):
    def setup_inputs(self, root):
        apvit = root / 'APViT'
        for name in ('a', 'b'):
            checkpoint = apvit / 'work_dirs' / name / 'epoch_40.pth'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
        images = []
        for name in ('left', 'right'):
            path = root / name / 'face.png'
            path.parent.mkdir()
            Image.new('RGB', (16, 16), color=(100, 50, 30)).save(path)
            images.append(path)
        return apvit, images

    def test_selected_examples_limit_inference_and_support_relative_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            apvit, _ = self.setup_inputs(root)
            for name in ('test_0001.jpg', 'test_0002_aligned.jpg', 'test_0003.jpg'):
                Image.new('RGB', (16, 16)).save(root / name)
            csv = root / 'selected.csv'
            csv.write_text('selection_group,image_id\na,test_0002\nb,test_0001\nc,test_0002\n')
            args = parse_args(['--apvit-root', str(apvit), '--models', 'a', '--mode', 'features',
                               '--selected-examples', str(csv), '--input-dir', str(root), '--layers', 'conv',
                               '--output-dir', str(root / 'out'), '--data-only'])
            self.assertEqual([p.name for p in args.images], ['test_0002_aligned.jpg', 'test_0001.jpg'])
            with mock.patch('feature_visualization.workflow.load_model', return_value=TinyModel().eval()):
                run(args)
            self.assertEqual(len(list((root / 'out').rglob('*.npz'))), 2)
            config = root / 'run.json'
            config.write_text(json.dumps(dict(apvit_root='APViT', models=['a'], input_dir='.',
                                              selected_examples='selected.csv')))
            self.assertEqual(parse_args(['--config', str(config)]).images, args.images)
            csv.write_text('image_id\ntest_9999\n')
            with self.assertRaises(SystemExit), mock.patch('sys.stderr'):
                parse_args(['--config', str(config)])

    def test_resume_only_missing_inputs(self):
        for mode in ('features', 'aggregate'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                apvit, images = self.setup_inputs(root)
                images.append(root / 'third.png')
                Image.new('RGB', (16, 16)).save(images[-1])
                args = parse_args(['--apvit-root', str(apvit), '--models', 'a', '--mode', mode,
                                   '--images', *map(str, images), '--layers', 'conv', '--image-size', '8',
                                   '--output-dir', str(root / 'outputs'), '--data-only'])
                model = TinyModel().eval()
                with mock.patch('feature_visualization.workflow.load_model', return_value=model) as loader, \
                        mock.patch.object(model, 'forward', wraps=model.forward) as forward:
                    run(args)
                    loader.reset_mock()
                    forward.reset_mock()
                    run(args)
                    loader.assert_not_called()
                    files = sorted((args.output_dir / 'a_test0').glob('*.npz'))
                    self.assertEqual(len(files), 3)
                    files[0].unlink()
                    files[1].with_suffix('.json').unlink()
                    run(args)
                    self.assertEqual(forward.call_count, 2)
                    self.assertTrue(all(path.exists() for path in files))
                    args.data_only = False
                    loader.reset_mock()
                    run(args)
                    loader.assert_not_called()
                    self.assertTrue(all(path.with_suffix('.png').exists() for path in files))
                    args.data_only = True
                    args.recompute = True
                    run(args)
                    self.assertEqual(forward.call_count, 5)

    def test_batch_reuses_models_and_preserves_duplicate_filenames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            apvit, images = self.setup_inputs(root)
            args = parse_args(['--apvit-root', str(apvit), '--models', 'a', 'b',
                               '--images', *map(str, images), '--sigmas', '0', '2', '--all-blurs',
                               '--mode', 'compare_models', '--layers', 'conv', '--image-size', '8',
                               '--data-only', '--output-dir', str(root / 'outputs')])
            with mock.patch('feature_visualization.workflow.load_model', side_effect=lambda _: TinyModel().eval()) as loader:
                with mock.patch.dict(sys.modules, {'feature_visualization.plotting': None, 'matplotlib': None}):
                    run(args)
                self.assertEqual(loader.call_count, 2)
            outputs = root / 'outputs/compare_models/all_blurs_input_sigmas_0_2'
            self.assertEqual(len(list(outputs.glob('*.npz'))), 2)
            self.assertEqual(len(list(outputs.glob('*.json'))), 2)
            self.assertFalse(list(outputs.glob('*.png')))
            sources = set()
            for path in outputs.glob('*.json'):
                sources.add(json.loads(path.read_text())['image'])
            self.assertEqual(sources, {str(path.resolve()) for path in images})
            for path in outputs.glob('*.npz'):
                with np.load(path) as data:
                    self.assertEqual(data['display_maps'].shape, (4, 8, 8))
                    self.assertEqual(data['input_rgb'].shape, (4, 8, 8, 3))
                    np.testing.assert_array_equal(data['pairs'], [[0, 2], [1, 3]])

    def test_config_paths_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.setup_inputs(root)
            config = root / 'run.json'
            config.write_text(json.dumps(dict(apvit_root='APViT', models=['a', 'b'], images=['left/*.png'],
                                              mode='compare_models', sigmas=[0, 2, 4], all_blurs=True,
                                              data_only=True, layers=['conv'], output_dir='results')))
            args = parse_args(['--config', str(config), '--p', '1', '--no-data-only'])
            self.assertEqual(args.p, 1)
            self.assertFalse(args.data_only)
            self.assertEqual(args.blurs, [0, 2, 4])
            self.assertEqual(args.images, [(root / 'left/face.png').resolve()])
            self.assertEqual(args.output_dir, root / 'results')
            self.assertEqual(args.checkpoints[0], (root / 'APViT/work_dirs/a/epoch_40.pth').resolve())

    def test_all_data_exports_work_without_plotting(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), checkpoint=Path('model.pth'), image=Path('face.png'),
                                   data_only=True, channels=None, input_channels=None, top_k=2,
                                   p=2, border=1, image_size=8, blur=0)
            image = Image.new('RGB', (8, 8))
            features = np.ones((3, 5, 5))
            cam = dict(raw_map=np.ones((5, 5)), channel_weights=np.ones(3), logits=np.array([1, 0]),
                       target_class=0, predicted_class=0, feature_shape=[3, 5, 5])
            with mock.patch.dict(sys.modules, {'feature_visualization.plotting': None, 'matplotlib': None}):
                save_aggregation(features, image, args, 'conv')
                save_aggregation(None, image, args, 'conv', cam)
                save_visualization(features, image, args, 'conv')
                save_filters(nn.Conv2d(3, 4, 3), 'conv', args)
            self.assertEqual(len(list(Path(directory).glob('*.npz'))), 4)
            self.assertEqual(len(list(Path(directory).glob('*.json'))), 4)
            self.assertFalse(list(Path(directory).glob('*.png')))

    def test_plot_selection(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory), checkpoint=Path('model.pth'), image=Path('face.png'),
                                   data_only=False, p=2, border=1, image_size=8, blur=0, plots=['overlays'])
            save_aggregation(np.ones((3, 5, 5)), Image.new('RGB', (8, 8)), args, 'conv')
            self.assertEqual(len(list(Path(directory).glob('*.png'))), 1)
            args.plots = ['differences']
            results = [dict(checkpoint='{}.pth'.format(i), label=str(i), blur=0,
                            image=Image.new('RGB', (8, 8)), maps={'conv': np.ones((5, 5))}) for i in range(2)]
            save_model_comparison(results, args, 'conv')
            self.assertTrue(list(Path(directory).rglob('*_differences.png')))
            self.assertFalse(list(Path(directory).rglob('*_models.png')))

    def test_discovery_and_duplicate_tags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, images = self.setup_inputs(root)
            paths = collect_images([str(images[0])], root, recursive=True)
            self.assertEqual(set(paths), {path.resolve() for path in images})
            tags = image_tags(paths)
            self.assertEqual(len(set(tags.values())), 2)
            self.assertEqual(tags, image_tags(paths))
            with self.assertRaises(ValueError):
                collect_images([str(root / '*.jpg')])


if __name__ == '__main__':
    unittest.main()
