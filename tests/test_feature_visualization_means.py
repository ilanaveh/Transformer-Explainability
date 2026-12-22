"""Dataset means from saved maps, without APViT or original input files."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from feature_visualization.cli import parse_args
from feature_visualization.emotion_labels import image_key, load_raf_labels
from feature_visualization.mean_maps import average_saved_maps, create_means, load_cached_means


class MeanMapTests(unittest.TestCase):
    def test_explicit_mean_selection_does_not_scan_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.txt'
            labels.write_text('test_0001.jpg 4\n')
            for source in ('features', 'aggregate', 'gradcam'):
                values = np.ones((2, 3, 3)) if source == 'features' else np.ones((3, 3))
                self.save_input(root, source, 'test_0001', values, source=source)
                extra = ['--by-emotion', '--labels-file', str(labels), '--mean-source', source,
                         '--models', 'm1', '--sigmas', '0', '--layers', 'extractor.body.2']
                if source == 'aggregate':
                    extra.extend(['--p', '2'])
                if source == 'gradcam':
                    extra.extend(['--class-index', '0'])
                args = self.args(root, *extra)
                create_means(args)
                with mock.patch.object(Path, 'rglob', side_effect=AssertionError('no recursive scans')):
                    with mock.patch.object(Path, 'glob', side_effect=AssertionError('explicit paths require no discovery')):
                        groups = load_cached_means(args)
                self.assertEqual(len(groups), 1)
                self.assertEqual(groups[0]['emotion'], 'Happy')

    def test_unspecified_selection_reads_only_matching_mean_filenames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save_input(root, 'a', 'a', np.ones((2, 3, 3)))
            args = self.args(root)
            create_means(args)
            folder = root / 'output/mean_feature_maps/m1_test0'
            (folder / 'unrelated.json').write_text('not JSON')
            (folder / 'extractor_body_2_mean_features_summary_p2_emotions.json').write_text('not JSON')
            with mock.patch.object(Path, 'rglob', side_effect=AssertionError('no recursive scans')):
                self.assertEqual(len(load_cached_means(args)), 1)

    def test_means_from_another_maps_directory_are_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_a, source_b = root / 'a', root / 'b'
            self.save_input(source_a, 'a', 'a', np.ones((2, 3, 3)))
            self.save_input(source_b, 'b', 'b', np.full((2, 3, 3), 10))
            args = self.args(source_a)
            args.output_dir = root / 'shared_output'
            create_means(args)
            args.maps_dir = source_b
            groups = create_means(args)
            np.testing.assert_array_equal(groups[0]['mean_map'], 10)

    def test_partial_resume_extends_means_and_fills_missing_layers(self):
        for source in ('features', 'aggregate'):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = self.args(root, '--mean-source', source)
                values = np.ones((2, 3, 3) if source == 'features' else (3, 3))
                self.save_input(root, 'a', 'a', values, source=source)
                self.save_input(root, 'b', 'a', values, source=source, layer='other')
                first, second = create_means(args)
                Path(str(second['prefix']) + '.npz').unlink()
                with mock.patch('numpy.load', wraps=np.load) as reader, \
                        mock.patch('numpy.savez_compressed', wraps=np.savez_compressed) as writer:
                    self.assertEqual(len(create_means(args)), 2)
                    self.assertEqual(writer.call_count, 1)
                    self.assertNotIn(root / 'a.npz', [call.args[0] for call in reader.call_args_list])
                    writer.reset_mock()
                    create_means(args)
                    writer.assert_not_called()
                self.save_input(root, 'c', 'c', values * 3, source=source)
                groups = create_means(args)
                updated = next(group for group in groups if group['info']['layer'] != 'other')
                np.testing.assert_array_equal(updated['mean_map'], values * 2)

    def test_saved_means_reused_without_opening_individual_maps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save_input(root, 'a', 'a', np.ones((2, 3, 3)))
            self.save_input(root, 'b', 'b', np.full((2, 3, 3), 3))
            args = self.args(root)
            create_means(args)
            real_load = np.load
            opened = []
            def mean_only_load(path, *positional, **kwargs):
                opened.append(Path(path))
                self.assertIn('mean_feature_maps', Path(path).parts)
                return real_load(path, *positional, **kwargs)
            with mock.patch('feature_visualization.mean_maps.np.load', side_effect=mean_only_load):
                with mock.patch('feature_visualization.mean_maps.average_saved_maps', side_effect=AssertionError('must reuse means')):
                    groups = create_means(args)
            self.assertEqual(len(opened), 1)
            np.testing.assert_array_equal(groups[0]['mean_map'], 2)
            # A forced rebuild includes all inputs.
            self.save_input(root, 'c', 'c', np.full((2, 3, 3), 8))
            args.recompute_means = True
            refreshed = create_means(args)
            self.assertEqual(len(refreshed[0]['images']), 3)
            np.testing.assert_array_equal(refreshed[0]['mean_map'], 4)

    def test_cached_emotion_row_requires_neither_source_arrays_nor_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.txt'
            labels.write_text('test_0001.jpg 4\ntest_0002.jpg 6\n')
            for i in (1, 2):
                self.save_input(root, str(i), 'test_{:04d}'.format(i), np.ones((2, 3, 3)))
            args = self.args(root, '--by-emotion', '--labels-file', str(labels), '--emotion-layout', 'row')
            create_means(args)
            # Simulate unavailable per-image arrays and label source.
            labels.unlink()
            for name in ('1.npz', '1.json', '2.npz', '2.json'):
                (root / name).unlink()
            # A direct mean-data input directory is supported too.
            args.maps_dir = root / 'output/mean_feature_maps'
            args.output_dir = root / 'new_output'
            with mock.patch('feature_visualization.mean_maps.average_saved_maps', side_effect=AssertionError('must reuse')):
                groups = create_means(args)
            self.assertEqual({g['emotion'] for g in groups}, {'Happy', 'Angry'})
            self.assertTrue(list((root / 'new_output').rglob('*_emotions.npz')))

    def test_cache_filters_and_global_vs_emotion_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save_input(root, 'a', 'a', np.ones((2, 3, 3)))
            self.save_input(root, 'b', 'a', np.ones((2, 3, 3)), model='m2', sigma=8)
            args = self.args(root)
            create_means(args)
            args.checkpoints, args.blurs = ['m2'], [8]
            groups = create_means(args)
            self.assertEqual(len(groups), 1)
            self.assertIn('/m2/', groups[0]['info']['checkpoint'])
            args.layers = ['extractor.body.0']
            with self.assertRaisesRegex(ValueError, 'No matching per-image'):
                create_means(args)

    def test_emotion_row_has_one_column_per_class_and_shared_scale(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.txt'
            labels.write_text('test_0001.jpg 4\ntest_0002.jpg 6\n')
            peak = np.zeros((2, 5, 5))
            peak[:, 2, 2] = 2
            self.save_input(root, 'a', 'test_0001', np.ones((2, 5, 5)))
            self.save_input(root, 'b', 'test_0002', peak)
            args = self.args(root, '--by-emotion', '--labels-file', str(labels),
                             '--emotion-layout', 'row', '--no-data-only')
            with mock.patch('matplotlib.pyplot.subplots', wraps=plt.subplots) as subplots:
                create_means(args)
            self.assertEqual(subplots.call_count, 1)
            self.assertEqual(subplots.call_args.args[:2], (1, 2))
            folder = root / 'output/mean_feature_maps/m1_test0/by_emotion'
            prefix = folder / 'extractor_body_2_mean_features_summary_p2_emotions'
            self.assertEqual(len(list(folder.rglob('*.png'))), 1)
            self.assertTrue(Path(str(prefix) + '.png').is_file())
            with np.load(str(prefix) + '.npz') as data:
                np.testing.assert_array_equal(data['emotions'], ['Happy', 'Angry'])
                np.testing.assert_allclose(data['display_maps'][0, 1:4, 1:4], 1 / 9)
                self.assertEqual(data['display_maps'][1, 2, 2], 1)
                self.assertEqual(data['raw_spatial_maps'][1, 2, 2], 4)
            metadata = json.loads(Path(str(prefix) + '.json').read_text())
            self.assertEqual(metadata['color_limits'], [0, 1])

    def test_combined_emotion_data_only_and_spatial_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.txt'
            labels.write_text('test_0001.jpg 4\n')
            self.save_input(root, 'a', 'test_0001', np.full((3, 3), 2), source='aggregate')
            args = self.args(root, '--by-emotion', '--labels-file', str(labels),
                             '--emotion-layout', 'row', '--mean-source', 'aggregate')
            with mock.patch.dict('sys.modules', {'matplotlib': None}):
                create_means(args)
            path = root / 'output/mean_feature_maps/m1_test0/by_emotion/extractor_body_2_mean_aggregate_p2_emotions.npz'
            with np.load(path) as data:
                self.assertEqual(data['raw_spatial_maps'].shape, (1, 3, 3))
                np.testing.assert_allclose(data['raw_spatial_maps'], 2)
            self.assertFalse(list((root / 'output').rglob('*.png')))
            self.assertEqual(len(average_saved_maps(args)[0]), 1)

    def test_emotion_means_use_raf_ground_truth_and_keep_model_sigma_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'list_patition_label.txt'
            labels.write_text('test_0001.jpg 4\ntest_0002.jpg 4\ntest_0003.jpg 6\n')
            self.save_input(root, 'a', 'test_0001_aligned', np.ones((2, 3, 3)))
            self.save_input(root, 'b', 'test_0002_112', np.full((2, 3, 3), 3))
            self.save_input(root, 'c', 'test_0003', np.full((2, 3, 3), 9))
            self.save_input(root, 'model2', 'test_0001', np.full((2, 3, 3), 10), model='m2')
            self.save_input(root, 'sigma8', 'test_0001', np.full((2, 3, 3), 20), sigma=8)
            args = self.args(root, '--by-emotion', '--labels-file', str(labels))
            groups = create_means(args)
            self.assertEqual(len(groups), 4)
            folder = root / 'output/mean_feature_maps/m1_test0/by_emotion'
            with np.load(folder / 'Happy/extractor_body_2_mean_features.npz') as data:
                np.testing.assert_array_equal(data['mean_features'], 2)
                self.assertEqual(int(data['count']), 2)
                self.assertEqual(str(data['emotion']), 'Happy')
                self.assertEqual(int(data['raf_label']), 4)
            with np.load(folder / 'Angry/extractor_body_2_mean_features.npz') as data:
                np.testing.assert_array_equal(data['mean_features'], 9)
                self.assertEqual(int(data['count']), 1)
            metadata = json.loads((folder / 'Happy/extractor_body_2_mean_features.json').read_text())
            self.assertEqual(metadata['grouping'], 'ground_truth_emotion')
            self.assertEqual(metadata['labels_file'], str(labels.resolve()))
            self.assertEqual(len(average_saved_maps(args)[0]), 4)

    def test_emotion_grouping_never_uses_gradcam_target_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.txt'
            labels.write_text('test_0001.jpg 1\ntest_0002.jpg 6\n')
            for number in (1, 2):
                self.save_input(root, str(number), 'test_{:04d}'.format(number), np.ones((3, 3)), source='gradcam')
            args = self.args(root, '--by-emotion', '--labels-file', str(labels), '--mean-source', 'gradcam')
            groups, _ = average_saved_maps(args)
            self.assertEqual({group['emotion'] for group in groups}, {'Surprise', 'Angry'})
            self.assertTrue(all(group['info']['target_class'] == 0 for group in groups))

    def test_raf_labels_and_missing_label_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / 'labels.txt'
            labels.write_text('test_0001.jpg 1\n')
            self.assertEqual(load_raf_labels(labels)['test_0001'], (1, 'Surprise'))
            self.assertEqual(image_key(r'C:\images\test_0001_aligned_112.jpg'), 'test_0001')
            self.save_input(root, 'missing', 'test_0002', np.ones((2, 3, 3)))
            args = self.args(root, '--by-emotion', '--labels-file', str(labels))
            with self.assertRaisesRegex(ValueError, 'No RAF-DB ground-truth label'):
                average_saved_maps(args)
            labels.write_text('test_0001.jpg 0\n')
            with self.assertRaisesRegex(ValueError, 'expected 1-7'):
                load_raf_labels(labels)
            labels.write_text('test_0001.jpg 1\ntest_0001_aligned.jpg 4\n')
            with self.assertRaisesRegex(ValueError, 'conflicting labels'):
                load_raf_labels(labels)

    def save_input(self, root, name, image, values, model='m1', sigma=0, layer='extractor.body.2', source='features'):
        prefix = root / name
        prefix.parent.mkdir(parents=True, exist_ok=True)
        settings = dict(image='/test/{}.jpg'.format(image), checkpoint='/work_dirs/{}/epoch_40.pth'.format(model),
                        layer=layer, blur=sigma, image_size=112)
        if source == 'aggregate':
            settings['p'] = 2
        elif source == 'gradcam':
            settings.update(method='gradcam', target_class=0)
        np.savez_compressed(str(prefix) + '.npz', **{'features' if source == 'features' else 'raw_map': values})
        Path(str(prefix) + '.json').write_text(json.dumps(settings))

    def args(self, root, *extra):
        return parse_args(['--mode', 'mean_features', '--maps-dir', str(root),
                           '--output-dir', str(root / 'output'), '--data-only', *extra])

    def test_raw_signed_mean_grouping_and_duplicate_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = np.stack([np.full((3, 3), 2), np.full((3, 3), -2)])
            b = a * 2
            self.save_input(root, 'a', 'a', a)
            self.save_input(root, 'b', 'b', b)
            self.save_input(root, 'duplicate_a', 'a', a)
            self.save_input(root, 'different_model', 'a', a, model='m2')
            self.save_input(root, 'different_sigma', 'a', b, sigma=8)
            self.save_input(root, 'different_layer', 'a', a, layer='extractor.body.1')
            args = self.args(root)
            groups, duplicates = average_saved_maps(args)
            self.assertEqual(len(groups), 4)
            self.assertEqual(duplicates, 1)
            group = next(g for g in groups if len(g['images']) == 2)
            np.testing.assert_array_equal(group['mean_map'], (a + b) / 2)
            with mock.patch.dict('sys.modules', {'matplotlib': None}):
                create_means(args)
            prefix = root / 'output/mean_feature_maps/m1_test0/extractor_body_2_mean_features'
            with np.load(str(prefix) + '.npz') as saved:
                np.testing.assert_array_equal(saved['mean_features'], (a + b) / 2)
                self.assertEqual(int(saved['count']), 2)
            metadata = json.loads(Path(str(prefix) + '.json').read_text())
            self.assertEqual(metadata['image_count'], 2)
            self.assertEqual(len(metadata['source_files']), 2)
            self.assertFalse(list((root / 'output').rglob('*.png')))
            # Running again does not accidentally include previous mean files.
            self.assertEqual(len(average_saved_maps(args)[0]), 4)

    def test_filters_need_no_checkpoint_or_image_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.ones((2, 3, 3))
            self.save_input(root, 'a', 'a', values)
            self.save_input(root, 'b', 'a', values, model='m2')
            self.save_input(root, 'c', 'a', values, sigma=8)
            args = self.args(root, '--models', 'm1', '--sigmas', '8', '--layers', 'extractor.body.2')
            groups, _ = average_saved_maps(args)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]['info']['blur'], 8)
            self.assertEqual(args.checkpoints, ['m1'])

    def test_spatial_mean_precedes_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save_input(root, 'a', 'a', np.array([[1., 0.], [0., 0.]]), source='aggregate')
            self.save_input(root, 'b', 'b', np.array([[0., 3.], [0., 0.]]), source='aggregate')
            args = self.args(root, '--mean-source', 'aggregate', '--border', '0')
            create_means(args)
            path = root / 'output/mean_feature_maps/m1_test0/extractor_body_2_mean_aggregate_p2.npz'
            with np.load(path) as saved:
                np.testing.assert_allclose(saved['mean_map'], [[0.5, 1.5], [0, 0]])
                np.testing.assert_allclose(saved['display_map'], [[0.25, 0.75], [0, 0]])

    def test_figures_and_shape_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save_input(root, 'a', 'a', np.ones((2, 3, 3)))
            args = self.args(root, '--no-data-only')
            create_means(args)
            self.assertEqual(len(list((root / 'output').rglob('*.png'))), 1)
            png = next((root / 'output').rglob('*.png'))
            with mock.patch('numpy.savez_compressed') as writer:
                with mock.patch('feature_visualization.mean_maps.plot_mean') as plot:
                    create_means(args)
                    plot.assert_not_called()
                    png.unlink()
                    create_means(args)
                    plot.assert_called_once()
                writer.assert_not_called()
            self.save_input(root, 'b', 'b', np.ones((2, 4, 4)))
            with self.assertRaises(ValueError):
                average_saved_maps(args)

    def test_gradcam_classes_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save_input(root, 'a', 'a', np.ones((3, 3)), source='gradcam')
            self.save_input(root, 'b', 'b', np.ones((3, 3)), source='gradcam')
            settings = json.loads((root / 'b.json').read_text())
            settings['target_class'] = 1
            (root / 'b.json').write_text(json.dumps(settings))
            args = self.args(root, '--mean-source', 'gradcam')
            self.assertEqual(len(average_saved_maps(args)[0]), 2)
            args.class_index = 1
            self.assertEqual(len(average_saved_maps(args)[0]), 1)


if __name__ == '__main__':
    unittest.main()
