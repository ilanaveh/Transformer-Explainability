"""Average saved maps over test images. No APViT/checkpoint loading required.

Example: python feature_visualization/mean_maps.py --maps-dir figures/apvit_features
"""
import json
import os
import re
from zipfile import BadZipFile
import glob
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_visualization.cli import parse_args
from feature_visualization.emotion_labels import RAF_EMOTIONS, image_key, load_raf_labels
from feature_visualization.maps import aggregate_spatial, aggregation_display, select_channels
from feature_visualization.models import checkpoint_model_name, model_display_name


def cached_mean_paths(args):
    """Construct selected paths; use shallow filename discovery only for unspecified dimensions."""
    roots = [args.output_dir / 'mean_feature_maps', args.maps_dir / 'mean_feature_maps']
    scope = None
    if 'mean_feature_maps' in args.maps_dir.parts:
        scope = args.maps_dir.resolve()
        roots.append(next(path for path in (args.maps_dir, *args.maps_dir.parents) if path.name == 'mean_feature_maps'))
    models = list(dict.fromkeys(checkpoint_model_name(value) if len(Path(value).parts) > 1 or Path(value).suffix
                                else str(value) for value in args.checkpoints))
    if args.mean_source == 'features':
        suffix = 'features'
    elif args.mean_source == 'aggregate':
        selected_p = getattr(args, 'mean_p_filter', None)
        suffix = 'aggregate_p*' if selected_p is None else 'aggregate_p{:g}'.format(selected_p)
    else:
        suffix = 'gradcam_class{}'.format('*' if args.class_index is None else args.class_index)
    seen = set()
    for root in dict.fromkeys(path.resolve() for path in roots):
        if not root.is_dir():
            continue
        if models and args.blurs is not None:
            folders = [root / '{}_test{:g}'.format(model, sigma) for model in models for sigma in args.blurs]
        elif models:
            folders = [folder for model in models for folder in sorted(root.glob(glob.escape(model) + '_test*'))]
        elif args.blurs is not None:
            folders = [folder for sigma in args.blurs for folder in sorted(root.glob('*_test{:g}'.format(sigma)))]
        else:
            folders = sorted(root.glob('*_test*'))
        for folder in folders:
            locations = [folder / 'by_emotion' / emotion for emotion in RAF_EMOTIONS.values()] if args.by_emotion else [folder]
            for location in locations:
                if not location.is_dir():
                    continue
                if args.layers:
                    names = ['{}_mean_{}.json'.format(glob.escape(layer.replace('.', '_')), suffix) for layer in args.layers]
                else:
                    names = ['*_mean_{}.json'.format(suffix)]
                for name in names:
                    candidates = sorted(location.glob(name)) if glob.has_magic(name) else [location / name]
                    for path in candidates:
                        resolved = path.resolve()
                        if resolved in seen or path.stem.endswith('_emotions') or not path.is_file():
                            continue
                        if scope is not None and not resolved.is_relative_to(scope):
                            continue
                        seen.add(resolved)
                        yield path


def load_cached_means(args):
    """Load saved means only; do not open any individual-image NPZ files."""
    requested = {checkpoint_model_name(value) if len(Path(value).parts) > 1 or Path(value).suffix
                 else str(value) for value in args.checkpoints}
    groups, seen_groups = [], set()
    for path in cached_mean_paths(args):
        try:
            info = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if info.get('kind') != 'mean_feature_map' or info.get('source') != args.mean_source:
            continue
        if 'mean_feature_maps' not in args.maps_dir.parts:
            # Do not reuse another dataset's means just because output folders match.
            base = args.maps_dir.resolve()
            if not info.get('source_files') or not all(
                    Path(os.path.abspath(source)).is_relative_to(base) for source in info['source_files']):
                continue
        if bool(info.get('emotion')) != getattr(args, 'by_emotion', False):
            continue
        if requested and checkpoint_model_name(info['checkpoint']) not in requested:
            continue
        if args.layers and info['layer'] not in args.layers:
            continue
        if args.blurs is not None and info['blur'] not in args.blurs:
            continue
        if args.mean_source == 'gradcam' and args.class_index is not None and info.get('target_class') != args.class_index:
            continue
        if args.mean_source == 'aggregate' and getattr(args, 'mean_p_filter', None) is not None and info.get('p') != args.mean_p_filter:
            continue
        key = (info['checkpoint'], info['layer'], info['blur'], info['source'], info.get('emotion'),
               info.get('p'), info.get('target_class'), info.get('image_size'),
               tuple(info.get('mean') or ()), tuple(info.get('std') or ()))
        if key in seen_groups:
            continue
        data_path = path.with_suffix('.npz')
        try:
            with np.load(data_path, allow_pickle=False) as saved:
                field = 'mean_map' if 'mean_map' in saved else 'mean_features'
                values = np.asarray(saved[field], dtype=np.float64)
                count = int(saved['count'])
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            continue
        images = set(info['images'])
        expected_dims = 3 if info['source'] == 'features' else 2
        if (values.ndim != expected_dims or not all(values.shape) or not np.isfinite(values).all()
                or count != len(images) or count != info['image_count'] or count < 1):
            continue
        groups.append(dict(info=info, source=info['source'], mean_map=values,
                           images=images, files=info['source_files'], emotion=info.get('emotion'),
                           raf_label=info.get('raf_label'), cached=True, cache_path=path))
        seen_groups.add(key)
    if groups:
        print('Reusing {} saved means.'.format(len(groups)))
    return groups


def pending_sources(args, cached):
    """Discover uncovered exports by filename, without opening already averaged inputs."""
    if cached and 'mean_feature_maps' in args.maps_dir.parts:
        return
    covered = {os.path.normcase(source) for group in cached for source in group['files']}
    models = {checkpoint_model_name(value) if len(Path(value).parts) > 1 or Path(value).suffix
              else str(value) for value in args.checkpoints}

    def selected_folder(name):
        if name in ('mean_feature_maps', 'compare_models'):
            return False
        match = re.fullmatch(r'(.+)_test([0-9]+(?:[.][0-9]+)?(?:e[+-]?[0-9]+)?)', name)
        return not match or ((not models or match[1] in models)
                             and (args.blurs is None or float(match[2]) in args.blurs))

    for folder, dirs, names in os.walk(args.maps_dir.resolve()):
        dirs[:] = [name for name in dirs if selected_folder(name)]
        for name in names:
            if not name.endswith('.npz'):
                continue
            path = os.path.join(folder, name)
            if os.path.normcase(path) in covered:
                continue
            # Standard exports encode source and layer. Keep custom names for metadata discovery.
            suffix = re.search(r'_(features|aggregate_p[-+.0-9eE]+|gradcam_class[0-9]+|filters)\.npz$', name)
            if suffix:
                if suffix[1].startswith('aggregate_p') and args.mean_p_filter is not None:
                    if suffix[1] != 'aggregate_p{:g}'.format(args.mean_p_filter):
                        continue
                if suffix[1].startswith('gradcam_class') and args.class_index is not None:
                    if suffix[1] != 'gradcam_class{}'.format(args.class_index):
                        continue
                if not suffix[1].startswith(args.mean_source):
                    continue
                if args.layers and not any(name[:suffix.start()].endswith('_' + layer.replace('.', '_'))
                                           for layer in args.layers):
                    continue
            yield Path(path)


def average_saved_maps(args, paths=None, cached=()):
    """Stream unnormalized arrays; give each distinct image equal weight."""
    groups = {}
    for group in cached:
        info = group['info']
        signature = (info.get('image_size'), tuple(info.get('mean') or ()), tuple(info.get('std') or ()))
        key = (info['checkpoint'], info['layer'], float(info['blur']), group['source'],
               info.get('p'), info.get('target_class'), signature, group['emotion'])
        groups[key] = group
    by_emotion = getattr(args, 'by_emotion', False)
    if by_emotion and (args.labels_file is None or not args.labels_file.is_file()):
        raise ValueError('Computing emotion means requires a RAF-DB --labels-file; saved means can be plotted without it')
    labels = load_raf_labels(args.labels_file) if by_emotion else None
    requested = {checkpoint_model_name(value) if len(Path(value).parts) > 1 or Path(value).suffix
                 else str(value) for value in args.checkpoints}
    duplicates = 0
    for path in sorted(pending_sources(args, ()) if paths is None else paths):
        settings_path = path.with_suffix('.json')
        if not settings_path.is_file():
            continue
        info = json.loads(settings_path.read_text(encoding='utf-8'))
        # Only per-image outputs, not comparison bundles, filter weights, or means.
        if info.get('kind') == 'mean_feature_map' or not all(key in info for key in ('image', 'checkpoint', 'layer', 'blur')):
            continue
        model = checkpoint_model_name(info['checkpoint'])
        if requested and model not in requested:
            continue
        if args.layers and info['layer'] not in args.layers:
            continue
        if args.blurs is not None and info['blur'] not in args.blurs:
            continue
        with np.load(path, allow_pickle=False) as saved:
            if 'features' in saved:
                source, field = 'features', 'features'
            elif 'raw_map' in saved:
                source = 'gradcam' if info.get('method') == 'gradcam' else 'aggregate'
                field = 'raw_map'
            else:
                continue
            if source != args.mean_source:
                continue
            if source == 'aggregate' and getattr(args, 'mean_p_filter', None) is not None and info.get('p') != args.mean_p_filter:
                continue
            target = info.get('target_class') if source == 'gradcam' else None
            if args.class_index is not None and source == 'gradcam' and target != args.class_index:
                continue
            raf_label, emotion = None, None
            if by_emotion:
                match = labels.get(image_key(info['image']))
                if match is None:
                    raise ValueError('No RAF-DB ground-truth label for {}; check --labels-file'.format(info['image']))
                raf_label, emotion = match
            # Prevent pooling different preprocessing settings, p values, or target classes.
            signature = (info.get('image_size'), tuple(info.get('mean') or ()), tuple(info.get('std') or ()))
            key = (info['checkpoint'], info['layer'], float(info['blur']), source,
                   info.get('p') if source == 'aggregate' else None, target, signature, emotion)
            image_id = str(info['image']).replace('\\', '/')
            if key in groups and image_id in groups[key]['images']:
                duplicates += 1
                continue
            values = np.asarray(saved[field], dtype=np.float64)
            expected_dims = 3 if source == 'features' else 2
            if values.ndim != expected_dims or not all(values.shape) or not np.isfinite(values).all():
                raise ValueError('Invalid {} array in {}'.format(source, path))
            if key not in groups:
                groups[key] = dict(info=info, source=source, total=np.zeros_like(values), images=set(), files=[],
                                   emotion=emotion, raf_label=raf_label)
            group = groups[key]
            if group.get('cached'):
                group['total'] = group.pop('mean_map') * len(group['images'])
                group['cached'] = False
            if group['total'].shape != values.shape:
                raise ValueError('Inconsistent map shapes for {}: {}'.format(key[:3], path))
            group['total'] += values
            group['images'].add(image_id)
            group['files'].append(str(path.resolve()))
    if not groups:
        raise ValueError('No matching per-image {} maps found in {}'.format(args.mean_source, args.maps_dir))
    for group in groups.values():
        if not group.get('cached'):
            group['mean_map'] = group.pop('total') / len(group['images'])
    return list(groups.values()), duplicates


def plot_mean(group, args, prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values, info = group['mean_map'], group['info']
    title = '{} | {} | sigma={:g} | mean of {} images'.format(
        model_display_name(info['checkpoint']), info['layer'], info['blur'], len(group['images']))
    if group.get('emotion'):
        title += ' | {}'.format(group['emotion'])
    if group['source'] == 'aggregate':
        title += ' | p={:g}'.format(info['p'])
    elif group['source'] == 'gradcam':
        title += ' | class={}'.format(info['target_class'])
    if group['source'] == 'features':
        channels = select_channels(values.shape[0], args.channels, args.top_k)
        columns = min(6, len(channels))
        rows = (len(channels) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(columns * 3, rows * 3))
        for axis, channel in zip(axes.ravel(), channels):
            limit = float(np.abs(values[channel]).max()) or 1.0
            axis.imshow(values[channel], cmap='coolwarm', vmin=-limit, vmax=limit, interpolation='nearest')
            axis.set_title('Mean channel {}'.format(channel))
        for axis in axes.ravel():
            axis.axis('off')
        title += '\nIndependent symmetric channel scales; red positive, blue negative'
    else:
        display, _, mask, limit = aggregation_display(values, args.border)
        fig, axis = plt.subplots(figsize=(5, 5))
        image = axis.imshow(np.ma.array(display, mask=~mask), cmap='gray_r', vmin=0, vmax=limit, interpolation='nearest')
        axis.axis('off')
        fig.colorbar(image, ax=axis, label='Fraction of interior spatial sum')
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)


def create_means(args):
    groups = [] if getattr(args, 'recompute_means', False) else load_cached_means(args)
    duplicates = 0
    pending = list(pending_sources(args, groups))
    if pending or not groups:
        groups, duplicates = average_saved_maps(args, pending, groups)
    output = args.output_dir / 'mean_feature_maps'
    # Detect naming collisions before writing, so distinct checkpoints/preprocessing never overwrite silently.
    prefixes = set()
    for group in groups:
        info, source = group['info'], group['source']
        folder = output / '{}_test{:g}'.format(checkpoint_model_name(info['checkpoint']), info['blur'])
        if group.get('emotion'):
            folder = folder / 'by_emotion' / group['emotion']
        suffix = source
        if source == 'aggregate':
            suffix += '_p{:g}'.format(info['p'])
        elif source == 'gradcam':
            suffix += '_class{}'.format(info['target_class'])
        prefix = folder / '{}_mean_{}'.format(info['layer'].replace('.', '_'), suffix)
        if prefix in prefixes:
            raise ValueError('Groups have different checkpoints or preprocessing but the same output name: {}'.format(prefix))
        prefixes.add(prefix)
        group['prefix'] = prefix
    for group in groups:
        info, prefix = group['info'], group['prefix']
        prefix.parent.mkdir(parents=True, exist_ok=True)
        values = group['mean_map']
        channels = select_channels(values.shape[0], args.channels, args.top_k) if group['source'] == 'features' else None
        render = not args.data_only and args.emotion_layout in ('separate', 'both')
        if (group.get('cached') and group['cache_path'] == Path(str(prefix) + '.json').resolve()
                and (channels is not None or info.get('border') == args.border)):
            png = Path(str(prefix) + '.png')
            if render and (not png.is_file() or not png.stat().st_size
                           or png.stat().st_mtime_ns < group['cache_path'].stat().st_mtime_ns
                           or info.get('channels') != channels):
                if channels is not None and info.get('channels') != channels:
                    info['channels'] = channels
                    group['cache_path'].write_text(json.dumps(info, indent=2), encoding='utf-8')
                plot_mean(group, args, prefix)
            continue
        arrays = dict(mean_map=values, count=np.asarray(len(group['images'])))
        if group.get('emotion'):
            arrays.update(emotion=np.asarray(group['emotion']), raf_label=np.asarray(group['raf_label']))
        if group['source'] == 'features':
            arrays['mean_features'] = values
        else:
            arrays['display_map'], _, arrays['valid_mask'], _ = aggregation_display(values, args.border)
        np.savez_compressed(str(prefix) + '.npz', **arrays)
        metadata = dict(kind='mean_feature_map', source=group['source'], checkpoint=info['checkpoint'],
                        layer=info['layer'], blur=info['blur'], shape=list(values.shape),
                        image_count=len(group['images']), images=sorted(group['images']), source_files=group['files'],
                        averaging='elementwise arithmetic mean of raw arrays across distinct images; no per-image normalization',
                        p=info.get('p') if group['source'] == 'aggregate' else None,
                        target_class=info.get('target_class') if group['source'] == 'gradcam' else None,
                        image_size=info.get('image_size'), mean=info.get('mean'), std=info.get('std'),
                        border=args.border if group['source'] != 'features' else 0)
        if channels is not None:
            metadata['channels'] = channels
        if group.get('emotion'):
            metadata.update(grouping='ground_truth_emotion', emotion=group['emotion'], raf_label=group['raf_label'],
                            labels_file=info.get('labels_file') if group.get('cached') else str(args.labels_file.resolve()),
                            label_convention='original RAF-DB IDs 1-7, not classifier indices')
        Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        if render:
            plot_mean(group, args, prefix)
        print('Saved {} ({} images)'.format(prefix, len(group['images'])))
    if getattr(args, 'emotion_layout', 'separate') in ('row', 'both'):
        save_emotion_rows(groups, args)
    if duplicates:
        print('Skipped {} duplicate per-image exports.'.format(duplicates))
    return groups


def save_emotion_rows(groups, args):
    """One shared-scale spatial summary per emotion, in a single row."""
    sets = {}
    for group in groups:
        info = group['info']
        signature = (info['checkpoint'], info['layer'], float(info['blur']), group['source'],
                     info.get('p') if group['source'] == 'aggregate' else None,
                     info.get('target_class') if group['source'] == 'gradcam' else None,
                     info.get('image_size'), tuple(info.get('mean') or ()), tuple(info.get('std') or ()))
        sets.setdefault(signature, []).append(group)
    prefixes = set()
    for emotion_groups in sets.values():
        emotion_groups.sort(key=lambda group: group['raf_label'])
        first = emotion_groups[0]
        info, source = first['info'], first['source']
        if source == 'features':
            raw = [aggregate_spatial(group['mean_map'], args.p)[0] for group in emotion_groups]
            suffix = 'features_summary_p{:g}'.format(args.p)
        else:
            raw = [group['mean_map'] for group in emotion_groups]
            suffix = 'aggregate_p{:g}'.format(info['p']) if source == 'aggregate' else 'gradcam_class{}'.format(info['target_class'])
        if len({values.shape for values in raw}) != 1:
            raise ValueError('Emotion-row maps must have matching spatial shapes for {}'.format(info['layer']))
        prepared = [aggregation_display(values, args.border) for values in raw]
        display = np.stack([item[0] for item in prepared])
        mask = prepared[0][2]
        limit = float(display.max()) or 1.0
        folder = args.output_dir / 'mean_feature_maps' / '{}_test{:g}'.format(
            checkpoint_model_name(info['checkpoint']), info['blur']) / 'by_emotion'
        folder.mkdir(parents=True, exist_ok=True)
        prefix = folder / '{}_mean_{}_emotions'.format(info['layer'].replace('.', '_'), suffix)
        if prefix in prefixes:
            raise ValueError('Emotion rows have different preprocessing but the same output name: {}'.format(prefix))
        prefixes.add(prefix)
        emotions = [group['emotion'] for group in emotion_groups]
        counts = [len(group['images']) for group in emotion_groups]
        row_json = Path(str(prefix) + '.json')
        row_npz = Path(str(prefix) + '.npz')
        if all(group.get('cached') for group in emotion_groups) and row_json.is_file() and row_npz.is_file():
            try:
                previous = json.loads(row_json.read_text(encoding='utf-8'))
            except ValueError:
                previous = {}
            if (previous.get('border') == args.border and previous.get('emotions') == emotions
                    and previous.get('image_counts') == counts and row_npz.stat().st_size
                    and all(Path(str(group['prefix']) + '.npz').stat().st_mtime_ns <= row_npz.stat().st_mtime_ns
                            for group in emotion_groups)):
                png = Path(str(prefix) + '.png')
                if not args.data_only and (not png.is_file() or not png.stat().st_size
                                           or png.stat().st_mtime_ns < row_npz.stat().st_mtime_ns):
                    plot_emotion_row(emotion_groups, display, mask, limit, args, prefix)
                continue
        np.savez_compressed(str(prefix) + '.npz', raw_spatial_maps=np.stack(raw), display_maps=display,
                            valid_mask=mask, emotions=np.asarray(emotions), image_counts=np.asarray(counts),
                            raf_labels=np.asarray([group['raf_label'] for group in emotion_groups]))
        metadata = dict(kind='emotion_mean_row', source=source, checkpoint=info['checkpoint'],
                        layer=info['layer'], blur=info['blur'], emotions=emotions, image_counts=counts,
                        mean_files=[str(group['prefix']) + '.npz' for group in emotion_groups],
                        feature_summary='mean_c(abs(mean_images(features))**p)' if source == 'features' else None,
                        p=args.p if source == 'features' else info.get('p'), target_class=info.get('target_class'),
                        normalization='each spatial map divided by its border-excluded spatial sum',
                        color_limits=[0, limit], colormap='gray_r', border=args.border)
        Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        if not args.data_only:
            plot_emotion_row(emotion_groups, display, mask, limit, args, prefix)
        print('Saved emotion row {}'.format(prefix))


def plot_emotion_row(groups, display, mask, limit, args, prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(groups), squeeze=False,
                             figsize=(3.5 * len(groups), 4), constrained_layout=True)
    for axis, group, values in zip(axes.ravel(), groups, display):
        image = axis.imshow(np.ma.array(values, mask=~mask), cmap='gray_r', vmin=0, vmax=limit, interpolation='nearest')
        axis.set_title('{}\nn={}'.format(group['emotion'], len(group['images'])))
        axis.axis('off')
    fig.colorbar(image, ax=axes.ravel().tolist(), label='Fraction of interior spatial sum', shrink=0.8)
    info, source = groups[0]['info'], groups[0]['source']
    method = 'mean-feature summary p={:g}'.format(args.p) if source == 'features' else source
    if source == 'aggregate':
        method += ' p={:g}'.format(info['p'])
    elif source == 'gradcam':
        method += ' class={}'.format(info['target_class'])
    fig.suptitle('{} | {} | sigma={:g} | {}'.format(
        model_display_name(info['checkpoint']), info['layer'], info['blur'], method))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)


def main():
    args = parse_args(['--mode', 'mean_features', *sys.argv[1:]])
    create_means(args)


if __name__ == '__main__':
    main()
