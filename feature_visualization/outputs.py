"""Save numeric map data and settings; import plotting only when requested."""
import json
from pathlib import Path
from .maps import aggregate_spatial, aggregation_display, select_channels
from .models import checkpoint_model_name


def restore_plot(prefix, info, args):
    """Render a missing PNG directly from the saved data, without a forward pass."""
    import numpy as np
    from PIL import Image
    from .plotting import plot_channels, plot_spatial

    layer = info['layer']
    with np.load(str(prefix) + '.npz', allow_pickle=False) as data:
        image = Image.fromarray(data['input_rgb'])
        if args.mode == 'aggregate':
            display, alpha, mask, limit = aggregation_display(data['raw_map'], args.border)
            plot_spatial(image, args, layer, prefix, display, alpha, mask, limit,
                         'All-channel spatial aggregation', 'aggregate_p{:g}'.format(args.p))
            info['plots'] = args.plots
        else:
            plot_channels(data['features'], info['channels'], image, args, layer, prefix)
    if info.get('data_only') or args.mode == 'aggregate':
        info['data_only'] = False
        Path(str(prefix) + '.json').write_text(json.dumps(info, indent=2), encoding='utf-8')


def save_aggregation(features, image, args, layer, gradcam_result=None):
    import numpy as np

    if gradcam_result is None:
        raw, normalized = aggregate_spatial(features, args.p)
        method_label = 'All-channel spatial aggregation'
        suffix = 'aggregate_p{:g}'.format(args.p)
    else:
        raw = np.asarray(gradcam_result['raw_map'], dtype=np.float64)
        normalized = raw / raw.sum() if raw.sum() > 0 else np.zeros_like(raw)
        method_label = 'Grad-CAM (class {})'.format(gradcam_result['target_class'])
        suffix = 'gradcam_class{}'.format(gradcam_result['target_class'])
    display, alpha, mask, limit = aggregation_display(raw, args.border)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / '{}_{}_{}'.format(
        getattr(args, 'image_tag', args.image.stem), layer.replace('.', '_'), suffix)
    if not getattr(args, 'data_only', False):
        from .plotting import plot_spatial
        plot_spatial(image, args, layer, prefix, display, alpha, mask, limit, method_label, suffix)
    arrays = dict(raw_map=raw, normalized_map=normalized, display_map=display, input_rgb=np.asarray(image),
                  overlay_alpha=alpha, valid_mask=mask)
    if gradcam_result is not None:
        arrays.update({key: gradcam_result[key] for key in
                       ('channel_weights', 'logits', 'target_class', 'predicted_class')})
    np.savez_compressed(str(prefix) + '.npz', **arrays)
    metadata = dict(image=str(args.image.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    layer=layer, p=args.p, feature_shape=list(features.shape) if features is not None else gradcam_result['feature_shape'],
                    aggregation='mean(abs(features)**p, axis=channels)',
                    normalization='divide raw map by spatial sum; zero map remains zero',
                    border=args.border, plots=getattr(args, 'plots', ['all']),
                    display='border excluded before spatial normalization and color scaling; '
                            'original grid positions preserved; per-map color limit',
                    colormap='gray_r (white low, black high)',
                    overlay_colormap='inferno',
                    overlay_alpha='constant 0.5 in interior; masked border transparent',
                    raw_spatial_mean=float(raw.mean()), raw_spatial_sum=float(raw.sum()),
                    image_size=args.image_size, blur=args.blur,
                    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
    if gradcam_result is not None:
        metadata.update(method='gradcam', p=None,
                        aggregation='ReLU(sum_c(mean_hw(d logit / d activation_c) * activation_c))',
                        target_class=gradcam_result['target_class'],
                        predicted_class=gradcam_result['predicted_class'])
    metadata['data_only'] = getattr(args, 'data_only', False)
    Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved {}'.format(prefix))


def save_filters(module, layer, args):
    """Plot each output/input kernel slice, without averaging input channels."""
    import numpy as np
    import torch

    if not isinstance(module, torch.nn.Conv2d):
        raise ValueError('Filter visualization requires Conv2d: {}'.format(layer))
    weights = module.weight.detach().cpu().numpy().copy()
    outputs = select_channels(weights.shape[0], args.channels, args.top_k)
    inputs = select_channels(weights.shape[1], args.input_channels, 3)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / '{}_filters'.format(layer.replace('.', '_'))
    if not getattr(args, 'data_only', False):
        from .plotting import plot_filters
        plot_filters(weights, outputs, inputs, args, layer, prefix)
    arrays = dict(weights=weights, output_channels=np.asarray(outputs),
                  input_channels=np.asarray(inputs))
    if module.bias is not None:
        arrays['bias'] = module.bias.detach().cpu().numpy().copy()
    np.savez_compressed(str(prefix) + '.npz', **arrays)
    metadata = dict(layer=layer, checkpoint=str(args.checkpoint.resolve()),
                    shape=list(weights.shape), output_channels=outputs, input_channels=inputs,
                    groups=module.groups, normalization='shared min/max across all weights',
                    note='Input indices are local to each group for grouped convolutions.')
    Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved {}'.format(prefix))


def save_visualization(features, image, args, layer):
    import numpy as np

    channels = select_channels(len(features), args.channels, args.top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / '{}_{}_features'.format(
        getattr(args, 'image_tag', args.image.stem), layer.replace('.', '_'))
    if not getattr(args, 'data_only', False):
        from .plotting import plot_channels
        plot_channels(features, channels, image, args, layer, prefix)
    np.savez_compressed(str(prefix) + '.npz', features=features, input_rgb=np.asarray(image),
                        channels=np.asarray(channels))
    metadata = dict(image=str(args.image.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    layer=layer, shape=list(features.shape), channels=channels,
                    normalization='independent symmetric color scale per channel; raw values in NPZ',
                    image_size=args.image_size, blur=args.blur,
                    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
    metadata['data_only'] = getattr(args, 'data_only', False)
    Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved {}'.format(prefix))


def save_model_comparison(results, args, layer):
    """Compare border-excluded spatial distributions and all signed pair differences."""
    from itertools import combinations
    import numpy as np

    if len(results) < 2:
        raise ValueError('Model comparison requires at least two results.')
    raw_maps = [result['maps'][layer] for result in results]
    if len({raw.shape for raw in raw_maps}) != 1:
        raise ValueError('Comparison requires matching spatial grid shapes at {}.'.format(layer))
    prepared = [aggregation_display(raw, args.border) for raw in raw_maps]
    maps = np.stack([item[0] for item in prepared])
    mask = prepared[0][2]
    limit = float(maps.max()) or 1.0
    all_blurs = getattr(args, 'all_blurs', False)
    sigmas = list(dict.fromkeys(result['blur'] for result in results))
    pairs = list(combinations(range(len(results)), 2))
    if all_blurs:
        # Compare models at the same input sigma, rather than confounding blur and model.
        pairs = [(i, j) for sigma in sigmas for i, j in combinations(range(len(results)), 2)
                 if results[i]['blur'] == results[j]['blur'] == sigma]
    differences = np.stack([maps[i] - maps[j] for i, j in pairs])
    difference_limit = float(np.abs(differences).max()) or 1.0
    labels = [result['label'] for result in results]
    folder_sigmas = sigmas if all_blurs else [result['blur'] for result in results]
    sigma_folder = ('all_blurs_' if all_blurs else '') + 'input_sigmas_' + '_'.join(
        '{:g}'.format(sigma) for sigma in folder_sigmas)
    output = args.output_dir / 'compare_models' / sigma_folder
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / '{}_{}_p{:g}'.format(getattr(args, 'image_tag', args.image.stem), layer.replace('.', '_'), args.p)
    is_gradcam = getattr(args, 'map_method', 'activation') == 'gradcam'
    if is_gradcam:
        target_suffix = 'predicted' if args.class_index is None else str(args.class_index)
        prefix = output / '{}_{}_gradcam_class{}'.format(getattr(args, 'image_tag', args.image.stem), layer.replace('.', '_'), target_suffix)

    if not getattr(args, 'data_only', False):
        from .plotting import plot_comparison
        plot_comparison(results, args, layer, prefix, maps, mask, limit,
                        pairs, differences, difference_limit, labels, all_blurs, sigmas, is_gradcam)
    np.savez_compressed(str(prefix) + '.npz', raw_maps=np.stack(raw_maps), display_maps=maps,
                        differences=differences, pairs=np.asarray(pairs), valid_mask=mask,
                        model_labels=np.asarray(labels), input_rgb=np.stack([np.asarray(r['image']) for r in results]),
                        target_classes=np.asarray([r.get('target_class', -1) for r in results]))
    metadata = dict(image=str(args.image.resolve()), layer=layer, p=args.p, border=args.border,
                    models=[dict(checkpoint=r['checkpoint'], label=r['label'], blur=r['blur']) for r in results],
                    normalization='each map divided by its border-excluded spatial sum',
                    comparison='spatial distributions, not absolute activation magnitudes',
                    overlay_colormap='inferno',
                    all_blurs=all_blurs,
                    difference_scope='model pairs at each common sigma' if all_blurs else 'all model pairs',
                    color_limits=[0, limit], difference_color_limits=[-difference_limit, difference_limit],
                    pairs=pairs, difference_definition='display_maps[i] - display_maps[j]; zero-based pair indices')
    if is_gradcam:
        metadata.update(method='gradcam', p=None,
                        target_classes=[r['target_class'] for r in results],
                        predicted_classes=[r['predicted_class'] for r in results])
    Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved comparison {}'.format(prefix))
