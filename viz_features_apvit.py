"""Visualize APViT convolutional kernel weights and intermediate feature maps.

Run with --help for usage. Requires the external APViT checkout and its
dependencies, args_for_build_mdl.json, and an original classifier checkpoint.
Supports kernel weights, feature maps, spatial aggregation, and Grad-CAM.
"""

import argparse
from contextlib import contextmanager
import inspect
import json
import math
import os
from pathlib import Path
import sys

from apvit_model_names import MODEL_DISPLAY_NAMES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apvit-root', type=Path, required=True)
    parser.add_argument('--model-args', type=Path,
                        help='Defaults to APViT_ROOT/args_for_build_mdl.json')
    parser.add_argument('--checkpoint', '--checkpoints', '--models', dest='checkpoints',
                        type=Path, nargs='+', help='One or more model checkpoint paths')
    parser.add_argument('--local-paths', type=Path,
                        default=Path(__file__).resolve().with_name('apvit_paths.local.json'),
                        help='Local overrides for extractor.pretrained and vit.pretrained')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--mode', choices=('filters', 'features', 'both', 'aggregate', 'compare_models', 'gradcam'), default='both')
    parser.add_argument('--class-index', type=int,
                        help='Grad-CAM target class index; defaults to each model/input prediction')
    parser.add_argument('--map-method', choices=('activation', 'gradcam'), default='activation',
                        help='Map method for compare_models (default: activation)')
    parser.add_argument('--p', type=float, default=2,
                        help='Aggregate mean(abs(features)**p) over all channels (default: 2)')
    parser.add_argument('--border', type=int, default=1,
                        help='Exclude this many outer map cells per side in aggregate plots (default: 1)')
    parser.add_argument('--layer', '--layers', dest='layers', nargs='+',
                        help='Named modules; aggregate defaults to extractor.body.2, '
                             'other modes to the first CNN Conv2d')
    parser.add_argument('--list-layers', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path('figures/apvit_features'))
    parser.add_argument('--channels', type=int, nargs='+',
                        help='Output channel indices; defaults to the first top-k channels')
    parser.add_argument('--input-channels', type=int, nargs='+',
                        help='Filter input-channel slices; defaults to the first three')
    parser.add_argument('--top-k', type=int, default=16)
    parser.add_argument('--image-size', type=int, default=112)
    parser.add_argument('--blur', '--blurs', dest='blurs', type=float, nargs='+', default=[0],
                        help='One Gaussian blur radius for all models, or one per checkpoint')
    parser.add_argument('--all-blurs', action='store_true',
                        help='Test every checkpoint at every supplied blur')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0, ...')
    args = parser.parse_args()
    if args.top_k < 1 or args.image_size < 1 or any(not math.isfinite(b) or b < 0 for b in args.blurs):
        parser.error('top-k and image-size must be positive; blur must be nonnegative')
    if not math.isfinite(args.p) or args.p < 1:
        parser.error('--p must be finite and at least 1')
    if args.border < 0:
        parser.error('--border must be nonnegative')
    if args.class_index is not None and args.class_index < 0:
        parser.error('--class-index must be nonnegative')
    if args.mode in ('aggregate', 'compare_models', 'gradcam') and (args.channels is not None or args.input_channels is not None):
        parser.error('aggregation uses all channels; omit --channels and --input-channels')
    if not args.list_layers:
        if args.checkpoints is None:
            parser.error('--checkpoint is required')
        if not args.all_blurs and len(args.blurs) not in (1, len(args.checkpoints)):
            parser.error('Give one --blur for all models, or one blur per checkpoint')
        if args.mode == 'compare_models' and len(args.checkpoints) < 2:
            parser.error('compare_models requires at least two checkpoints')
        if args.mode != 'filters' and args.image is None:
            parser.error('--image is required for features, both, or aggregate mode')
    return args


def model_runs(args):
    """Create independent scalar checkpoint/blur arguments for each model."""
    checkpoints = args.checkpoints or [None]
    if getattr(args, 'all_blurs', False):
        for model_index, checkpoint in enumerate(checkpoints):
            for blur in dict.fromkeys(args.blurs):
                run = argparse.Namespace(**vars(args))
                run.checkpoint = checkpoint
                run.blur = blur
                run.model_index = model_index
                yield run
        return
    if len(args.blurs) not in (1, len(checkpoints)):
        raise ValueError('Give one blur for all models, or one blur per checkpoint.')
    blurs = args.blurs * len(checkpoints) if len(args.blurs) == 1 else args.blurs
    for model_index, (checkpoint, blur) in enumerate(zip(checkpoints, blurs)):
        run = argparse.Namespace(**vars(args))
        run.checkpoint = checkpoint
        run.blur = blur
        run.model_index = model_index
        yield run


def apply_local_paths(config, mapping_path):
    """Resolve pretrained overrides relative to the local mapping file."""
    if not mapping_path.is_file():
        raise FileNotFoundError(
            'Create {} from apvit_paths.example.json and set your local pretrained paths.'
            .format(mapping_path))
    overrides = json.loads(mapping_path.read_text(encoding='utf-8'))
    allowed = {'extractor.pretrained', 'vit.pretrained'}
    if not isinstance(overrides, dict) or set(overrides) != allowed:
        raise ValueError('Local paths JSON must contain exactly: {}.'.format(', '.join(sorted(allowed))))
    resolved = {}
    for key, value in overrides.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Set {} in {} to a local checkpoint file.'.format(key, mapping_path))
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = mapping_path.resolve().parent / path
        if not path.is_file():
            raise FileNotFoundError('{}: local checkpoint does not exist: {}'.format(key, path))
        section, field = key.split('.')
        if not isinstance(config.get(section), dict) or field not in config[section]:
            raise ValueError('Model arguments do not contain {}.'.format(key))
        resolved[key] = str(path.resolve())
    for key, value in resolved.items():
        section, field = key.split('.')
        config[section][field] = value
    return config


@contextmanager
def legacy_pretrained_loading():
    """Allow trusted legacy APViT checkpoints without editing external code."""
    if os.environ.get('TORCH_FORCE_WEIGHTS_ONLY_LOAD', '').lower() in ('1', 'y', 'yes', 'true'):
        raise RuntimeError('TORCH_FORCE_WEIGHTS_ONLY_LOAD is enabled; it conflicts with '
                           'loading legacy APViT pretrained checkpoints.')
    variable = 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'
    previous = os.environ.get(variable)
    os.environ[variable] = '1'
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous


def spatial_output(output):
    """Accept a tensor or the single spatial output of a backbone stage."""
    import torch

    if isinstance(output, (tuple, list)):
        candidates = [item for item in output
                      if isinstance(item, torch.Tensor) and item.ndim == 4]
        if len(candidates) != 1:
            raise ValueError('Layer has multiple/no spatial outputs; select a specific submodule.')
        output = candidates[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[0] != 1:
        raise ValueError('Select a layer returning [1, C, H, W]. Pooled transformer '
                         'tokens cannot be reshaped into a spatial grid.')
    return output


def spatial_tensor(output):
    return spatial_output(output)[0].detach().cpu().numpy().copy()


def compute_gradcam(model, tensor, layers, class_index=None):
    """Grad-CAM from APViT pre-softmax logits; supports frozen backbone weights.

    Reference: Selvaraju et al., https://arxiv.org/abs/1610.02391
    """
    import torch

    modules = dict(model.named_modules())
    captured = {layer: [] for layer in layers}
    handles = []

    def capture(layer, output):
        activation = spatial_output(output)
        captured[layer].append(activation)
        # Prevent downstream in-place operations from altering the captured tensor.
        if isinstance(output, torch.Tensor):
            return output.clone()
        replaced = [item.clone() if item is activation else item for item in output]
        return tuple(replaced) if isinstance(output, tuple) else replaced

    try:
        for layer in layers:
            handles.append(modules[layer].register_forward_hook(
                lambda module, inputs, output, name=layer: capture(name, output)))
        with torch.enable_grad():
            # A differentiable input is needed even when every CNN parameter is frozen.
            scores = model.inference(tensor.detach().clone().requires_grad_(True))
            if not isinstance(scores, torch.Tensor) or scores.ndim != 2 or scores.shape[0] != 1:
                raise ValueError('Grad-CAM requires differentiable logits shaped [1, classes].')
            if not scores.requires_grad:
                raise ValueError('Grad-CAM logits are detached from the computation graph.')
            predicted = int(scores.detach().argmax(dim=1).item())
            target = predicted if class_index is None else class_index
            if target < 0 or target >= scores.shape[1]:
                raise ValueError('class-index must be between 0 and {}.'.format(scores.shape[1] - 1))
            for layer, outputs in captured.items():
                if len(outputs) != 1:
                    raise ValueError('{} must execute exactly once; got {} calls.'.format(layer, len(outputs)))
            activations = [captured[layer][0] for layer in layers]
            gradients = torch.autograd.grad(scores[0, target], activations, allow_unused=True)
            results = {}
            for layer, activation, gradient in zip(layers, activations, gradients):
                if gradient is None:
                    raise ValueError('{} has no differentiable path to the target logit.'.format(layer))
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = (activation * weights).sum(dim=1).clamp_min(0)
                results[layer] = dict(raw_map=cam[0].detach().cpu().numpy().copy(),
                                      channel_weights=weights[0, :, 0, 0].detach().cpu().numpy().copy(),
                                      logits=scores[0].detach().cpu().numpy().copy(),
                                      target_class=target, predicted_class=predicted,
                                      feature_shape=list(activation.shape[1:]))
            return results
    finally:
        for handle in handles:
            handle.remove()


def normalize(values):
    import numpy as np

    low, high = values.min(), values.max()
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


def checkpoint_model_name(checkpoint):
    """Use the directory immediately after work_dirs, or the checkpoint parent."""
    path = Path(str(checkpoint).replace('\\', '/'))
    parts = path.parts
    for index, part in enumerate(parts[:-2]):
        if part == 'work_dirs':
            return parts[index + 1]
    return path.parent.name or path.stem


def model_display_name(checkpoint):
    name = checkpoint_model_name(checkpoint)
    return MODEL_DISPLAY_NAMES.get(name, name)


def aggregate_spatial(features, p=2):
    """Return raw mean(|F|**p) and unit-spatial-sum maps from [C,H,W]."""
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 3 or not all(features.shape):
        raise ValueError('Aggregation requires nonempty [C,H,W] features.')
    if not math.isfinite(p) or p < 1:
        raise ValueError('p must be finite and at least 1.')
    if not np.isfinite(features).all():
        raise ValueError('Features contain nonfinite values.')
    with np.errstate(over='raise', invalid='raise'):
        try:
            raw = np.mean(np.abs(features) ** p, axis=0)
            total = raw.sum()
        except FloatingPointError as error:
            raise ValueError('Aggregation overflow; reduce p or check feature magnitudes.') from error
    normalized = raw / total if total > 0 else np.zeros_like(raw)
    return raw, normalized


def aggregation_display(raw, border=1):
    """Mask border cells before normalization; use uniform overlay opacity."""
    import numpy as np

    if border < 0 or 2 * border >= min(raw.shape):
        raise ValueError('--border must leave at least one interior map cell per dimension.')
    mask = np.ones(raw.shape, dtype=bool)
    if border:
        mask[:] = False
        mask[border:-border, border:-border] = True
    display = np.where(mask, raw, 0.0)
    total = display.sum()
    if total > 0:
        display = display / total
    limit = float(display.max()) or 1.0
    alpha = 0.5 * mask.astype(float)
    return display, alpha, mask, limit


def save_aggregation(features, image, args, layer, gradcam_result=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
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
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    axes[0].imshow(image)
    axes[0].set_title('Model input')
    heatmap = axes[1].imshow(np.ma.array(display, mask=~mask), cmap='gray_r', vmin=0, vmax=limit,
                             interpolation='nearest')
    axes[1].set_title(method_label)
    axes[2].imshow(image)
    rgba = plt.get_cmap('inferno')(display / limit)
    rgba[..., 3] = alpha
    axes[2].imshow(rgba,
                   extent=(-0.5, image.width - 0.5, image.height - 0.5, -0.5),
                   interpolation='bilinear')
    axes[2].set_title('Overlay')
    for axis in axes:
        axis.axis('off')
    fig.colorbar(heatmap, ax=axes[1], fraction=0.046, pad=0.04, label='Fraction of spatial sum')
    overlay_scale = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=0, vmax=limit), cmap='inferno')
    fig.colorbar(overlay_scale, ax=axes[2], fraction=0.046, pad=0.04, label='Fraction of spatial sum')
    fig.suptitle('{} | test blur={:g} | {} | {}'.format(
        model_display_name(args.checkpoint), args.blur, layer, suffix))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / '{}_{}_{}'.format(args.image.stem, layer.replace('.', '_'), suffix)
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)
    arrays = dict(raw_map=raw, normalized_map=normalized, display_map=display,
                  overlay_alpha=alpha, valid_mask=mask)
    if gradcam_result is not None:
        arrays.update({key: gradcam_result[key] for key in
                       ('channel_weights', 'logits', 'target_class', 'predicted_class')})
    np.savez_compressed(str(prefix) + '.npz', **arrays)
    metadata = dict(image=str(args.image.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    layer=layer, p=args.p, feature_shape=list(features.shape) if features is not None else gradcam_result['feature_shape'],
                    aggregation='mean(abs(features)**p, axis=channels)',
                    normalization='divide raw map by spatial sum; zero map remains zero',
                    border=args.border,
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
    Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved {}.png, .npz, and .json'.format(prefix))


def select_channels(count, requested, limit):
    channels = list(range(min(count, limit))) if requested is None else list(requested)
    if not channels or any(c < 0 or c >= count for c in channels):
        raise ValueError('Channel indices must be between 0 and {}.'.format(count - 1))
    return channels


def save_filters(module, layer, args):
    """Plot each output/input kernel slice, without averaging input channels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    if not isinstance(module, torch.nn.Conv2d):
        raise ValueError('Filter visualization requires Conv2d: {}'.format(layer))
    weights = module.weight.detach().cpu().numpy().copy()
    outputs = select_channels(weights.shape[0], args.channels, args.top_k)
    inputs = select_channels(weights.shape[1], args.input_channels, 3)
    # Shared min/max normalization, as in the reference notebook.
    display = normalize(weights)
    fig, axes = plt.subplots(len(outputs), len(inputs), squeeze=False,
                             figsize=(len(inputs) * 2.5, len(outputs) * 2))
    for row, out_channel in enumerate(outputs):
        for col, in_channel in enumerate(inputs):
            axis = axes[row, col]
            axis.imshow(display[out_channel, in_channel], cmap='gray',
                        vmin=0, vmax=1, interpolation='nearest')
            axis.set_title('out {} / in slice {}'.format(out_channel, in_channel), fontsize=9)
            axis.axis('off')
    fig.suptitle('{} | {} | kernels {} | shared min/max scale'.format(
        model_display_name(args.checkpoint), layer, weights.shape))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / '{}_filters'.format(layer.replace('.', '_'))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)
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
    print('Saved {}.png, .npz, and .json'.format(prefix))


def save_visualization(features, image, args, layer):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    channels = select_channels(len(features), args.channels, args.top_k)
    panels = len(channels) + 1
    columns = min(6, panels)
    rows = (panels + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 3, rows * 3), squeeze=False)
    axes = axes.ravel()
    axes[0].imshow(image)
    axes[0].set_title('Model input')
    for axis, channel in zip(axes[1:], channels):
        values = features[channel]
        limit = float(np.abs(values).max()) or 1.0
        axis.imshow(values, cmap='coolwarm', vmin=-limit, vmax=limit)
        axis.set_title('Channel {}'.format(channel))
    for axis in axes:
        axis.axis('off')
    fig.suptitle('{} | {} | C,H,W={}\nChannel color scales are independent; red = positive, blue = negative'
                 .format('{} | {}'.format(model_display_name(args.checkpoint), args.image.name),
                         layer, features.shape))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / '{}_{}_features'.format(args.image.stem, layer.replace('.', '_'))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)
    np.savez_compressed(str(prefix) + '.npz', features=features,
                        channels=np.asarray(channels))
    metadata = dict(image=str(args.image.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    layer=layer, shape=list(features.shape), channels=channels,
                    normalization='independent symmetric color scale per channel; raw values in NPZ',
                    image_size=args.image_size, blur=args.blur,
                    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
    Path(str(prefix) + '.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Saved {}.png, .npz, and .json'.format(prefix))


def main():
    args = parse_args()
    results = []
    for run in model_runs(args):
        result = run_model(run)
        if args.mode == 'compare_models' and not args.list_layers:
            results.append(result)
        if args.list_layers:
            break
    if results:
        for layer in results[0]['maps']:
            save_model_comparison(results, args, layer)


def run_model(args):
    if not (args.apvit_root / 'mmcls').is_dir():
        raise ValueError('--apvit-root must contain the APViT mmcls package.')
    sys.path.insert(0, str(args.apvit_root.resolve()))
    import numpy as np
    import torch
    from PIL import Image, ImageFilter
    from mmcls.models.classifiers.pool_vit import PoolingVitClassifier

    config_path = args.model_args or args.apvit_root / 'args_for_build_mdl.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    config = apply_local_paths(config, args.local_paths)
    config['head']['topk'] = (1,)  #
    # APViT's constructors call torch.load without specifying weights_only.
    # Scope PyTorch's compatibility setting to those trusted pretrained loads.
    with legacy_pretrained_loading():
        model = PoolingVitClassifier(**config)
    if args.list_layers:
        for name, module in model.named_modules():
            details = ' weights={}'.format(tuple(module.weight.shape)) if isinstance(module, torch.nn.Conv2d) else ''
            print('{}: {}{}'.format(name or '<model>', type(module).__name__, details))
        return
    args.output_dir = args.output_dir / '{}_test{:g}'.format(
        checkpoint_model_name(args.checkpoint), args.blur)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    # Only load trusted model files: legacy APViT checkpoints use pickle.
    load_options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        load_options['weights_only'] = False
    checkpoint = torch.load(str(args.checkpoint), **load_options)
    state = checkpoint.get('state_dict', checkpoint)
    state = {key[7:] if key.startswith('module.') else key: value
             for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    modules = dict(model.named_modules())
    layers = args.layers
    if layers is None and args.mode in ('aggregate', 'compare_models', 'gradcam'):
        layers = ['extractor.body.2']
    if layers is None:
        layers = [name for name, module in modules.items()
                  if name.startswith('extractor.') and isinstance(module, torch.nn.Conv2d)][:1]
        if not layers:
            raise ValueError('No CNN extractor Conv2d found; specify --layer explicitly.')
    layers = list(dict.fromkeys(layers))
    for layer in layers:
        if layer not in modules:
            raise ValueError('Unknown layer {!r}; use --list-layers.'.format(layer))
        if args.mode in ('filters', 'both') and not isinstance(modules[layer], torch.nn.Conv2d):
            raise ValueError('Filter visualization requires Conv2d: {}'.format(layer))
    if args.mode in ('filters', 'both'):
        for layer in layers:
            save_filters(modules[layer], layer, args)
    if args.mode == 'filters':
        return
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    if args.blur:
        image = image.filter(ImageFilter.GaussianBlur(args.blur))
    resampling = getattr(Image, 'Resampling', Image)
    image = image.resize((args.image_size, args.image_size), resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32)
    pixels = (pixels - np.array([123.675, 116.28, 103.53], dtype=np.float32)) / np.array(
        [58.395, 57.12, 57.375], dtype=np.float32)
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    use_gradcam = args.mode == 'gradcam' or (args.mode == 'compare_models' and args.map_method == 'gradcam')
    if use_gradcam:
        cams = compute_gradcam(model, tensor, layers, args.class_index)
        if args.mode == 'gradcam':
            for layer in layers:
                save_aggregation(None, image, args, layer, gradcam_result=cams[layer])
            return
        target = cams[layers[0]]['target_class']
        return dict(checkpoint=str(args.checkpoint.resolve()),
                    label='{} (sigma={:g}, class={})'.format(model_display_name(args.checkpoint), args.blur, target),
                    model_index=args.model_index, blur=args.blur, image=image,
                    maps={layer: cams[layer]['raw_map'] for layer in layers},
                    target_class=target, predicted_class=cams[layers[0]]['predicted_class'])
    captured = capture_feature_maps(model, tensor, layers)
    if args.mode == 'compare_models':
        return dict(checkpoint=str(args.checkpoint.resolve()),
                    label='{} (sigma={:g})'.format(model_display_name(args.checkpoint), args.blur),
                    model_index=args.model_index,
                    blur=args.blur, image=image,
                    maps={layer: aggregate_spatial(captured[layer], args.p)[0] for layer in layers})
    for layer in layers:
        if args.mode == 'aggregate':
            save_aggregation(captured[layer], image, args, layer)
        else:
            save_visualization(captured[layer], image, args, layer)


def save_model_comparison(results, args, layer):
    """Compare border-excluded spatial distributions and all signed pair differences."""
    from itertools import combinations
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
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
    prefix = output / '{}_{}_p{:g}'.format(args.image.stem, layer.replace('.', '_'), args.p)
    is_gradcam = getattr(args, 'map_method', 'activation') == 'gradcam'
    if is_gradcam:
        target_suffix = 'predicted' if args.class_index is None else str(args.class_index)
        prefix = output / '{}_{}_gradcam_class{}'.format(args.image.stem, layer.replace('.', '_'), target_suffix)

    model_count = len({result['model_index'] for result in results}) if all_blurs else len(results)
    row_count = 2 * len(sigmas) if all_blurs else 3
    fig, axes = plt.subplots(row_count, model_count, squeeze=False,
                             figsize=(3.5 * model_count, 3 * row_count), constrained_layout=True)
    for index, result in enumerate(results):
        if all_blurs:
            column = result['model_index']
            map_row = 2 * sigmas.index(result['blur'])
            overlay_row = map_row + 1
            if map_row == 0:
                axes[map_row, column].set_title(model_display_name(result['checkpoint']), fontsize=10, wrap=True)
            if column == 0:
                for row, name in ((map_row, 'Map'), (overlay_row, 'Overlay')):
                    axes[row, 0].text(-0.05, 0.5, 'sigma={:g}\n{}'.format(result['blur'], name),
                                      transform=axes[row, 0].transAxes, va='center', ha='right')
        else:
            column, map_row, overlay_row = index, 1, 2
            axes[0, column].imshow(result['image'])
            axes[0, column].set_title('{}: {}'.format(column + 1, result['label']), fontsize=10, wrap=True)
        heatmap = axes[map_row, column].imshow(np.ma.array(maps[index], mask=~mask),
                                        cmap='gray_r', vmin=0, vmax=limit, interpolation='nearest')
        image = result['image']
        axes[overlay_row, column].imshow(image)
        rgba = plt.get_cmap('inferno')(maps[index] / limit)
        rgba[..., 3] = 0.5 * mask.astype(float)
        axes[overlay_row, column].imshow(rgba,
                              extent=(-0.5, image.width - 0.5, image.height - 0.5, -0.5),
                              interpolation='bilinear')
    for axis in axes.ravel():
        axis.axis('off')
    map_axes = axes[0::2, :].ravel().tolist() if all_blurs else axes[1, :].tolist()
    overlay_axes = axes[1::2, :].ravel().tolist() if all_blurs else axes[2, :].tolist()
    fig.colorbar(heatmap, ax=map_axes, label='Fraction of interior spatial sum', shrink=0.8)
    overlay_scale = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(vmin=0, vmax=limit), cmap='inferno')
    fig.colorbar(overlay_scale, ax=overlay_axes, label='Fraction of interior spatial sum', shrink=0.8)
    method_label = 'Grad-CAM' if is_gradcam else 'activation p={:g}'.format(args.p)
    fig.suptitle('{} | {} | {}'.format(args.image.name, layer, method_label))
    fig.savefig(str(prefix) + '_models.png', dpi=180)
    plt.close(fig)

    columns = len(pairs) // len(sigmas) if all_blurs else min(3, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(4 * columns, 4 * rows), constrained_layout=True)
    for axis, difference, (i, j) in zip(axes.ravel(), differences, pairs):
        heatmap = axis.imshow(np.ma.array(difference, mask=~mask), cmap='RdBu_r',
                              vmin=-difference_limit, vmax=difference_limit, interpolation='nearest')
        axis.set_title('Model {} minus model {}\n{} − {}'.format(i + 1, j + 1, labels[i], labels[j]),
                       fontsize=9, wrap=True)
    for axis in axes.ravel():
        axis.axis('off')
    fig.colorbar(heatmap, ax=axes.ravel().tolist(), label='Difference in spatial fraction (red: first > second)', shrink=0.8)
    fig.suptitle('{} | {} | {} signed pair differences'.format(args.image.name, layer, method_label))
    fig.savefig(str(prefix) + '_differences.png', dpi=180)
    plt.close(fig)
    np.savez_compressed(str(prefix) + '.npz', raw_maps=np.stack(raw_maps), display_maps=maps,
                        differences=differences, pairs=np.asarray(pairs), valid_mask=mask,
                        model_labels=np.asarray(labels),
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
    print('Saved {}_models.png, _differences.png, .npz, and .json'.format(prefix))


def capture_feature_maps(model, tensor, layers):
    """Copy hooked outputs immediately, before any downstream in-place operation."""
    import torch

    modules = dict(model.named_modules())
    captured = {layer: [] for layer in layers}
    handles = []
    try:
        for layer in layers:
            handles.append(modules[layer].register_forward_hook(
                lambda module, inputs, output, name=layer:
                captured[name].append(spatial_tensor(output))))
        with torch.no_grad():
            model(tensor, return_loss=False)
    finally:
        for handle in handles:
            handle.remove()
    for layer, outputs in captured.items():
        if len(outputs) != 1:
            raise ValueError('{} must execute exactly once; got {} calls.'.format(layer, len(outputs)))
    return {layer: outputs[0] for layer, outputs in captured.items()}


if __name__ == '__main__':
    main()
