"""APViT loading, local pretrained paths, and model labels."""
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import sys
from .model_names import MODEL_DISPLAY_NAMES


def apply_local_paths(config, mapping_path):
    """Resolve pretrained overrides relative to the local mapping file."""
    if not mapping_path.is_file():
        raise FileNotFoundError(
            'Create {} from feature_visualization/paths.example.json and set your pretrained paths.'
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


def load_model(args):
    """Construct once, then load the complete trained classifier checkpoint."""
    import torch

    torch.set_num_threads(args.threads)
    if not (args.apvit_root / 'mmcls').is_dir():
        raise ValueError('apvit-root must contain APViT/mmcls')
    sys.path.insert(0, str(args.apvit_root.resolve()))
    from mmcls.models.classifiers.pool_vit import PoolingVitClassifier

    config_path = args.model_args or args.apvit_root / 'args_for_build_mdl.json'
    config = apply_local_paths(json.loads(config_path.read_text(encoding='utf-8')), args.local_paths)
    config['head']['topk'] = (1,)
    if 'irse' in args.checkpoint.parent.name:
        config['extractor']['mode'] = 'ir_se'
    with legacy_pretrained_loading():
        model = PoolingVitClassifier(**config)
    if args.checkpoint is not None:
        options = {'map_location': 'cpu'}
        if 'weights_only' in inspect.signature(torch.load).parameters:
            options['weights_only'] = False
        checkpoint = torch.load(str(args.checkpoint), **options)
        state = checkpoint.get('state_dict', checkpoint)
        state = {key[7:] if key.startswith('module.') else key: value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    return model.to(torch.device(device)).eval()


def select_layers(model, args):
    import torch

    modules = dict(model.named_modules())
    layers = args.layers
    if layers is None:
        layers = ['extractor.body.2'] if args.mode in ('aggregate', 'gradcam', 'compare_models') else [
            name for name, module in modules.items()
            if name.startswith('extractor.') and isinstance(module, torch.nn.Conv2d)][:1]
    if not layers:
        raise ValueError('No CNN convolution found; select --layers explicitly')
    for layer in layers:
        if layer not in modules:
            raise ValueError('Unknown layer {}; use --list-layers'.format(layer))
        if args.mode in ('filters', 'both') and not isinstance(modules[layer], torch.nn.Conv2d):
            raise ValueError('Filters require an individual Conv2d: {}'.format(layer))
    return layers


def prepare_image(path, blur, image_size, device):
    import numpy as np
    import torch
    from PIL import Image, ImageFilter

    with Image.open(path) as source:
        image = source.convert('RGB')
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    resampling = getattr(Image, 'Resampling', Image)
    image = image.resize((image_size, image_size), resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32)
    pixels = (pixels - np.array([123.675, 116.28, 103.53], dtype=np.float32)) / np.array(
        [58.395, 57.12, 57.375], dtype=np.float32)
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    return image, tensor
