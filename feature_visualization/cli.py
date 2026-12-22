"""Command-line/config settings and input discovery. No model imports."""
import argparse
import csv
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

from .emotion_labels import image_key

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXAMPLES = (REPO_ROOT / 'compare_models/attention_maps/NATIVE_RESOLUTION/WITH_POOLING'
                    / 'attention_only/selected_examples/img_id_dict.csv')
DEFAULT_RAF_DIR = REPO_ROOT.parent.parent / 'Data' / 'RAF-DB'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def collect_images(patterns=(), input_dir=None, recursive=False):
    files = []
    for pattern in patterns or ():
        matches = sorted(glob.glob(str(pattern), recursive=recursive))
        if not matches:
            raise ValueError('No images match: {}'.format(pattern))
        files.extend(Path(match) for match in matches)
    if input_dir is not None:
        directory = Path(input_dir)
        if not directory.is_dir():
            raise ValueError('Input directory does not exist: {}'.format(directory))
        files.extend(sorted(directory.rglob('*') if recursive else directory.iterdir()))
    files = [path.resolve() for path in files if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    return list(dict.fromkeys(files))


def selected_images(csv_path, directory, recursive=False):
    """Return only the selected RAF images, preserving the first occurrence of each ID."""
    try:
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = csv.DictReader(stream)
            if 'image_id' not in (rows.fieldnames or []):
                raise ValueError('Expected an image_id column in {}'.format(csv_path))
            selected = {}
            for row in rows:
                key = image_key((row['image_id'] or '').strip())
                if not key:
                    raise ValueError('Empty image_id in {} at line {}'.format(csv_path, rows.line_num))
                selected.setdefault(key, [])
    except (OSError, csv.Error) as error:
        raise ValueError('Cannot read selected examples from {}: {}'.format(csv_path, error)) from error
    if not selected:
        raise ValueError('No selected images in {}'.format(csv_path))
    for path in collect_images(input_dir=directory, recursive=recursive):
        key = image_key(path)
        if key in selected:
            selected[key].append(path)
    missing = [key for key, files in selected.items() if not files]
    if missing:
        raise ValueError('{} selected images missing in {} ({}). Check --input-dir.'.format(
            len(missing), directory, ', '.join(missing[:8])))
    images = []
    for key, files in selected.items():
        matches = [path for path in files if path.stem.casefold() == key] or files
        if len(matches) != 1:
            raise ValueError('Multiple images match {} in {}. Narrow --input-dir.'.format(key, directory))
        images.append(matches[0])
    return images


def image_tags(images):
    """Keep ordinary stems, adding a stable suffix only when names would collide."""
    counts = {}
    for path in images:
        counts[path.stem.casefold()] = counts.get(path.stem.casefold(), 0) + 1
    return {path: path.stem if counts[path.stem.casefold()] == 1 else '{}_{}'.format(
        path.stem, hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:8]) for path in images}


def resolve_checkpoints(models, apvit_root, checkpoint_file):
    checkpoints = []
    for model in models or ():
        path = Path(model).expanduser()
        if len(path.parts) == 1 and not path.suffix:
            path = apvit_root / 'work_dirs' / path / checkpoint_file
        elif path.is_dir():
            path = path / checkpoint_file
        if not path.is_file():
            raise ValueError('Checkpoint does not exist: {}'.format(path))
        checkpoints.append(path.resolve())
    return checkpoints


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='APViT feature visualization. See feature_visualization/README.md.')
    parser.add_argument('--config', type=Path, help='JSON settings; CLI values override the file')
    parser.add_argument('--apvit-root', type=Path, default=REPO_ROOT.parent / 'APViT')
    parser.add_argument('--model-args', type=Path, help='Default: APVIT_ROOT/args_for_build_mdl.json')
    parser.add_argument('--checkpoint', '--checkpoints', '--models', dest='checkpoints', nargs='+',
                        help='Checkpoint paths or model directory names under APVIT_ROOT/work_dirs')
    parser.add_argument('--checkpoint-file', default='epoch_40.pth')
    parser.add_argument('--local-paths', type=Path, default=Path(__file__).with_name('paths.local.json'))
    parser.add_argument('--image', '--images', dest='images', nargs='+', help='Files or quoted wildcard patterns')
    parser.add_argument('--selected-examples', nargs='?', const=DEFAULT_EXAMPLES, type=Path, metavar='CSV',
                        help='Use image_id from img_id_dict.csv or another CSV. Search --input-dir or ../../Data/RAF-DB.')
    parser.add_argument('--input-dir', type=Path, help='Process all image files in a directory')
    parser.add_argument('--recursive', action=argparse.BooleanOptionalAction, default=False, help='Include subdirectories')
    parser.add_argument('--mode', choices=('filters', 'features', 'both', 'aggregate', 'gradcam', 'compare_models', 'mean_features'),
                        default='aggregate')
    parser.add_argument('--maps-dir', type=Path, default=REPO_ROOT / 'figures' / 'apvit_features',
                        help='Saved per-image NPZ/JSON directory for mean_features mode (searched recursively)')
    parser.add_argument('--mean-source', choices=('features', 'aggregate', 'gradcam'), default='features',
                        help='Type of saved maps to average in mean_features mode')
    parser.add_argument('--recompute', action='store_true',
                        help='Regenerate feature, aggregate or mean maps even when outputs exist')
    parser.add_argument('--recompute-means', action='store_true',
                        help='Ignore saved means and rebuild them from per-image maps')
    parser.add_argument('--by-emotion', action=argparse.BooleanOptionalAction, default=False,
                        help='Separate mean maps by ground-truth emotion from the RAF-DB partition file')
    parser.add_argument('--emotion-layout', choices=('separate', 'row', 'both'), default='separate',
                        help='Emotion mean figures: separate files, one row of emotions, or both')
    parser.add_argument('--labels-file', type=Path,
                        default=REPO_ROOT.parent.parent / 'Data' / 'RAF-DB' / 'list_patition_label.txt',
                        help='RAF-DB filename/label pairs; default: ../../Data/RAF-DB/list_patition_label.txt')
    parser.add_argument('--map-method', choices=('activation', 'gradcam'), default='activation',
                        help='Map method for compare_models')
    parser.add_argument('--layer', '--layers', dest='layers', nargs='+',
                        help='Default: extractor.body.2 for maps; first CNN convolution for filters/features')
    parser.add_argument('--blur', '--blurs', '--sigmas', dest='blurs', nargs='+', type=float,
                        help='Input sigmas; default 0 for inference, all saved sigmas for mean_features')
    parser.add_argument('--all-blurs', action=argparse.BooleanOptionalAction, default=False,
                        help='Every model at every sigma; otherwise pair by order')
    parser.add_argument('--class-index', type=int, help='Grad-CAM class; default: predicted class')
    parser.add_argument('--p', type=float, default=2, help='Activation aggregation exponent')
    parser.add_argument('--border', type=int, default=1, help='Outer map cells to mask per side')
    parser.add_argument('--data-only', action=argparse.BooleanOptionalAction, default=False,
                        help='Save NPZ + JSON; do not import plotting or create figures')
    parser.add_argument('--plots', nargs='+', choices=('all', 'maps', 'overlays', 'comparison', 'differences'),
                        default=['all'], help='Figure types for aggregate/Grad-CAM/comparison modes')
    parser.add_argument('--channels', nargs='+', type=int)
    parser.add_argument('--input-channels', nargs='+', type=int)
    parser.add_argument('--top-k', type=int, default=16, help='Number of feature/filter channels to display')
    parser.add_argument('--image-size', type=int, default=112)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=1, help='PyTorch CPU threads')
    parser.add_argument('--list-layers', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'figures' / 'apvit_features')
    initial, _ = parser.parse_known_args(argv)
    settings = {}
    if initial.config:
        config_path = initial.config.resolve()
        settings = json.loads(config_path.read_text(encoding='utf-8'))
        if not isinstance(settings, dict):
            parser.error('Config must be a JSON object')
        settings = dict(settings)
        for alias, key in (('models', 'checkpoints'), ('sigmas', 'blurs')):
            if alias in settings:
                if key in settings:
                    parser.error('Config contains both {} and {}'.format(alias, key))
                settings[key] = settings.pop(alias)
        allowed = {action.dest for action in parser._actions} - {'help', 'config'}
        if set(settings) - allowed:
            parser.error('Unknown config options: {}'.format(', '.join(sorted(set(settings) - allowed))))
        for key in ('apvit_root', 'model_args', 'local_paths', 'input_dir', 'output_dir', 'maps_dir', 'labels_file'):
            if settings.get(key) is not None:
                path = Path(settings[key]).expanduser()
                settings[key] = path if path.is_absolute() else config_path.parent / path
        if 'selected_examples' in settings:
            selection = settings['selected_examples']
            if isinstance(selection, bool):
                settings['selected_examples'] = DEFAULT_EXAMPLES if selection else None
            elif selection is not None:
                settings['selected_examples'] = config_path.parent / Path(selection).expanduser()
        if 'images' in settings:
            if not isinstance(settings['images'], list):
                parser.error('Config images must be a list')
            settings['images'] = [str(Path(path) if Path(path).is_absolute() else config_path.parent / path)
                                  for path in settings['images']]
        if 'checkpoints' in settings:
            if not isinstance(settings['checkpoints'], list):
                parser.error('Config models must be a list')
            settings['checkpoints'] = [str(config_path.parent / path) if
                                       not Path(path).is_absolute() and (len(Path(path).parts) > 1 or Path(path).suffix)
                                       else path for path in settings['checkpoints']]
        parser.set_defaults(**settings)
    args = parser.parse_args(argv)
    args.recompute_means |= args.recompute
    tokens = sys.argv[1:] if argv is None else argv
    args.mean_p_filter = args.p if 'p' in settings or any(token == '--p' or token.startswith('--p=') for token in tokens) else None
    if args.blurs is None and args.mode != 'mean_features':
        args.blurs = [0]
    try:
        if args.mode not in ('filters', 'features', 'both', 'aggregate', 'gradcam', 'compare_models', 'mean_features'):
            raise ValueError('Invalid visualization mode')
        if args.map_method not in ('activation', 'gradcam'):
            raise ValueError('Invalid map_method')
        if args.blurs is not None and (not isinstance(args.blurs, list) or not args.blurs or
                                      any(not math.isfinite(b) or b < 0 for b in args.blurs)):
            raise ValueError('Sigmas must be a nonempty list of finite nonnegative numbers')
        if not math.isfinite(args.p) or args.p < 1:
            raise ValueError('p must be finite and at least 1')
        if args.top_k < 1 or args.image_size < 1 or args.threads < 1 or args.border < 0:
            raise ValueError('top-k, image-size and threads must be positive; border must be nonnegative')
        if args.class_index is not None and args.class_index < 0:
            raise ValueError('class-index must be nonnegative')
        if args.mode in ('aggregate', 'gradcam', 'compare_models') and (args.channels or args.input_channels):
            raise ValueError('Map modes use all channels; omit channel selection')
        if not args.plots or set(args.plots) - {'all', 'maps', 'overlays', 'comparison', 'differences'}:
            raise ValueError('Invalid plots selection')
        if not args.data_only and args.mode in ('aggregate', 'gradcam') and not set(args.plots) & {'all', 'maps', 'overlays'}:
            raise ValueError('Choose maps or overlays for standalone map modes')
        if args.layers is not None and (not isinstance(args.layers, list) or
                                       not all(isinstance(layer, str) for layer in args.layers)):
            raise ValueError('layers must be a list of module names')
        args.layers = list(dict.fromkeys(args.layers)) if args.layers else None
        if args.selected_examples and (args.images or args.mode in ('mean_features', 'filters') or args.list_layers):
            raise ValueError('--selected-examples requires an image-based mode and cannot be combined with --images')
        if args.mode == 'mean_features':
            if args.list_layers:
                raise ValueError('--list-layers requires an inference mode')
            if args.mean_source not in ('features', 'aggregate', 'gradcam'):
                raise ValueError('Invalid mean-source')
            if args.emotion_layout not in ('separate', 'row', 'both'):
                raise ValueError('Invalid emotion-layout')
            if args.emotion_layout != 'separate' and not args.by_emotion:
                raise ValueError('--emotion-layout row/both requires --by-emotion')
            if not args.maps_dir.is_dir():
                raise ValueError('Saved maps directory does not exist: {}'.format(args.maps_dir))
            if args.by_emotion and args.recompute_means and (args.labels_file is None or not args.labels_file.is_file()):
                raise ValueError('--by-emotion requires --labels-file pointing to the RAF-DB partition file')
            args.checkpoints = args.checkpoints or []
            return args
        if args.by_emotion:
            raise ValueError('--by-emotion is available in mean_features mode')
        if args.emotion_layout != 'separate':
            raise ValueError('--emotion-layout is available in mean_features mode')
        args.apvit_root = args.apvit_root.resolve()
        args.checkpoints = resolve_checkpoints(args.checkpoints, args.apvit_root, args.checkpoint_file)
        if not args.list_layers:
            if not args.checkpoints:
                raise ValueError('Specify --models or --checkpoints')
            if not args.all_blurs and len(args.blurs) not in (1, len(args.checkpoints)):
                raise ValueError('Use one sigma, one per model, or --all-blurs')
            if args.mode == 'compare_models' and len(args.checkpoints) < 2:
                raise ValueError('compare_models requires at least two models')
        if args.selected_examples:
            args.images = selected_images(args.selected_examples, args.input_dir or DEFAULT_RAF_DIR, args.recursive)
        else:
            args.images = collect_images(args.images, args.input_dir, args.recursive)
        if not args.list_layers and args.mode != 'filters' and not args.images:
            raise ValueError('Specify --images, --input-dir or --selected-examples')
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    return args
