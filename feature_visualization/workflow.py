"""Batch orchestration: load each checkpoint once and reuse it for inputs/sigmas."""
import argparse
import json
import os
from itertools import groupby
from zipfile import BadZipFile

from ._runs import model_runs
from .cli import image_tags
from .maps import select_channels, aggregate_spatial, capture_feature_maps, compute_gradcam
from .models import checkpoint_model_name, load_model, model_display_name, prepare_image, select_layers
from .outputs import restore_plot, save_aggregation, save_filters, save_model_comparison, save_visualization


def missing_maps(settings, tags, layers):
    """Index the folder once, then check small sidecars before inference."""
    folder = settings.output_dir / '{}_test{:g}'.format(checkpoint_model_name(settings.checkpoint), settings.blur)
    if settings.recompute or not folder.is_dir():
        return dict.fromkeys(tags, layers)
    with os.scandir(folder) as entries:
        files = {entry.name: entry.stat() for entry in entries if entry.is_file()}
    aggregate = settings.mode == 'aggregate'
    suffix = 'aggregate_p{:g}'.format(settings.p) if aggregate else 'features'
    checkpoint_time = settings.checkpoint.stat().st_mtime_ns

    def complete(path, layer, prefix, modified):
        for extension in ('.json', '.npz'):
            stat = files.get(prefix + extension)
            if not stat or not stat.st_size or stat.st_mtime_ns < modified:
                return False
        try:
            info = json.loads((folder / (prefix + '.json')).read_text(encoding='utf-8'))
            if (info['image'] != str(path) or info['checkpoint'] != str(settings.checkpoint)
                    or info['layer'] != layer or info['image_size'] != settings.image_size
                    or info['blur'] != settings.blur):
                return False
            if aggregate:
                if info['p'] != settings.p or info['border'] != settings.border:
                    return False
            elif info['channels'] != select_channels(info['shape'][0], settings.channels, settings.top_k):
                return False
            png = files.get(prefix + '.png')
            if not settings.data_only and (not png or not png.st_size or png.st_mtime_ns < modified
                                           or info.get('data_only')
                                           or (aggregate and info.get('plots', ['all']) != settings.plots)):
                current = argparse.Namespace(**vars(settings))
                current.image = path
                restore_plot(folder / prefix, info, current)
            return True
        except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError):
            return False

    pending = {}
    for path, tag in tags.items():
        modified = max(checkpoint_time, path.stat().st_mtime_ns)
        missing = []
        for layer in layers:
            prefix = '{}_{}_{}'.format(tag, layer.replace('.', '_'), suffix)
            if not complete(path, layer, prefix, modified):
                missing.append(layer)
        if missing:
            pending[path] = missing
    print('{} | sigma={:g} | {} of {} images need maps'.format(
        folder.name, settings.blur, len(pending), len(tags)), flush=True)
    return pending


def run(args):
    comparisons = {path: [] for path in args.images}
    tags = image_tags(args.images)
    for _, grouped_runs in groupby(model_runs(args), key=lambda run: run.model_index):
        runs = list(grouped_runs)
        first = runs[0]
        resume = args.mode in ('features', 'both', 'aggregate') and not args.list_layers
        known_layers = args.layers or (['extractor.body.2'] if args.mode == 'aggregate' else None)
        if resume and known_layers:
            for settings in runs:
                settings.pending = missing_maps(settings, tags, known_layers)
            if args.mode != 'both' and not any(settings.pending for settings in runs):
                continue
        print('Loading {}'.format(first.checkpoint or 'model architecture'), flush=True)
        model = load_model(first)
        if args.list_layers:
            import torch
            for name, module in model.named_modules():
                details = ' weights={}'.format(tuple(module.weight.shape)) if isinstance(module, torch.nn.Conv2d) else ''
                print('{}: {}{}'.format(name or '<model>', type(module).__name__, details))
            return
        layers = select_layers(model, first)
        device = next(model.parameters()).device
        if args.mode in ('filters', 'both'):
            filter_args = argparse.Namespace(**vars(first))
            filter_args.output_dir = args.output_dir / checkpoint_model_name(first.checkpoint) / 'filters'
            for layer in layers:
                save_filters(dict(model.named_modules())[layer], layer, filter_args)
        if args.mode != 'filters':
            for settings in runs:
                if resume and not known_layers:
                    settings.pending = missing_maps(settings, tags, layers)
                jobs = settings.pending if resume else dict.fromkeys(args.images, layers)
                for path, needed in jobs.items():
                    current = argparse.Namespace(**vars(settings))
                    current.image = path
                    current.image_tag = tags[path]
                    current.output_dir = args.output_dir / '{}_test{:g}'.format(
                        checkpoint_model_name(current.checkpoint), current.blur)
                    print('{} | {} | sigma={:g}'.format(path.name, model_display_name(current.checkpoint), current.blur), flush=True)
                    image, tensor = prepare_image(path, current.blur, args.image_size, device)
                    use_cam = args.mode == 'gradcam' or (args.mode == 'compare_models' and args.map_method == 'gradcam')
                    cams = compute_gradcam(model, tensor, layers, args.class_index) if use_cam else None
                    captured = None if use_cam else capture_feature_maps(model, tensor, needed)
                    if args.mode == 'compare_models':
                        target = cams[layers[0]]['target_class'] if use_cam else None
                        label = '{} (sigma={:g}{})'.format(model_display_name(current.checkpoint), current.blur,
                                                          ', class={}'.format(target) if use_cam else '')
                        result = dict(checkpoint=str(current.checkpoint), label=label, model_index=current.model_index,
                                      blur=current.blur, image=image, maps={layer: cams[layer]['raw_map'] if use_cam
                                      else aggregate_spatial(captured[layer], args.p)[0] for layer in layers})
                        if use_cam:
                            result.update(target_class=target, predicted_class=cams[layers[0]]['predicted_class'])
                        comparisons[path].append(result)
                    else:
                        for layer in needed:
                            if use_cam:
                                save_aggregation(None, image, current, layer, cams[layer])
                            elif args.mode == 'aggregate':
                                save_aggregation(captured[layer], image, current, layer)
                            else:
                                save_visualization(captured[layer], image, current, layer)
        del model
    if args.mode == 'compare_models':
        for path, results in comparisons.items():
            current = argparse.Namespace(**vars(args))
            current.image, current.image_tag = path, tags[path]
            for layer in results[0]['maps']:
                save_model_comparison(results, current, layer)
