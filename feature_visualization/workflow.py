"""Batch orchestration: load each checkpoint once and reuse it for inputs/sigmas."""
import argparse
from itertools import groupby

from ._runs import model_runs
from .cli import image_tags
from .maps import aggregate_spatial, capture_feature_maps, compute_gradcam
from .models import checkpoint_model_name, load_model, model_display_name, prepare_image, select_layers
from .outputs import save_aggregation, save_filters, save_model_comparison, save_visualization


def run(args):
    comparisons = {path: [] for path in args.images}
    tags = image_tags(args.images)
    for _, grouped_runs in groupby(model_runs(args), key=lambda run: run.model_index):
        runs = list(grouped_runs)
        first = runs[0]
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
                for path in args.images:
                    current = argparse.Namespace(**vars(settings))
                    current.image = path
                    current.image_tag = tags[path]
                    current.output_dir = args.output_dir / '{}_test{:g}'.format(
                        checkpoint_model_name(current.checkpoint), current.blur)
                    print('{} | {} | sigma={:g}'.format(path.name, model_display_name(current.checkpoint), current.blur), flush=True)
                    image, tensor = prepare_image(path, current.blur, args.image_size, device)
                    use_cam = args.mode == 'gradcam' or (args.mode == 'compare_models' and args.map_method == 'gradcam')
                    cams = compute_gradcam(model, tensor, layers, args.class_index) if use_cam else None
                    captured = None if use_cam else capture_feature_maps(model, tensor, layers)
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
                        for layer in layers:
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
