"""Activation capture, channel aggregation, and Grad-CAM computation."""
import math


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


def select_channels(count, requested, limit):
    channels = list(range(min(count, limit))) if requested is None else list(requested)
    if not channels or any(c < 0 or c >= count for c in channels):
        raise ValueError('Channel indices must be between 0 and {}.'.format(count - 1))
    return channels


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
