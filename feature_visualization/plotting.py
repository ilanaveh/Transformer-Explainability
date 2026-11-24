"""Optional figure rendering. Numeric exports live in outputs.py."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .maps import normalize
from .models import model_display_name


def choices(args):
    return set(getattr(args, 'plots', ['all']))


def overlay(axis, image, values, alpha, limit):
    axis.imshow(image)
    rgba = plt.get_cmap('inferno')(values / limit)
    rgba[..., 3] = alpha
    axis.imshow(rgba, extent=(-0.5, image.width - 0.5, image.height - 0.5, -0.5), interpolation='bilinear')


def scale_bar(fig, axes, limit, cmap):
    scale = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, limit), cmap=cmap)
    fig.colorbar(scale, ax=axes, label='Fraction of interior spatial sum', shrink=0.8)


def plot_spatial(image, args, layer, prefix, display, alpha, mask, limit, method_label, suffix):
    selected = choices(args)
    panels = (['input'] if 'all' in selected else [])
    panels += ['maps'] if selected & {'all', 'maps'} else []
    panels += ['overlays'] if selected & {'all', 'overlays'} else []
    fig, axes = plt.subplots(1, len(panels), squeeze=False,
                             figsize=(3.7 * len(panels), 3.7), constrained_layout=True)
    for axis, panel in zip(axes.ravel(), panels):
        if panel == 'input':
            axis.imshow(image)
            axis.set_title('Model input')
        elif panel == 'maps':
            axis.imshow(np.ma.array(display, mask=~mask), cmap='gray_r', vmin=0, vmax=limit, interpolation='nearest')
            axis.set_title(method_label)
            scale_bar(fig, axis, limit, 'gray_r')
        else:
            overlay(axis, image, display, alpha, limit)
            axis.set_title('Overlay')
            scale_bar(fig, axis, limit, 'inferno')
        axis.axis('off')
    fig.suptitle('{} | sigma={:g} | {} | {}'.format(model_display_name(args.checkpoint), args.blur, layer, suffix))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)


def plot_filters(weights, outputs, inputs, args, layer, prefix):
    display = normalize(weights)
    fig, axes = plt.subplots(len(outputs), len(inputs), squeeze=False,
                             figsize=(len(inputs) * 2.5, len(outputs) * 2))
    for row, out_channel in enumerate(outputs):
        for column, in_channel in enumerate(inputs):
            axis = axes[row, column]
            axis.imshow(display[out_channel, in_channel], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            axis.set_title('out {} / in slice {}'.format(out_channel, in_channel), fontsize=9)
            axis.axis('off')
    fig.suptitle('{} | {} | kernels {} | shared min/max scale'.format(model_display_name(args.checkpoint), layer, weights.shape))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)


def plot_channels(features, channels, image, args, layer, prefix):
    columns = min(6, len(channels) + 1)
    rows = (len(channels) + columns) // columns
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
    fig.suptitle('{} | {} | {} | C,H,W={}\nIndependent symmetric scales; red positive, blue negative'.format(
        model_display_name(args.checkpoint), args.image.name, layer, features.shape))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(str(prefix) + '.png', dpi=180)
    plt.close(fig)


def plot_comparison(results, args, layer, prefix, maps, mask, limit,
                    pairs, differences, difference_limit, labels, all_blurs, sigmas, is_gradcam):
    selected = choices(args)
    panels = []
    if not all_blurs and selected & {'all', 'comparison'}:
        panels.append('input')
    if selected & {'all', 'comparison', 'maps'}:
        panels.append('maps')
    if selected & {'all', 'comparison', 'overlays'}:
        panels.append('overlays')
    method = 'Grad-CAM' if is_gradcam else 'activation p={:g}'.format(args.p)
    if panels:
        count = len({r['model_index'] for r in results}) if all_blurs else len(results)
        groups = sigmas if all_blurs else [None]
        fig, axes = plt.subplots(len(panels) * len(groups), count, squeeze=False,
                                 figsize=(3.5 * count, 3 * len(panels) * len(groups)), constrained_layout=True)
        for index, result in enumerate(results):
            column = result['model_index'] if all_blurs else index
            group = sigmas.index(result['blur']) if all_blurs else 0
            offset = group * len(panels)
            if offset == 0:
                title = model_display_name(result['checkpoint']) if all_blurs else result['label']
                axes[offset, column].set_title(title, fontsize=10, wrap=True)
            for position, panel in enumerate(panels):
                axis = axes[offset + position, column]
                if panel == 'input':
                    axis.imshow(result['image'])
                elif panel == 'maps':
                    axis.imshow(np.ma.array(maps[index], mask=~mask), cmap='gray_r', vmin=0, vmax=limit, interpolation='nearest')
                else:
                    overlay(axis, result['image'], maps[index], 0.5 * mask.astype(float), limit)
                if all_blurs and column == 0:
                    axis.text(-0.05, 0.5, 'sigma={:g}\n{}'.format(result['blur'], panel.capitalize()),
                              transform=axis.transAxes, va='center', ha='right')
        for axis in axes.ravel():
            axis.axis('off')
        for panel, cmap in (('maps', 'gray_r'), ('overlays', 'inferno')):
            if panel in panels:
                scale_bar(fig, axes[panels.index(panel)::len(panels), :].ravel().tolist(), limit, cmap)
        fig.suptitle('{} | {} | {}'.format(args.image.name, layer, method))
        fig.savefig(str(prefix) + '_models.png', dpi=180)
        plt.close(fig)
    if selected & {'all', 'differences'}:
        columns = len(pairs) // len(sigmas) if all_blurs else min(3, len(pairs))
        rows = (len(pairs) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, squeeze=False,
                                 figsize=(4 * columns, 4 * rows), constrained_layout=True)
        for axis, difference, (i, j) in zip(axes.ravel(), differences, pairs):
            axis.imshow(np.ma.array(difference, mask=~mask), cmap='RdBu_r',
                        vmin=-difference_limit, vmax=difference_limit, interpolation='nearest')
            axis.set_title('{} minus {}'.format(labels[i], labels[j]), fontsize=9, wrap=True)
        for axis in axes.ravel():
            axis.axis('off')
        scale = matplotlib.cm.ScalarMappable(
            norm=matplotlib.colors.Normalize(-difference_limit, difference_limit), cmap='RdBu_r')
        fig.colorbar(scale, ax=axes.ravel().tolist(), label='Difference (red: first > second)', shrink=0.8)
        fig.suptitle('{} | {} | {} differences'.format(args.image.name, layer, method))
        fig.savefig(str(prefix) + '_differences.png', dpi=180)
        plt.close(fig)
