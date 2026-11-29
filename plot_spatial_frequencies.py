"""Overlay radial Fourier power distributions and means for image directories."""

import argparse
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import cm
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageOps


def read_luminance(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in {"1", "L", "I", "F"} or image.mode.startswith("I;16"):
            return np.asarray(image, dtype=np.float64)
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return np.asarray(Image.alpha_composite(white, rgba).convert("L"), dtype=np.float64)


def radial_power(image, bin_edges):
    height, width = image.shape
    # A symmetric Hann window retains at most one sample on these short axes.
    wy = np.hanning(height) if height > 3 else np.ones(height)
    wx = np.hanning(width) if width > 3 else np.ones(width)
    window = wy[:, None] * wx[None, :]
    mean = np.sum(image * window) / window.sum()
    power = np.abs(np.fft.fft2((image - mean) * window)) ** 2
    power[0, 0] = 0

    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radii = np.hypot(fy, fx)
    # Restrict the comparison to the radius sampled up to the axis Nyquist limit.
    in_range = radii <= bin_edges[-1]
    bins = len(bin_edges) - 1
    indices = np.searchsorted(bin_edges[1:-1], radii[in_range], side="right")
    band_power = np.bincount(indices, weights=power[in_range], minlength=bins)
    total = band_power.sum()
    if total <= 0:
        return None
    return 100 * band_power / total


def read_images(directory, output_path, prefix, max_images):
    supported = Image.registered_extensions()
    images = []
    for path in sorted(directory.iterdir()):
        if not path.name.startswith(prefix):
            continue
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        if path.resolve() == output_path:
            continue
        try:
            image = read_luminance(path)
        except (OSError, ValueError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            continue
        if min(image.shape) < 2 or not np.isfinite(image).all() or np.ptp(image) == 0:
            print(f"Skipping {path}: need a finite, nonconstant 2D image", file=sys.stderr)
            continue
        images.append((path, image))
        if len(images) == max_images:
            break
    return images


def visible_bins(groups, threshold):
    bins = groups[0][1].shape[1]
    if threshold == 0:
        return bins
    significant = np.zeros(bins, dtype=bool)
    for _, spectra in groups:
        fraction_above = (spectra > threshold).mean(axis=0)
        significant |= (fraction_above > 0.05) | (spectra.mean(axis=0) > threshold)
    above_threshold = np.flatnonzero(significant)
    return max(2, above_threshold[-1] + 1) if above_threshold.size else bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Directories containing images")
    parser.add_argument("-o", "--output", type=Path, default=Path("spatial_frequencies.png"))
    parser.add_argument("--log-y", action="store_true", help="Use a logarithmic power axis")
    parser.add_argument(
        "--prefix", action="append",
        help="Use one prefix for all directories, or repeat in directory order. "
             "Use --prefix= for a directory with no filter.",
    )
    parser.add_argument(
        "--max-images", type=int,
        help="Use at most this many usable matching images per directory, sorted by filename.",
    )
    parser.add_argument(
        "--tail-threshold", type=float, default=0.1,
        help="Power per bin in percent below which to trim the tail (default: 0.1; 0 keeps all bins)",
    )
    args = parser.parse_args()
    if not 0 <= args.tail_threshold < 100:
        parser.error("--tail-threshold must be at least 0 and below 100")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be a positive integer")
    prefixes = args.prefix or [""]
    if len(prefixes) == 1:
        prefixes *= len(args.directories)
    elif len(prefixes) != len(args.directories):
        parser.error("provide one --prefix for all directories or one per directory")

    output_path = args.output.resolve()
    image_groups = []
    for directory, prefix in zip(args.directories, prefixes):
        if not directory.is_dir():
            parser.error(f"directory does not exist: {directory}")
        images = read_images(directory, output_path, prefix, args.max_images)
        if not images:
            print(f"Skipping {directory}: no usable images", file=sys.stderr)
            continue
        image_groups.append((directory, images))

    if not image_groups:
        parser.error("no usable images found")

    shortest_axis = min(min(image.shape) for _, images in image_groups for _, image in images)
    bins = min(50, max(2, shortest_axis // 2))
    bin_edges = np.linspace(0, 0.5, bins + 1)
    groups = []
    for directory, images in image_groups:
        spectra = []
        for path, image in images:
            power = radial_power(image, bin_edges)
            if power is None:
                print(f"Skipping {path}: no power in the plotted frequency range", file=sys.stderr)
                continue
            spectra.append(power)
        if spectra:
            groups.append((directory, np.stack(spectra)))
    if not groups:
        parser.error("no images have power in the plotted frequency range")

    bins_to_show = visible_bins(groups, args.tail_threshold)
    frequencies = ((bin_edges[:-1] + bin_edges[1:]) / 2)[:bins_to_show]
    figure = Figure(figsize=(9, 5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    names = [directory.resolve().name for directory, _ in groups]
    if len(groups) <= 10:
        colors = cm.get_cmap("tab10").colors
    elif len(groups) <= 20:
        colors = cm.get_cmap("tab20").colors
    else:
        colors = cm.get_cmap("hsv")(np.linspace(0, 1, len(groups), endpoint=False))
    for index, (directory, spectra) in enumerate(groups):
        if len(groups) == 1:
            color, mean_color = "0.78", "0.25"
        else:
            rgb = np.asarray(colors[index][:3])
            color = 0.60 + 0.40 * rgb
            mean_color = 0.75 * rgb
        shown = spectra[:, :bins_to_show]
        axis.plot(frequencies, shown.T, color=color, alpha=0.35, linewidth=0.7, zorder=2)
        name = names[index]
        if not name or names.count(name) > 1:
            name = str(directory)
        axis.plot(frequencies, shown.mean(axis=0), color=mean_color, linewidth=2.4,
                  zorder=3, label=f"{name} (mean, n={len(spectra)})")

    if args.log_y:
        axis.set_yscale("log", nonpositive="mask")
    axis.set(xlim=(0, bin_edges[bins_to_show]), xlabel="Spatial frequency (cycles/pixel)",
             ylabel="Power per frequency bin (%)")
    if len(groups) <= 16:
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")
    else:
        axis.set_title(f"{len(groups)} directories")
        print(f"Omitting the legend for {len(groups)} directories.", file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    image_count = sum(len(spectra) for _, spectra in groups)
    print(f"Saved {args.output} with {image_count} image spectra from {len(groups)} directories.")


if __name__ == "__main__":
    main()
