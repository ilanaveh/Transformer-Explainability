"""
Assumes Transformer-Explainability/compare_models/attention_maps/NATIVE_RESOLUTION/WITH_POOLING/
    metadata_all_models_native.csv (created by create_attn_maps.py).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from matplotlib import colormaps

POOLING = True

REQUIRED_COLUMNS = {
    "image_id",
    "model",
    "sigma",
    "true_label",
    "pred_label",
    "target_label",
    "correct",
    "map_path",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

# Compatibility with older and newer Pillow versions.
RESAMPLING = getattr(Image, "Resampling", Image)

INTERPOLATION_METHODS = {
    "nearest": RESAMPLING.NEAREST,
    "bilinear": RESAMPLING.BILINEAR,
    "bicubic": RESAMPLING.BICUBIC,
}
OVERLAY_ON_FACE = False
ATTN_WITH_TRANSPARENCY = True  # relevant only if OVERLAY_ON_FACE = False

REPO_ROOT = Path(__file__).resolve().parents[1]
# Use example defaults for older local configs and avoid requiring APViT for exports.
with (REPO_ROOT / "paths.example.json").open(encoding="utf-8-sig") as config:
    paths = json.load(config)
local_config = REPO_ROOT / "paths.local.json"
if local_config.is_file():
    with local_config.open(encoding="utf-8-sig") as config:
        paths.update(json.load(config))

NATIVE_DIR = REPO_ROOT / paths["ATTENTION_NATIVE_ROOT"]
if POOLING:
    NATIVE_DIR /= "WITH_POOLING"
OUTPUT_DIR = NATIVE_DIR / ("overlayed_figures" if OVERLAY_ON_FACE else "attention_only")
DEFAULT_OUTPUTS = "table"  # "figures", "table", or "both"


def sanitize_filename_component(value: object) -> str:
    """Convert a value into a safe filename component."""
    if pd.isna(value):
        return "NA"

    text = str(value).strip()

    # Replace characters that are invalid in Windows/Linux filenames.
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = re.sub(r"\s+", "_", text)

    return text or "NA"


def canonical_label(value: object) -> Optional[str]:
    """Return a consistent string representation for comparing labels."""
    if pd.isna(value):
        return None

    text = str(value).strip()

    # Convert strings such as "3.0" to "3".
    try:
        numeric_value = float(text)
        if numeric_value.is_integer():
            return str(int(numeric_value))
    except ValueError:
        pass

    return text


def labels_equal(label_1: object, label_2: object) -> bool:
    """Compare two labels while tolerating capitalization differences."""
    label_1 = canonical_label(label_1)
    label_2 = canonical_label(label_2)

    if label_1 is None or label_2 is None:
        return False

    return label_1.casefold() == label_2.casefold()


def determine_target_flag(
    true_label: object,
    pred_label: object,
    target_label: object,
) -> str:
    """
    Determine whether the map was generated for the predicted or true class.

    For correct trials, use 'pred', as requested.
    """
    if labels_equal(true_label, pred_label):
        return "pred"

    if labels_equal(target_label, pred_label):
        return "pred"

    if labels_equal(target_label, true_label):
        return "true"

    # Defensive fallback in case target_label is neither true nor predicted.
    target = sanitize_filename_component(target_label)
    return f"other-{target}"


class ImageResolver:
    """
    Resolve image_id values against an image directory.

    image_id may be:
      1. An absolute image path.
      2. A path relative to image_root.
      3. A filename.
      4. A unique filename stem without an extension.
    """

    def __init__(self, image_root: Path):
        self.image_root = image_root.resolve()
        self.by_relative_path: dict[str, list[Path]] = {}
        self.by_filename: dict[str, list[Path]] = {}
        self.by_stem: dict[str, list[Path]] = {}

        for path in self.image_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            relative_path = path.relative_to(self.image_root).as_posix()

            self.by_relative_path.setdefault(
                relative_path.casefold(), []
            ).append(path)

            self.by_filename.setdefault(
                path.name.casefold(), []
            ).append(path)

            self.by_stem.setdefault(
                path.stem.casefold(), []
            ).append(path)

    @staticmethod
    def _require_unique(
        candidates: list[Path],
        image_id: str,
    ) -> Path:
        if len(candidates) == 1:
            return candidates[0]

        if len(candidates) > 1:
            examples = ", ".join(str(path) for path in candidates[:4])
            raise ValueError(
                f"image_id '{image_id}' matches multiple files: {examples}"
            )

        raise FileNotFoundError(f"Could not find image_id '{image_id}'")

    def resolve(self, image_id: object) -> Path:
        image_id_string = str(image_id).strip().replace("\\", "/")
        supplied_path = Path(image_id_string)

        # Absolute path.
        if supplied_path.is_absolute() and supplied_path.is_file():
            return supplied_path

        # Path relative to image_root.
        direct_path = self.image_root / supplied_path
        if direct_path.is_file():
            return direct_path

        # Relative path stored in the index.
        relative_matches = self.by_relative_path.get(
            image_id_string.casefold(), []
        )
        if relative_matches:
            return self._require_unique(relative_matches, image_id_string)

        # Filename, including extension.
        filename_matches = self.by_filename.get(
            supplied_path.name.casefold(), []
        )
        if filename_matches:
            return self._require_unique(filename_matches, image_id_string)

        # Filename stem, with or without extension.
        stem_matches = self.by_stem.get(
            supplied_path.stem.casefold(), []
        )
        return self._require_unique(stem_matches, image_id_string)


def resolve_map_path(map_path: object, map_root: Path) -> Path:
    """Resolve an absolute or relative map path."""
    path = Path(str(map_path).strip()).expanduser()

    if not path.is_absolute():
        path = map_root / path

    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Attention map not found: {path}")

    return path


def load_attention_map(path: Path) -> np.ndarray:
    """Load an attention map from a NumPy or image file."""
    suffix = path.suffix.lower()

    if suffix == ".npy":
        attention = np.load(path)

    elif suffix == ".npz":
        archive = np.load(path)

        if "arr_0" in archive:
            attention = archive["arr_0"]
        elif len(archive.files) == 1:
            attention = archive[archive.files[0]]
        else:
            raise ValueError(
                f"{path} contains multiple arrays. "
                "The attention-map array cannot be identified automatically."
            )

    elif suffix in IMAGE_EXTENSIONS:
        with Image.open(path) as image:
            attention = np.asarray(image.convert("F"), dtype=np.float32)

    else:
        raise ValueError(f"Unsupported attention-map format: {path}")

    attention = np.asarray(attention, dtype=np.float32)
    attention = np.squeeze(attention)

    # Accommodate a flattened 14 ײ³ג€” 14 map.
    if attention.ndim == 1 and attention.size == 14 * 14:
        attention = attention.reshape(14, 14)

    if attention.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional attention map, but {path} has "
            f"shape {attention.shape}"
        )

    attention = np.nan_to_num(
        attention,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return attention


def normalize_attention(
    attention: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Normalize the attention map for visualization."""
    attention = attention.astype(np.float32, copy=True)

    if mode == "none":
        return np.clip(attention, 0.0, 1.0)

    if mode == "positive":
        attention = np.maximum(attention, 0.0)

    minimum = float(attention.min())
    maximum = float(attention.max())

    if maximum <= minimum:
        return np.zeros_like(attention)

    return (attention - minimum) / (maximum - minimum)


def resize_attention(
    attention: np.ndarray,
    output_size: tuple[int, int],
    interpolation: str,
) -> np.ndarray:
    """
    Resize an attention map to the image dimensions.

    output_size is given as (width, height), following Pillow conventions.
    """
    attention_image = Image.fromarray(
        attention.astype(np.float32),
        mode="F",
    )

    resized = attention_image.resize(
        output_size,
        resample=INTERPOLATION_METHODS[interpolation],
    )

    return np.asarray(resized, dtype=np.float32)


def create_overlay(
    image: Image.Image,
    attention: np.ndarray,
    attn_cmap: str,
    alpha: float,
    gamma: float,
    weighted_alpha: bool,
    face_cmap: str = '',
    threshold: float | None = None,
    image_strength: float | None = .5,  # < 1 makes the original image less dominant
    blur_face_sigma: int = 0,
    overlay_on_face: bool = True,
    opacity_values: np.ndarray | None = None,
) -> Image.Image:
    """Overlay a heatmap on an RGB image."""
    if blur_face_sigma > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_face_sigma))
    if face_cmap == 'gray':
        image = image.convert("L")
    image_array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    attention = np.clip(attention, 0.0, 1.0)
    heatmap = colormaps.get_cmap(attn_cmap)(attention)[..., :3]

    if weighted_alpha:
        attention_vis = attention if opacity_values is None else np.clip(opacity_values, 0, 1)
        if threshold is not None:
            peak = float(attention_vis.max())
            if peak <= threshold:
                attention_vis = np.zeros_like(attention_vis)
            else:
                attention_vis = np.maximum(attention_vis - threshold, 0) / (peak - threshold)
        attention_vis = attention_vis ** gamma
        # Areas with no attention remain unchanged.
        alpha_map = alpha * attention_vis[..., np.newaxis]
    else:
        alpha_map = np.full(
            (*attention.shape, 1),
            alpha,
            dtype=np.float32,
        )

    if (image_strength is not None) and (image_strength < 1):
        base_image = 0.5 + image_strength * (image_array - 0.5)
    else:
        base_image = image_array

    if not overlay_on_face and ATTN_WITH_TRANSPARENCY:
        # Save the attention map with transparency (RGBA)
        rgb = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        alpha_channel = np.clip(alpha_map[..., 0] * 255.0, 0, 255).astype(np.uint8)

        rgba = np.dstack((rgb, alpha_channel))
        return Image.fromarray(rgba, mode="RGBA")
    elif overlay_on_face:
        overlay = (
                (1.0 - alpha_map) * base_image
                + alpha_map * heatmap
        )
    else:
        overlay = heatmap

    overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay, mode="RGB")


def format_sigma(value: object) -> str:
    """Create a clean string representation of sigma."""
    if pd.isna(value):
        return "NA"

    try:
        numeric_value = float(value)
        if numeric_value.is_integer():
            return str(int(numeric_value))
    except (TypeError, ValueError):
        pass

    return sanitize_filename_component(value)


def create_output_filename(row: pd.Series, face_cmap: str = '', threshold: float = None, face_blur: int = None) -> str:
    """Construct the requested informative output filename."""
    image_id = sanitize_filename_component(
        Path(str(row["image_id"])).stem
    )
    true_label = sanitize_filename_component(
        canonical_label(row["true_label"])
    )
    pred_label = sanitize_filename_component(
        canonical_label(row["pred_label"])
    )
    sigma = format_sigma(row["sigma"])

    target_flag = determine_target_flag(
        true_label=row["true_label"],
        pred_label=row["pred_label"],
        target_label=row["target_label"],
    )

    cmap_suf = f'__{face_cmap}' if (face_cmap and OVERLAY_ON_FACE) else ''
    thresh_suf = f'__thresh{threshold}' if (threshold and OVERLAY_ON_FACE) else ''
    face_blur_suf = f'__faceBlurred{face_blur}' if (face_blur and OVERLAY_ON_FACE) else ''
    trans_suf = f'__transparent' if (not OVERLAY_ON_FACE and ATTN_WITH_TRANSPARENCY) else ''

    return (
        f"{image_id}"
        f"__true-{true_label}"
        f"__pred-{pred_label}"
        f"__target-{target_flag}"
        f"__sigma-{sigma}"
        f"{cmap_suf}"
        f"{thresh_suf}"
        f"{face_blur_suf}"
        f"{trans_suf}.png"
    )


def process_metadata(
    metadata_path: Path,
    image_root: Path,
    output_root: Path,
    map_root: Optional[Path],
    interpolation: str,
    normalization: str,
    attn_cmap: str,
    alpha: float,
    gamma: float,
    weighted_alpha: bool,
    overwrite: bool,
    fail_fast: bool,
    face_cmap: str = '',
    threshold: float = None,
    blur_face_sigma: int = None,
    overlay_on_face: bool = True,
) -> None:
    """Create and save an overlay for every metadata row."""
    metadata_path = metadata_path.resolve()
    image_root = image_root.resolve()
    output_root = output_root.resolve()

    if map_root is None:
        map_root = metadata_path.parent
    else:
        map_root = map_root.resolve()

    metadata = pd.read_csv(
        metadata_path,
        dtype={
            "image_id": "string",
            "model": "string",
            "true_label": "string",
            "pred_label": "string",
            "target_label": "string",
            "map_path": "string",
        },
    )

    missing_columns = REQUIRED_COLUMNS.difference(metadata.columns)
    if missing_columns:
        raise ValueError(
            "Metadata file is missing these required columns: "
            + ", ".join(sorted(missing_columns))
        )

    print(f"Indexing images under: {image_root}")
    image_resolver = ImageResolver(image_root)

    output_root.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    skipped_count = 0
    failed_rows: list[tuple[int, str]] = []

    for row_number, row in metadata.iterrows():
        try:
            image_path = image_resolver.resolve(row["image_id"])
            attention_path = resolve_map_path(
                row["map_path"],
                map_root=map_root,
            )

            with Image.open(image_path) as loaded_image:
                image = loaded_image.convert("RGB")

            attention = load_attention_map(attention_path)
            attention = normalize_attention(
                attention,
                mode=normalization,
            )
            attention = resize_attention(
                attention,
                output_size=image.size,
                interpolation=interpolation,
            )

            overlay = create_overlay(
                image=image,
                attention=attention,
                attn_cmap=attn_cmap,
                alpha=alpha,
                gamma=gamma,
                weighted_alpha=weighted_alpha,
                face_cmap=face_cmap,
                threshold=threshold,
                image_strength=1,
                blur_face_sigma=8,
                overlay_on_face=overlay_on_face,
            )

            model_directory = output_root / sanitize_filename_component(
                row["model"]
            )
            model_directory.mkdir(parents=True, exist_ok=True)

            output_path = model_directory / create_output_filename(row, face_cmap=face_cmap, threshold=threshold, face_blur=blur_face_sigma)

            if output_path.exists() and not overwrite:
                skipped_count += 1
                continue

            overlay.save(output_path)
            saved_count += 1

        except Exception as error:
            message = f"Row {row_number}: {error}"
            failed_rows.append((row_number, str(error)))

            if fail_fast:
                raise RuntimeError(message) from error

            print(f"WARNING: {message}")

    print("\nFinished")
    print(f"Saved:   {saved_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Failed:  {len(failed_rows)}")

    if failed_rows:
        error_log = output_root / "overlay_errors.csv"
        pd.DataFrame(
            failed_rows,
            columns=["metadata_row", "error"],
        ).to_csv(error_log, index=False)

        print(f"Error details saved to: {error_log}")


def add_attention_options(parser):
    parser.add_argument(
        "--interpolation",
        choices=INTERPOLATION_METHODS,
        default="bilinear",
    )
    parser.add_argument(
        "--normalization",
        choices=("minmax", "positive", "none"),
        default="minmax",
        help=(
            "'minmax': normalize the full map; "
            "'positive': remove negative values and normalize; "
            "'none': assume maps are already in [0, 1]."
        ),
    )
    parser.add_argument(
        "--attn_cmap", "--attn-cmap",
        default="jet",
        help="Matplotlib colormap used for the attention map.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.65,
        help="Maximum heatmap opacity, between 0 and 1.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.5,
        help="for scaling alpha, between 0 and 1 for boosting attention values.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=.2,
        help="for thresholding alpha, between 0 and 1 (higher > smaller colored region).",
    )
    parser.add_argument(
        "--constant-alpha",
        action="store_true",
        help=(
            "Use the same opacity across the map. By default, opacity is "
            "weighted by the attention value."
        ),
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export attention figures, a predictions table, or both."
    )
    parser.add_argument(
        "--outputs",
        choices=("figures", "table", "both"),
        default=DEFAULT_OUTPUTS,
        help="Choose what to save (default: %(default)s). Table mode only reads the CSV.",
    )

    parser.add_argument(
        "--metadata_csv",
        type=Path,
        default=NATIVE_DIR/'metadata_all_models_native.csv',
        help="CSV containing image and attention-map metadata.",
    )
    parser.add_argument(
        "--image_root",
        type=Path,
        default=REPO_ROOT / paths["RAF_ALIGNED_ROOT"],
        help="Directory containing the original images.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for model-specific figures and/or wide_pred_table.csv.",
    )
    parser.add_argument(
        "--map-root",
        type=Path,
        default=REPO_ROOT / paths["ATTENTION_MAP_ROOT"],
        help=(
            "Root directory for relative map_path values. "
            "Defaults to ATTENTION_MAP_ROOT in paths.local.json."
        ),
    )
    add_attention_options(parser)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite overlays that already exist.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when any row cannot be processed.",
    )
    parser.add_argument(
        "--face_cmap",
        default="gray",
        help="Leave empty for original colors; 'gray' for grayscale.",
    )
    parser.add_argument(
        "--blur_face_sigma",
        default=8,
        help="For blurring underlayed face image in output figure.",
    )

    parser.add_argument(
        "--overlay_on_face",
        default=OVERLAY_ON_FACE,
        help="Whether to overlay attention map on face image."
    )

    arguments = parser.parse_args()

    if not 0.0 <= arguments.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")

    return arguments


def save_predictions_table(
    metadata_path,
    output_csv,
    pred_conf_col="pred_confidence",
    true_conf_col="true_confidence",
):
    """
    Save one row per image with:
        image_id
        true_label
        <model>_pred_label
        <model>_pred_confidence
        <model>_true_confidence

    Multiple rows per image/model are allowed, e.g. because separate
    attention maps were generated for different target labels, provided
    that the prediction/confidence information is identical.
    """

    metadata = pd.read_csv(
        metadata_path,
        dtype={
            "image_id": "string",
            "model": "string",
            "true_label": "string",
            "pred_label": "string",
            pred_conf_col: "float",
            true_conf_col: "float",
        },
    )
    required_cols = {
        "image_id",
        "model",
        "true_label",
        "pred_label",
        pred_conf_col,
        true_conf_col,
    }

    missing = required_cols - set(metadata.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Check that each image has only one true label
    n_true = metadata.groupby("image_id")["true_label"].nunique()
    bad = n_true[n_true > 1]

    if not bad.empty:
        raise ValueError(
            "Some images have more than one true label:\n"
            + "\n".join(map(str, bad.index))
        )

    # Keep only prediction-level information
    predictions = metadata[
        [
            "image_id",
            "model",
            "true_label",
            "pred_label",
            pred_conf_col,
            true_conf_col,
        ]
    ].drop_duplicates()

    # Check that each image/model has only one set of prediction values
    counts = predictions.groupby(
        ["image_id", "model"]
    ).size()

    inconsistent = counts[counts > 1]

    if not inconsistent.empty:
        raise ValueError(
            "Some image/model combinations have inconsistent "
            "prediction information:\n"
            + inconsistent.to_string()
        )

    # Convert to wide format
    wide = predictions.pivot(
        index=["image_id", "true_label"],
        columns="model",
        values=[
            "pred_label",
            pred_conf_col,
            true_conf_col,
        ],
    )

    # Flatten the MultiIndex columns
    wide.columns = [
        f"{model}_{value_type}"
        for value_type, model in wide.columns
    ]

    wide = wide.reset_index()

    # Reorder columns model-by-model
    models = metadata["model"].dropna().unique()

    ordered_cols = [
        "image_id",
        "true_label",
    ]

    for model in models:
        ordered_cols.extend([
            f"{model}_pred_label",
            f"{model}_{pred_conf_col}",
            f"{model}_{true_conf_col}",
        ])

    wide = wide[ordered_cols]

    wide.to_csv(output_csv, index=False)

    print(f"Saved predictions table to: {output_csv}")

    return wide


def main() -> None:
    args = parse_arguments()

    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.outputs in ("figures", "both"):
        process_metadata(
            metadata_path=args.metadata_csv,
            image_root=args.image_root,
            output_root=args.output_root,
            map_root=args.map_root,
            interpolation=args.interpolation,
            normalization=args.normalization,
            attn_cmap=args.attn_cmap,
            alpha=args.alpha,
            gamma=args.gamma,
            weighted_alpha=not args.constant_alpha,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
            face_cmap=args.face_cmap,
            threshold=args.threshold,
            blur_face_sigma=args.blur_face_sigma,
            overlay_on_face=args.overlay_on_face,
        )

    if args.outputs in ("table", "both"):
        save_predictions_table(
            metadata_path=args.metadata_csv,
            output_csv=args.output_root / 'wide_pred_table.csv',
        )


if __name__ == "__main__":
    main()
