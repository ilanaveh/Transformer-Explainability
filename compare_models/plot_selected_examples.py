"""Render selected examples from img_id_dict.csv or a trusted img_id_dict.pkl.

Run python compare_models/plot_selected_examples.py --help for path overrides.
Keep selection.md next to the selection file to identify the exact model pair.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image, ImageFilter

if __package__:
    from . import create_overlayed_figures as overlays
else:
    import create_overlayed_figures as overlays


def load_selection(path):
    notes = path.with_name("selection.md").read_text(encoding="utf-8")
    config = json.loads(notes.split("```json", 1)[1].split("```", 1)[0])
    models = {role: config[role] for role in ("MIXED", "LOW")}
    if path.suffix == ".pkl":
        groups = pd.read_pickle(path)
        rows = pd.concat(groups, names=["selection_group", "source_index"]).reset_index()
    else:
        rows = pd.read_csv(path, dtype={"image_id": str})
    for model in models.values():
        if f"{model}_pred_label" not in rows:
            raise ValueError(f"{path} does not contain predictions for {model} from selection.md")
    return rows, models


def match_maps(rows, models, metadata, sigma, target, *, single=False):
    data = pd.read_csv(metadata, dtype={"image_id": str})
    data = data.loc[
        data["image_id"].isin(rows["image_id"])
        & data["model"].isin(models.values())
        & data["sigma"].eq(sigma)
        & data["target_label"].eq(data[f"{target}_label"])
    ]
    if single:
        # Predictions in the selection file may come from a different sigma.
        keys = ["image_id", "true_label"]
        lookup = data[keys + ["map_path"]].drop_duplicates()
        rows = rows.merge(lookup.rename(columns={"map_path": "single_map"}),
                          on=keys, how="left", validate="many_to_one")
        missing = rows.loc[rows["single_map"].isna(), "image_id"]
        if not missing.empty:
            raise ValueError(f"No matching {target} map for {models['single']} at sigma "
                             f"{sigma:g} for {missing.iloc[0]}")
        return rows
    keys = ["image_id", "true_label", "pred_label"]
    for role, model in models.items():
        lookup = data.loc[data["model"].eq(model), keys + ["map_path"]].drop_duplicates()
        column = f"{role}_map"
        lookup = lookup.rename(columns={"pred_label": f"{model}_pred_label", "map_path": column})
        rows = rows.merge(lookup, on=["image_id", "true_label", f"{model}_pred_label"],
                          how="left", validate="many_to_one")
        missing = rows.loc[rows[column].isna(), "image_id"]
        if not missing.empty:
            raise ValueError(f"No matching {target} map for {model} at sigma {sigma:g} "
                             f"for {len(missing)} selections, including {missing.iloc[0]}")
    return rows


def render(row, models, sigma, target, destination, *, normalization, interpolation,
           blur_face_sigma, add_diff, titles=True, **options):
    with Image.open(row["original"]) as source:
        original = source.convert("RGB")
    blurred = original.filter(ImageFilter.GaussianBlur(radius=sigma))
    panels = [(original, f"Original · {row['true_label']}"), (blurred, f"Blurred · σ = {sigma:g}")]
    face = blurred if blur_face_sigma == sigma else original.filter(
        ImageFilter.GaussianBlur(radius=blur_face_sigma)
    )
    maps = {}
    for role, model in models.items():
        attention = overlays.load_attention_map(row[f"{role}_map"])
        attention = overlays.normalize_attention(attention, mode=normalization)
        maps[role] = overlays.resize_attention(attention, face.size, interpolation)
        overlay = overlays.create_overlay(face, maps[role], **options)
        if role == "single":
            overlay.save(destination)
            return
        label = row[f"{model}_pred_label"] if target == "pred" else row["true_label"]
        panels.append((overlay, f"{role} · {label}"))

    if add_diff:
        difference = maps["MIXED"] - maps["LOW"]
        magnitude = np.abs(difference)
        peak = magnitude.max()
        # Center zero in the colormap and weight opacity by magnitude.
        colors = 0.5 + 0.5 * difference / peak if peak else np.full_like(difference, 0.5)
        diff = overlays.create_overlay(face, colors, opacity_values=magnitude, **options)
        panels.append((diff, "MIXED − LOW"))

    # Leave a small gap between the input images and the attention maps.
    widths = [3, 3, 0.2] + [3] * (len(panels) - 2)
    fig = Figure(figsize=(sum(widths), 3.4 if titles else 3), layout="constrained")
    grid = fig.add_gridspec(1, len(widths), width_ratios=widths)
    for i, (image, title) in enumerate(panels):
        axis = fig.add_subplot(grid[0, i if i < 2 else i + 1])
        axis.imshow(image)
        if titles:
            axis.set_title(title)
        axis.set_axis_off()
    fig.savefig(destination, dpi=150)
    fig.clear()


def main():
    native = overlays.NATIVE_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path,
                        default=native / "attention_only/selected_examples/img_id_dict.csv")
    parser.add_argument("--image-ids", nargs="+", metavar="ID",
                        help="Plot only these image IDs (e.g. test_0764 test_1038). Defaults to all.")
    parser.add_argument("--metadata", type=Path, default=native / "metadata_all_models_native.csv")
    parser.add_argument("--image-root", type=Path, default=overlays.REPO_ROOT / overlays.paths["RAF_ALIGNED_ROOT"])
    parser.add_argument("--map-root", type=Path, default=overlays.REPO_ROOT / overlays.paths["ATTENTION_MAP_ROOT"])
    parser.add_argument("--sigma", type=float, default=8, help="Blur radius and required metadata sigma")
    parser.add_argument("--target", choices=["pred", "true"], default="pred")
    parser.add_argument("--single-model", metavar="MODEL",
                        help="Save one borderless PNG per example for MIXED, LOW or an exact "
                             "metadata model name. Add --no-overlay-on-face for transparent PNGs.")
    parser.add_argument("--output-dir", type=Path)
    group = parser.add_argument_group("Attention visualization")
    overlays.add_attention_options(group)
    group.add_argument("--face-cmap", "--face_cmap", default="rgb",
                       help="Use gray for grayscale or rgb for original colors beneath heatmaps.")
    group.add_argument("--blur-face-sigma", "--blur_face_sigma", type=float,
                       help="Blur beneath heatmaps only. Defaults to --sigma. Use 0 for sharp faces.")
    group.add_argument("--image-strength", type=float, default=1, help="Face contrast from 0 to 1.")
    group.add_argument("--overlay-on-face", "--overlay_on_face", action=argparse.BooleanOptionalAction,
                       default=True, help="Use --no-overlay-on-face for heatmaps alone.")
    group.add_argument("--no-titles", dest="titles", action="store_false",
                       help="Hide titles above all panels.")
    group.add_argument("--add-diff", action="store_true",
                       help="Show MIXED minus LOW after normalization. Opacity follows magnitude.")
    args = parser.parse_args()
    if args.single_model and args.add_diff:
        parser.error("--add-diff requires both models and cannot be used with --single-model")
    if args.sigma < 0:
        parser.error("--sigma must be nonnegative")
    if args.blur_face_sigma is None:
        args.blur_face_sigma = args.sigma
    if args.blur_face_sigma < 0 or not args.gamma > 0:
        parser.error("Face blur must be nonnegative and gamma must be positive")
    for value in ("alpha", "threshold", "image_strength"):
        if not 0 <= getattr(args, value) <= 1:
            parser.error(f"--{value.replace('_', '-')} must be between 0 and 1")
    style = dict(
        normalization=args.normalization, interpolation=args.interpolation,
        attn_cmap=args.attn_cmap, alpha=args.alpha, gamma=args.gamma,
        weighted_alpha=not args.constant_alpha, threshold=args.threshold or None,
        face_cmap=args.face_cmap, image_strength=args.image_strength,
        blur_face_sigma=args.blur_face_sigma, overlay_on_face=args.overlay_on_face,
        add_diff=args.add_diff, titles=args.titles,
    )
    rows, models = load_selection(args.examples)
    if args.single_model:
        models = {"single": models.get(args.single_model.upper(), args.single_model)}
        style["titles"] = False
    if args.image_ids:
        missing = sorted(set(args.image_ids) - set(rows["image_id"]))
        if missing:
            parser.error(f"Unknown image IDs in {args.examples}: {', '.join(missing)}")
        rows = rows.loc[rows["image_id"].isin(args.image_ids)]
    rows = match_maps(rows, models, args.metadata, args.sigma, args.target,
                      single=bool(args.single_model))
    for role in models:
        column = f"{role}_map"
        rows[column] = rows[column].map(lambda path: overlays.resolve_map_path(path, args.map_root))
    if not args.image_root.is_dir():
        parser.error(f"Image directory missing at {args.image_root}. Supply --image-root.")
    resolver = overlays.ImageResolver(args.image_root)
    rows["original"] = rows["image_id"].map(resolver.resolve)

    suffix = "_subset" if args.image_ids else ""
    if args.single_model:
        mode = "overlay" if args.overlay_on_face else "transparent"
        suffix += f"_{overlays.sanitize_filename_component(args.single_model)}_{mode}"
    output = args.output_dir or args.examples.parent / f"figures_sigma{args.sigma:g}_{args.target}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for index, row in rows.iterrows():
        group = overlays.sanitize_filename_component(row["selection_group"])
        name = overlays.sanitize_filename_component(row["image_id"])
        filename = f"{index + 1:03d}_{group}_{name}.png"
        render(row, models, args.sigma, args.target, output / filename, **style)
        files.append(filename)
    rows["figure"] = files
    rows[["figure", "image_id", "original", *[f"{role}_map" for role in models]]].to_csv(
        output / "figure_sources.csv", index=False
    )
    details = {
        "visualization": style,
        **models, "sigma": args.sigma, "target": args.target,
        "selected_examples": str(args.examples.resolve()),
        "metadata": str(args.metadata.resolve()), "figure_count": len(files),
    }
    (output / "run.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(files)} figures in {output}")


if __name__ == "__main__":
    main()
