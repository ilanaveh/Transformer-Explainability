"""
4/7/26
Assumes matched_balanced_scores_df & emotion_tests_df were created by comp_image_separability.py and saved in pickle in:
attention_maps{native_dir}{pool_dir}/emotion_separability_tests/{img_subset}/comp_image_separability_results_per_emotion{irse_suf}.pkl,
where img_subset is ALL_PRED (all images, predicted class) / ALL_TRUE (all images, true class) / CORRECT_PRED (only
images correctly classified by both models, predicted class - which is the same as true class).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Hashable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SINGLE_ROW = True  # Set True to save all emotions in one figure.
PLOT_PAIRWISE_MATRIX = False  # Also load the original sigma-8 results and save the matrix.
# Reorder the names below and uncomment the list to override the RAF-DB order.
# EMOTION_ORDER = None
EMOTION_ORDER = ["Happy", "Angry", "Sad", "Surprise", "Fear", "Disgust", "Neutral"]
NATIVE = True
POOLING = True
IRSE = True
native_dir = '/NATIVE_RESOLUTION' if NATIVE else ''
pool_dir = '/WITH_POOLING' if POOLING else ''
irse_suf = '_irse' if IRSE else ''

def _safe_filename_component(value: object) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return text.strip("_") or "unnamed"


def plot_separability_by_emotion_bars(
    matched_scores_df: pd.DataFrame,
    emotion_tests_df: pd.DataFrame,
    model_a: Hashable,
    model_b: Hashable,
    emotions: Sequence[Hashable] | None = None,
    model_labels: dict[Hashable, str] | None = None,
    score_a_col: str = "score_model_a",
    score_b_col: str = "score_model_b",
    corrected_p_col: str = "p_value_corrected",
    ylabel: str = "Separability",
    estimator: str = "mean",
    error_type: str = "sem",
    bar_width: float = 0.65,
    output_dir: str | Path | None = None,
    filename_prefix: str = "emotion_separability_barplot",
    dpi: int = 300,
    show: bool = True,
    single_row: bool = False,
) -> dict[Hashable, plt.Figure]:
    """
    Plot one bar plot per emotion, comparing model separability.

    Parameters
    ----------
    matched_scores_df:
        Output from paired_ttests_by_emotion_class_balanced().

        Required columns:
            image_id
            true_label
            score_model_a
            score_model_b

    emotion_tests_df:
        Emotion-specific test table.

        Required columns:
            emotion
            p_value_corrected

    model_a, model_b:
        Model identifiers.

    emotions:
        Emotions to plot and their order.

    model_labels:
        Optional display names for the two models.

    score_a_col, score_b_col:
        Columns containing model A and model B scores.

    corrected_p_col:
        Column containing corrected p-values.

    estimator:
        "mean" or "median"

    error_type:
        "sem", "std", or "none"

    single_row:
        Use one row of subplots with a shared y-axis and model legend.

    Returns
    -------
    figures:
        Dictionary mapping emotion -> figure. In single-row mode all entries share one figure.
    """
    required_score_cols = {
        "true_label",
        score_a_col,
        score_b_col,
    }
    missing_score_cols = required_score_cols - set(matched_scores_df.columns)
    if missing_score_cols:
        raise ValueError(
            "matched_scores_df is missing required columns: "
            f"{sorted(missing_score_cols)}"
        )

    required_test_cols = {"emotion", corrected_p_col}
    missing_test_cols = required_test_cols - set(emotion_tests_df.columns)
    if missing_test_cols:
        raise ValueError(
            "emotion_tests_df is missing required columns: "
            f"{sorted(missing_test_cols)}"
        )

    if estimator not in {"mean", "median"}:
        raise ValueError("estimator must be 'mean' or 'median'.")

    if error_type not in {"sem", "std", "none"}:
        raise ValueError("error_type must be 'sem', 'std', or 'none'.")

    if emotions is None:
        emotions = list(pd.unique(matched_scores_df["true_label"]))
    else:
        emotions = list(emotions)

    if model_labels is None:
        model_labels = {
            model_a: str(model_a),
            model_b: str(model_b),
        }

    display_label_a = model_labels.get(model_a, str(model_a))
    display_label_b = model_labels.get(model_b, str(model_b))

    # Requested colors, normalized to matplotlib scale [0, 1]
    color_a = np.array([128, 201, 128]) / 255.0
    color_b = np.array([190, 173, 212]) / 255.0

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    panels = []

    for emotion in emotions:
        emotion_scores = (
            matched_scores_df.loc[
                matched_scores_df["true_label"] == emotion,
                [score_a_col, score_b_col],
            ]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .reset_index(drop=True)
        )

        if emotion_scores.empty:
            print(f"Skipping {emotion!r}: no valid matched scores.")
            continue

        test_rows = emotion_tests_df.loc[
            emotion_tests_df["emotion"].astype(str) == str(emotion)
        ]

        if len(test_rows) > 1:
            raise ValueError(
                f"Multiple rows found in emotion_tests_df for emotion {emotion!r}."
            )

        corrected_p = np.nan
        if len(test_rows) == 1 and pd.notna(test_rows.iloc[0][corrected_p_col]):
            corrected_p = float(test_rows.iloc[0][corrected_p_col])

        scores_a = emotion_scores[score_a_col].to_numpy(dtype=float)
        scores_b = emotion_scores[score_b_col].to_numpy(dtype=float)

        n_images = len(emotion_scores)

        if estimator == "mean":
            center_a = float(np.mean(scores_a))
            center_b = float(np.mean(scores_b))
        else:
            center_a = float(np.median(scores_a))
            center_b = float(np.median(scores_b))

        if error_type == "sem":
            error_a = (
                float(np.std(scores_a, ddof=1) / np.sqrt(n_images))
                if n_images > 1
                else 0.0
            )
            error_b = (
                float(np.std(scores_b, ddof=1) / np.sqrt(n_images))
                if n_images > 1
                else 0.0
            )
        elif error_type == "std":
            error_a = float(np.std(scores_a, ddof=1)) if n_images > 1 else 0.0
            error_b = float(np.std(scores_b, ddof=1)) if n_images > 1 else 0.0
        else:
            error_a = 0.0
            error_b = 0.0

        panels.append((emotion, n_images, corrected_p, [center_a, center_b], [error_a, error_b]))

    if not panels:
        return {}

    # Keep the scale comparable across emotions, including both ends of each error bar.
    heights_all = np.array([panel[3] for panel in panels])
    errors_all = np.array([panel[4] for panel in panels])
    low = min(0.0, (heights_all - errors_all).min())
    high = max(0.0, (heights_all + errors_all).max())
    span = high - low or 0.01
    y_lower = low - 0.08 * span
    y_upper = high + (0.25 if any(panel[2] < 0.05 for panel in panels) else 0.08) * span

    figures = {}
    x_positions = np.array([0, 1], dtype=float)
    if single_row:
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3),
                                 sharey=True, squeeze=False)

    for i, (emotion, n_images, corrected_p, heights, errors) in enumerate(panels):
        if single_row:
            ax = axes[0, i]
        else:
            fig, ax = plt.subplots(figsize=(3, 3))

        ax.bar(
            x_positions[0],
            heights[0],
            width=bar_width,
            yerr=None if error_type == "none" else errors[0],
            capsize=3 if error_type != "none" else 0,
            color=color_a,
            label=display_label_a,
            edgecolor="black",
            linewidth=.5,
        )

        ax.bar(
            x_positions[1],
            heights[1],
            width=bar_width,
            yerr=None if error_type == "none" else errors[1],
            capsize=6 if error_type != "none" else 0,
            color=color_b,
            label=display_label_b,
            edgecolor="black",
            linewidth=1.0,
        )

        # Significance stars based on corrected p-value
        stars = ""
        if np.isfinite(corrected_p):
            if corrected_p < 0.001:
                stars = "***"
            elif corrected_p < 0.01:
                stars = "**"
            elif corrected_p < 0.05:
                stars = "*"

        if stars:
            bracket_y = high + 0.06 * span
            bracket_h = 0.04 * span

            ax.plot(
                [x_positions[0], x_positions[0], x_positions[1], x_positions[1]],
                [bracket_y, bracket_y + bracket_h, bracket_y + bracket_h, bracket_y],
                color="black",
                linewidth=1.5,
                clip_on=False,
            )

            ax.text(
                np.mean(x_positions),
                bracket_y + bracket_h,
                stars,
                ha="center",
                va="bottom",
                color="black",
                fontsize=8,
                # fontweight="bold",
            )

        ax.set_ylim(y_lower, y_upper)
        ax.axhline(0, linestyle="--", linewidth=1, color="black", alpha=0.4)
        if single_row:
            ax.set_xticks([])
        else:
            ax.set_xticks(x_positions)
            ax.set_xticklabels([display_label_a, display_label_b])
        if not single_row or i == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(f"{emotion} " f"(N={n_images})")

        figures[emotion] = fig
        if single_row and i < len(panels) - 1:
            continue

        if single_row:
            handles, labels = ax.get_legend_handles_labels()
            legend = fig.legend(handles, labels, loc="lower center",
                                ncol=2 if len(panels) > 1 else 1, frameon=False)
            bottom = legend.get_window_extent().y1 / fig.bbox.height
            fig.tight_layout(rect=(0, bottom, 1, 1))
        else:
            fig.tight_layout()

        if output_dir is not None:
            suffix = "all_emotions" if single_row else f"emotion-{_safe_filename_component(emotion)}"
            output_path = output_dir / f"{filename_prefix}__{suffix}.png"
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)

    return figures


def _directed_scores(pairwise, matched, models):
    """Return between-minus-within distances for each matched image and target."""
    # Pool sums and counts from both ends of unordered pairs. This avoids
    # materializing a second copy of the entire pairwise table.
    sides = []
    valid = (pairwise["model"].isin(models)
             & pairwise["image_id_a"].ne(pairwise["image_id_b"])
             & np.isfinite(pairwise["wasserstein"]))
    for anchor, target in (("a", "b"), ("b", "a")):
        keys = ["model", f"image_id_{anchor}", f"label_{anchor}", f"label_{target}"]
        side = (pairwise.loc[valid, keys + ["wasserstein"]]
                .groupby(keys, observed=True)["wasserstein"].agg(["sum", "count"]))
        side.index.names = ["model", "image_id", "true_label", "target"]
        sides.append(side)
    totals = sides[0].add(sides[1], fill_value=0)
    means = (totals["sum"] / totals["count"]).unstack("target")
    anchors = pd.MultiIndex.from_frame(matched[["image_id", "true_label"]])
    scores = []
    for model in models:
        distances = means.xs(model, level="model").reindex(anchors)
        within = np.array([
            distances.at[key, key[1]] for key in anchors
        ])
        scores.append(distances.sub(within, axis=0))
    return scores


def plot_separability_matrix(pairwise, results, emotions, output_dir, dpi=300):
    """Save directed comparisons with the same matched anchors as the summary bars."""
    if len(emotions) < 2:
        raise ValueError("The matrix requires at least two emotions.")
    models, = results["emotion_tests"][["model_a", "model_b"]].drop_duplicates().values
    matched = results["matched_balanced_scores"]
    scores = _directed_scores(pairwise, matched, models)
    for score, column in zip(scores, ["score_model_a", "score_model_b"]):
        balanced = score.sum(axis=1, skipna=False) / (len(score.columns) - 1)
        if not np.allclose(balanced, matched[column], atol=1e-7):
            raise ValueError("Pairwise distances do not reproduce the saved balanced scores.")
    n = len(emotions)
    fig, axes = plt.subplots(n, n, figsize=(2*n, 1.7*n), sharey=True, squeeze=False)
    colors = ["#80c980", "#beadd4"]
    for i, source in enumerate(emotions):
        rows = matched["true_label"].eq(source).to_numpy()
        for j, target in enumerate(emotions):
            ax = axes[i, j]
            ax.set_xticks([])
            if i == 0:
                ax.set_title(target)
            if j == 0:
                ax.set_ylabel(f"{source}\n(N={rows.sum()})")
            if i == j:
                ax.set_frame_on(False)
                ax.tick_params(left=False, labelleft=False)
                # The first row still needs a visible scale.
                if i == 0 and n > 1:
                    axes[0, 1].tick_params(labelleft=True)
                continue
            values = np.column_stack([s.loc[rows, target] for s in scores])
            if not len(values) or not np.isfinite(values).all():
                raise ValueError(f"Incomplete matched distances for {source} vs {target}")
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else None
            bars = ax.bar([0, 1], values.mean(axis=0), yerr=sem, capsize=3,
                          width=.65, color=colors, edgecolor="black", linewidth=.5)
            ax.axhline(0, linestyle="--", color="black", alpha=.4, linewidth=1)
    fig.suptitle("Separability by reference emotion (rows) and comparison emotion (columns)")
    fig.legend(bars, ["Mixed-resolution", "Low-resolution"], loc="lower center",
               ncol=2, frameon=False, title="Mean ± SEM across matched images")
    fig.tight_layout(rect=(0, .06, 1, .98))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "emotion_separability_barplot__pairwise_matrix.png",
                dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


if __name__ == "__main__":
    if EMOTION_ORDER is None:
        from create_attn_maps import EMOTIONS

    img_subset = 'ALL_PRED'  # 'CORRECT_PRED' / 'ALL_PRED' / 'ALL_TRUE'
    pickle_path = f"attention_maps{native_dir}{pool_dir}/emotion_separability_tests/{img_subset}/comp_image_separability_results_per_emotion{irse_suf}.pkl"
    results = pd.read_pickle(pickle_path)
    emotions = EMOTIONS if EMOTION_ORDER is None else EMOTION_ORDER
    output_dir = Path(pickle_path).parent / f"figures_bars{irse_suf}"


    figures = plot_separability_by_emotion_bars(
        matched_scores_df=results['matched_balanced_scores'],
        emotion_tests_df=results['emotion_tests'],
        model_a="mixed_pretrain",
        model_b="lowres_pretrain",
        emotions=emotions,
        model_labels={
            "mixed_pretrain": "Mixed-resolution",
            "lowres_pretrain": "Low-resolution",
        },
        estimator="mean",
        error_type="sem",
        output_dir=output_dir,
        show=False,
        single_row=SINGLE_ROW,
    )

    if PLOT_PAIRWISE_MATRIX:
        pairwise_path = (Path(f"attention_maps{native_dir}{pool_dir}")
                         / f"image_attention_separability_sigma8{irse_suf}_{img_subset}"
                         / "attention_map_separability_results.pkl")
        pairwise = pd.read_pickle(pairwise_path)["pairwise_distances"]
        plot_separability_matrix(pairwise, results, emotions, output_dir)
