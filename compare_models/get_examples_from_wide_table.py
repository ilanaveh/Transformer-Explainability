"""
10/09/26
Use wide table with prediction info from mixed and low models (saved from create_overlayed_figures.py), and choose
example images with low/high confidence from each model.
Use the output examples for plotting attention-maps via plot_diff_map_single.py.
Set SAVE_EXAMPLES to True to export the selection beside the input CSV.
     Output dir: attention_maps\NATIVE_RESOLUTION\WITH_POOLING\attention_only\selected_examples

"""

import json
from pathlib import Path

import pandas as pd


SAVE_EXAMPLES = True
POOLING = True
pool_dir = '/WITH_POOLING' if POOLING else ''
MIXED = "RAF_blur8_pretrained0-8_irse_freeze"
LOW = "RAF_blur8_irse_freeze"
# MIXED = "RAF_blur8_pretrained0-8_freeze_fix_projs"
# LOW = "RAF_blur8_freeze"

input_csv = Path(f'attention_maps/NATIVE_RESOLUTION{pool_dir}/attention_only/wide_pred_table.csv')
df = pd.read_csv(input_csv)

configs = {
    'mixed_wins':
        dict(models_correct=[MIXED],
             models_incorrect=[LOW],
             confidence_preferences=[
                 (f"{MIXED}_true_confidence", "high"),
                 (f"{LOW}_true_confidence", "low"),
             ],),
    'low_wins':
        dict(models_correct=[LOW],
             models_incorrect=[MIXED],
             confidence_preferences=[
                 (f"{LOW}_true_confidence", "high"),
                 (f"{MIXED}_true_confidence", "low"),
             ],),
    'both_correct':
        dict(models_correct=[LOW, MIXED],
             confidence_preferences=[
                 (f"{LOW}_true_confidence", "high"),
                 (f"{MIXED}_true_confidence", "high"),
             ],),
    'both_wrong':
        dict(models_incorrect=[LOW, MIXED],
             confidence_preferences=[
                 (f"{LOW}_true_confidence", "low"),
                 (f"{MIXED}_true_confidence", "low"),
             ],),
}


def select_images(
    df,
    n=5,
    models_correct=None,
    models_incorrect=None,
    confidence_preferences=None,
    exclude_classes=None,
    include_classes=None,
    n_per_class=None,
    ranking="rank_sum",
    return_rows=False,
):
    """
    Select images according to model accuracy, class, and confidence criteria.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain:
            image_id
            true_label
            <model>_pred_label
            <model>_pred_confidence
            <model>_true_confidence

    n : int or None
        Total number of images to return.
        Used only when n_per_class is None.

    models_correct : list[str], optional
        Models that MUST classify the image correctly.

    models_incorrect : list[str], optional
        Models that MUST classify the image incorrectly.

    confidence_preferences : list[tuple], optional
        Each tuple:
            (column_name, "high" or "low")

        Example:
            [
                ("model_A_pred_confidence", "high"),
                ("model_B_true_confidence", "low"),
            ]

    exclude_classes : list, optional
        true_label values to exclude.

    include_classes : list, optional
        If provided, ONLY these true_label values are considered.

    n_per_class : int or dict, optional
        Controls how many images to select from each true class.

        Examples
        --------
        Same number from every included/available class:
            n_per_class=3

        Different number for different classes:
            n_per_class={
                "Angry": 3,
                "Sad": 2,
                "Fear": 4,
            }

        If n_per_class is provided, selection is performed independently
        within each class and `n` is ignored.

    ranking : {"rank_sum", "lexicographic"}
        "rank_sum":
            Equal-weight rank combination across confidence criteria.

        "lexicographic":
            Sort first by criterion 1, then criterion 2, etc.

    return_rows : bool
        False -> return list of image_ids
        True  -> return selected DataFrame rows

    Returns
    -------
    list or pd.DataFrame
    """

    models_correct = models_correct or []
    models_incorrect = models_incorrect or []
    confidence_preferences = confidence_preferences or []
    exclude_classes = exclude_classes or []

    selected = df.copy()

    # =========================================================
    # Accuracy constraints
    # =========================================================
    for model in models_correct:
        selected = selected[
            selected[f"{model}_pred_label"] == selected["true_label"]
        ]

    for model in models_incorrect:
        selected = selected[
            selected[f"{model}_pred_label"] != selected["true_label"]
        ]

    # =========================================================
    # Confidence ranking
    # =========================================================
    if confidence_preferences:

        for column, preference in confidence_preferences:
            if column not in selected.columns:
                raise ValueError(f"Column not found: {column}")

            if preference not in {"high", "low"}:
                raise ValueError(
                    f"Preference must be 'high' or 'low', "
                    f"got: {preference}"
                )

        if ranking == "rank_sum":
            rank_cols = []

            for i, (column, preference) in enumerate(
                confidence_preferences
            ):
                rank_col = f"_rank_{i}"

                # rank = 1 always means "best"
                selected[rank_col] = selected[column].rank(
                    ascending=(preference == "low"),
                    method="average"
                )

                rank_cols.append(rank_col)

            selected["_selection_score"] = (
                selected[rank_cols].mean(axis=1)
            )

            selected = selected.sort_values("_selection_score")
            selected = selected.drop(columns=rank_cols)

        elif ranking == "lexicographic":

            sort_columns = [
                column
                for column, _ in confidence_preferences
            ]

            ascending = [
                preference == "low"
                for _, preference in confidence_preferences
            ]

            selected = selected.sort_values(
                sort_columns,
                ascending=ascending
            )

        else:
            raise ValueError(
                "ranking must be 'rank_sum' or 'lexicographic'"
            )

    # =========================================================
    # Class constraints
    # =========================================================
    if include_classes is not None:
        selected = selected[
            selected["true_label"].isin(include_classes)
        ]

    if exclude_classes:
        selected = selected[
            ~selected["true_label"].isin(exclude_classes)
        ]

    # =========================================================
    # Select N overall OR N per class
    # =========================================================
    if n_per_class is None:

        if n is not None:
            selected = selected.head(n)

    else:

        if isinstance(n_per_class, int):
            # Same number from every class that remains
            selected = (
                selected
                .groupby("true_label", sort=False, group_keys=False)
                .head(n_per_class)
            )

        elif isinstance(n_per_class, dict):
            parts = []

            for class_name, class_n in n_per_class.items():
                class_rows = selected[
                    selected["true_label"] == class_name
                ].head(class_n)

                parts.append(class_rows)

            if parts:
                selected = pd.concat(parts, ignore_index=False)
            else:
                selected = selected.iloc[0:0]

        else:
            raise TypeError(
                "n_per_class must be None, int, or dict"
            )

    # =========================================================
    # Return
    # =========================================================
    if return_rows:
        return selected

    return selected["image_id"].tolist()


def save_examples(img_id_dict, output_dir, settings):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_columns = [
        f"{model}_{field}"
        for model in (MIXED, LOW)
        for field in ("pred_label", "pred_confidence", "true_confidence")
    ]
    columns = ["image_id", "true_label", *model_columns, "_selection_score"]
    exported = {name: rows.filter(items=columns) for name, rows in img_id_dict.items()}
    pd.to_pickle(exported, output_dir / "img_id_dict.pkl")
    table = pd.concat(exported, names=["selection_group", "source_index"])
    table.to_csv(output_dir / "img_id_dict.csv")

    notes = """# Figure selection

Each group starts from the full prediction table. Every model in models_correct
must predict the true label. Every model in models_incorrect must predict a
different label. An omitted list imposes no constraint.

Rank all qualifying rows together before filtering by class. For each confidence
column, high favors larger values and low favors smaller ones. True confidence
is the probability assigned to the true label. With rank_sum, the best value
ranks first and ties receive their average rank. The selection score is the
mean of the available ranks, with smaller scores preferred. Lexicographic
ranking instead sorts by the listed columns in priority order.

Apply include_classes, then exclude_classes. If n_per_class is set, ignore n
and take up to the requested number of top rows per class. A mapping selects
only the listed classes in the order shown. Otherwise take the first n rows
overall, or all rows if n is null.

Both exports retain model predictions and confidence values only for MIXED and LOW.
The CSV preserves group order and the original zero-based source row index.
The pickle stores the dictionary of selected DataFrames.

## Run configuration and selected row counts

"""
    metadata = {
        "input_csv": str(input_csv.resolve()),
        "POOLING": POOLING,
        "MIXED": MIXED,
        "LOW": LOW,
        "settings": settings,
        "groups": configs,
        "selected_rows": {name: len(rows) for name, rows in img_id_dict.items()},
    }
    (output_dir / "selection.md").write_text(
        notes + "```json\n" + json.dumps(metadata, indent=2) + "\n```\n", encoding="utf-8"
    )


settings = dict(
    n=20,
    include_classes=None,
    exclude_classes=None,
    n_per_class={cls: 3 for cls in ['Surprise', 'Angry', 'Happy', 'Neutral', 'Sad', 'Disgust', 'Fear']},
    ranking="rank_sum",
    return_rows=True,
)
img_id_dict = {
    name: select_images(df, **settings, **cfg)
    for name, cfg in configs.items()
}

if SAVE_EXAMPLES:
    save_examples(img_id_dict, input_csv.parent / "selected_examples", settings)

print(img_id_dict)
