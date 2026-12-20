# Figure selection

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

```json
{
  "input_csv": "C:\\Users\\ilana\\Documents\\Zohary\\Faces\\github_projects\\Transformer-Explainability\\compare_models\\attention_maps\\NATIVE_RESOLUTION\\WITH_POOLING\\attention_only\\wide_pred_table.csv",
  "POOLING": true,
  "MIXED": "RAF_blur8_pretrained0-8_irse_freeze",
  "LOW": "RAF_blur8_irse_freeze",
  "settings": {
    "n": 20,
    "include_classes": null,
    "exclude_classes": null,
    "n_per_class": {
      "Surprise": 3,
      "Angry": 3,
      "Happy": 3,
      "Neutral": 3,
      "Sad": 3,
      "Disgust": 3,
      "Fear": 3
    },
    "ranking": "rank_sum",
    "return_rows": true
  },
  "groups": {
    "mixed_wins": {
      "models_correct": [
        "RAF_blur8_pretrained0-8_irse_freeze"
      ],
      "models_incorrect": [
        "RAF_blur8_irse_freeze"
      ],
      "confidence_preferences": [
        [
          "RAF_blur8_pretrained0-8_irse_freeze_true_confidence",
          "high"
        ],
        [
          "RAF_blur8_irse_freeze_true_confidence",
          "low"
        ]
      ]
    },
    "low_wins": {
      "models_correct": [
        "RAF_blur8_irse_freeze"
      ],
      "models_incorrect": [
        "RAF_blur8_pretrained0-8_irse_freeze"
      ],
      "confidence_preferences": [
        [
          "RAF_blur8_irse_freeze_true_confidence",
          "high"
        ],
        [
          "RAF_blur8_pretrained0-8_irse_freeze_true_confidence",
          "low"
        ]
      ]
    },
    "both_correct": {
      "models_correct": [
        "RAF_blur8_irse_freeze",
        "RAF_blur8_pretrained0-8_irse_freeze"
      ],
      "confidence_preferences": [
        [
          "RAF_blur8_irse_freeze_true_confidence",
          "high"
        ],
        [
          "RAF_blur8_pretrained0-8_irse_freeze_true_confidence",
          "high"
        ]
      ]
    },
    "both_wrong": {
      "models_incorrect": [
        "RAF_blur8_irse_freeze",
        "RAF_blur8_pretrained0-8_irse_freeze"
      ],
      "confidence_preferences": [
        [
          "RAF_blur8_irse_freeze_true_confidence",
          "low"
        ],
        [
          "RAF_blur8_pretrained0-8_irse_freeze_true_confidence",
          "low"
        ]
      ]
    }
  },
  "selected_rows": {
    "mixed_wins": 21,
    "low_wins": 20,
    "both_correct": 21,
    "both_wrong": 21
  }
}
```
