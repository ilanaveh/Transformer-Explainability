# APViT visualizations

From the repository root:

```powershell
python feature_visualization/main.py --models RAF_blur0_freeze RAF_blur8_freeze --images face1.jpg face2.jpg --mode compare_models --sigmas 0 8 --all-blurs
```

Or copy `run.example.json`, edit the models/images/settings, and run:

```powershell
python feature_visualization/main.py --config feature_visualization/run.local.json
```

CLI options override config settings. Config paths are relative to the config
file; CLI paths are relative to your working directory. `--help` lists options.

## Choose the output

| `--mode` | Result | Default layer |
|---|---|---|
| `aggregate` (default) | All-channel mean absolute activation to power `--p` | `extractor.body.2` |
| `features` | Individual channel maps | First CNN convolution |
| `filters` | Learned convolutional kernels; no image needed | First CNN convolution |
| `both` | Filters and individual channel maps | First CNN convolution |
| `gradcam` | Class-specific Grad-CAM | `extractor.body.2` |
| `compare_models` | Shared-scale model grid and pair differences | `extractor.body.2` |
| `mean_features` | Average saved maps across test images, then plot means; no model loading | All saved layers |

| Option | Usage |
|---|---|
| `--models NAME ...` | Names under APViT's `work_dirs`, or full checkpoint paths |
| `--images FILE ...` | Multiple images or quoted patterns, e.g. `"faces/*.jpg"` |
| `--input-dir DIR [--recursive]` | All images in a directory |
| `--sigmas 0 8` | One sigma per model; one value applies to all |
| `--all-blurs` | Every model at every supplied sigma |
| `--layers NAME ...` | Multiple layers; discover names with `--list-layers` |
| `--data-only` | Save NPZ arrays + JSON settings, without importing plotting |
| `--plots maps` / `--plots overlays` | Only standalone maps / only overlays |
| `--plots comparison` / `--plots differences` | Only model grids / only pair differences |
| `--map-method gradcam` | Use Grad-CAM in comparison mode (default: activation) |
| `--class-index 4` | Grad-CAM target; omitted means each input's predicted class |
| `--channels 0 12 25` | Select plotted channels in features/filters modes |
| `--top-k 32` | Show the first 32 channels (default: 16); all channels are exported |
| `--input-channels 0 1 2` | Input-channel slices for filter plots |
| `--p 2` / `--border 1` | Aggregation exponent / excluded outer map cells |

Combine plot choices, e.g. `--plots overlays differences`. Data is always saved.
Comparisons use shared color limits and interior-sum normalization, so they
compare spatial distributions. All-blur grids use two rows per sigma and model
pairs are compared at the same sigma. Specify a common Grad-CAM class to explain
the same class across models. Grad-CAM follows [Selvaraju et al.](https://arxiv.org/abs/1610.02391).

## Selected attention examples

Use the image IDs from
`compare_models/attention_maps/NATIVE_RESOLUTION/WITH_POOLING/attention_only/selected_examples/img_id_dict.csv`
across all selection groups. For example, to plot individual feature channels:

```powershell
.\.venv\Scripts\python feature_visualization/main.py --models RAF_blur0_freeze --selected-examples --mode features --layers extractor.input_layer.0 extractor.body.0 extractor.body.1 extractor.body.2
```

Use `--mode aggregate --p 2` for one spatial map per layer. The default image
directory is `../../Data/RAF-DB`. Override it with `--input-dir` and optionally
`--recursive`. Only selected IDs are processed, once each. Missing or ambiguous
IDs stop the run before inference. Use `--selected-examples path/to/file.csv`
for another CSV with an `image_id` column. In JSON set `"selected_examples": true`
or supply a CSV path relative to the config file. Omit `--images`.

To average just this subset, use a separate `--output-dir` for these maps and
point both `--maps-dir` and `--output-dir` there when running `mean_features`.

## Resume a batch

Rerun the same command to fill gaps. In `features`, `aggregate`, and the feature
part of `both`, the script checks the NPZ and JSON for each image, layer, model
and sigma before preparing images. Only images with missing or outdated maps
go through the model. Missing PNGs can be drawn from the saved arrays.
Keep `--data-only` if you want only numerical outputs. Explicit `--layers`
lets a completed feature batch skip model loading as well.

Use `--recompute` to force a fresh run. The fast check uses metadata, file sizes
and input/checkpoint timestamps. It does not verify every compressed array.

## Mean maps over test images

After generating per-image files, run either command:

```powershell
python feature_visualization/mean_maps.py --maps-dir "figures/apvit_features"
python feature_visualization/main.py --mode mean_features --maps-dir "figures/apvit_features"
```

This averages saved `features` tensors across distinct test images **separately
for each model, input sigma, and layer**. Figures show mean channels (first 16;
change with `--top-k` or `--channels`). All mean channels are saved in NPZ files,
with image counts and source-file lists in JSON. Outputs go under
`OUTPUT_DIR/mean_feature_maps/MODEL_testSIGMA/`.

Existing matching means are reused by default, without reading individual-image
map arrays. This makes changes to layouts, channels, color display, or border
masking fast. Mean files are searched under the output directory and maps
directory; `--maps-dir` may also point directly into `mean_feature_maps/`.
The script checks filenames for additional inputs, fills missing groups, and
extends existing means using their image counts and newly saved maps.
This also works with `--mean-source aggregate` and `--by-emotion`.
Use `--recompute-means` (or `--recompute`) after replacing or removing existing
input maps, changing labels, or rebuilding maps at the same paths.

Optional filters: `--models m1 m2`, `--layers extractor.body.0 extractor.body.2`,
and `--sigmas 0 8`. Omitted filters include all saved models/layers/sigmas;
checkpoint files and original images are not required. Use `--mean-source
aggregate` or `--mean-source gradcam` to average previously saved spatial maps
instead. Grad-CAM target classes and aggregation p values stay in separate
groups. The arithmetic mean uses raw values, before display normalization;
spatial-map borders are masked only for display. Use `--data-only` to save
the means without figures. Filter-weight files and comparison bundles are skipped.

To save means separately for each **ground-truth emotion**:

```powershell
python feature_visualization/main.py --mode mean_features --maps-dir "figures/apvit_features" --by-emotion
```

The default label file is `../../Data/RAF-DB/list_patition_label.txt`, resolved
from the repository location. Override with `--labels-file "X/list_patition_label.txt"`.
The standalone `mean_maps.py` accepts the same options. Files go under
`mean_feature_maps/MODEL_testSIGMA/by_emotion/EMOTION/`. Each output records the
emotion, image count, and source images. Labels use the original RAF-DB IDs:
1 Surprise, 2 Fear, 3 Disgust, 4 Happy, 5 Sad, 6 Angry, 7 Neutral. `_aligned`,
`_112`, and `_224` filename suffixes are matched to the original partition names.
Missing labels raise an error rather than silently dropping images. Grad-CAM
target classes remain separate from these ground-truth groups. Omit
`--by-emotion` to retain the existing mean over all images.

To put all available emotions in **one row** per model/sigma/layer:

```powershell
python feature_visualization/main.py --mode mean_features --by-emotion --emotion-layout row
```

Use `--emotion-layout both` to save separate emotion figures as well. Row figures
are saved directly in `MODEL_testSIGMA/by_emotion/`, with `_emotions.png` suffix,
one column per available emotion, image counts, and a shared grayscale colorbar.
For raw `features`, each column summarizes the mean tensor over all channels
using `mean(abs(mean_features)**p)` (default p=2). For `--mean-source aggregate`
or `gradcam`, each column uses the corresponding mean spatial map directly.
Each column is normalized by its interior spatial sum. Combined raw/display map
arrays and settings are saved alongside the figure; `--data-only` suppresses
both combined and separate figures while preserving those data files.

## Setup and files

Set the two pretrained paths in `paths.local.json` (template: `paths.example.json`).
Relative pretrained paths are relative to that file. The existing local mapping
was migrated; local settings are Git-ignored. Default APViT location: `../APViT`;
override with `--apvit-root`. Default checkpoint filename: `epoch_40.pth`;
override with `--checkpoint-file`. Only load trusted checkpoint files.

Outputs remain in `figures/apvit_features/`: model/test-sigma folders for maps,
model/filter folders for kernels, and comparison/input-sigma folders for grids.
Each input gets separate files. Identical image filenames from different folders
receive stable suffixes to prevent overwriting. Each model loads once per batch.

Code: `main.py` entry point; `cli.py` options; `workflow.py` batching; `models.py`
loading/preprocessing; `maps.py` computations; `outputs.py` numeric exports;
`plotting.py` optional figures; `model_names.py` display labels.
`compare_checkpoints.py` compares checkpoint parameters and BatchNorm buffers.
`mean_maps.py` averages and plots saved per-image maps.
