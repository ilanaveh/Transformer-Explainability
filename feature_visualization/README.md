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
