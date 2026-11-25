# APViT project handoff for another Codex account

Updated 2026-11-25. Read this file and `feature_visualization/README.md` before
continuing work. This preserves the project context from the conversation;
it is not an export of the account's raw chat archive or authentication.

## Where to start

The active project is APViT facial-expression feature visualization. The latest
request was implemented: load selected saved means by constructed paths instead
of recursively scanning all JSON files. Explicit model/sigma/layer/map settings
require no directory discovery. Unspecified dimensions use shallow folder and
matching-filename discovery only. Reuse is the default; `--recompute-means`
explicitly rebuilds from per-image files. To plot
one emotion row, use `--mode mean_features --by-emotion --emotion-layout row`.
Combined figures/data go directly under
`figures/apvit_features/mean_feature_maps/MODEL_testSIGMA/by_emotion/`, with
an `_emotions` filename suffix. Separate emotion outputs remain available under
`by_emotion/EMOTION/`; use `--emotion-layout both` to create both figure layouts.
The user supplied the RAF-DB partition label file at the default location below.

There is no unfinished implementation request. The mean-map changes are committed
as `540f64d`. Preserve the user's separate changes to generated map files.

Repository:
`C:/Users/ilana/Documents/Zohary/Faces/github_projects/Transformer-Explainability`

External model repository: `../APViT`.
Shell: PowerShell. Timezone: Asia/Jerusalem.

To resume with another account, open this same workspace and ask it to read
`CODEX_HANDOFF.md`. For a fresh checkout, see the recovery section below.

## User preferences and scope

- Keep this handoff current after substantive implementation changes, new findings,
  verification results, and Git updates. Refresh the recovery snapshot, patch,
  and manifest when their contents change. Record unfinished work before stopping
  a session so another account can continue from the current state.
- Act on implementation requests and finish the work; avoid unnecessary confirmations.
- Keep explanations, usage documentation, and Git commit messages short and informative.
- Keep feature visualization code in its own folder, with one convenient main entry point.
- Preserve the original APViT/model source when a compatibility fix can live locally.
- Support model lists, per-model or all-combination input sigmas, multiple inputs,
  selectable layers, and numeric-only exports.
- The original request excluded attribution methods, but the user later explicitly
  requested Grad-CAM. Grad-CAM is now implemented and authorized.
- No attention rollout or relevance propagation was added to this visualization workflow.
- The user requested committing the current changes with short informative
  messages. Feature code and handoff documentation are committed separately;
  generated maps, checkpoints, and local recovery archives are excluded. No push requested.

## Current code organization

All feature tools are under `feature_visualization/`:

| File | Responsibility |
|---|---|
| `main.py` | Main CLI entry point and dispatch |
| `cli.py` | Options, JSON config, model/input discovery |
| `workflow.py` | Batch inference; loads each checkpoint once |
| `_runs.py` | Pair models/sigmas or expand all combinations |
| `models.py` | APViT loading, preprocessing, local paths, labels |
| `model_names.py` | User-editable display-name dictionary |
| `maps.py` | Feature capture, activation aggregation, Grad-CAM |
| `outputs.py` | NPZ/JSON exports; lazily calls plotting |
| `plotting.py` | Optional figures |
| `mean_maps.py` | Dataset mean maps from existing per-image files |
| `emotion_labels.py` | Original RAF-DB ground-truth IDs and filename matching |
| `compare_checkpoints.py` | Compare checkpoint parameters and buffers |
| `README.md` | Short usage guide and option tables |
| `run.example.json` | Editable run settings template |
| `paths.example.json` | Template for two local pretrained file paths |
| `paths.local.json` | Actual local paths, Git-ignored |
| `visualization_notes.md` | Historical conceptual explanation; some initial behavior is superseded |

Old root files such as `viz_features_apvit.py`, `apvit_model_names.py`, and
`compare_apvit_checkpoints.py` were moved/replaced during the reorganization.
Use the new entry points rather than recreating the monolithic root script.

## Common commands

Run commands from the repository root, using the project environment:

```powershell
.\.venv\Scripts\python feature_visualization/main.py --help
.\.venv\Scripts\python feature_visualization/main.py --config feature_visualization/run.local.json
```

Copy/edit `run.example.json` if a local run config is needed. Config paths are
relative to the config file; CLI paths are relative to the working directory.
CLI options override config settings.

Generate all channel data for all images in a directory, four CNN outputs:

```powershell
python feature_visualization/main.py --input-dir "X" --models m1 m2 m3 m4 --sigmas 0 0 8 8 --mode features --layers extractor.input_layer.2 extractor.body.0 extractor.body.1 extractor.body.2 --data-only
```

Without `--all-blurs`, model/sigma lists are paired in order. One sigma applies
to every model. With `--all-blurs`, test every model at every supplied sigma.
Use `--recursive` to include subdirectories. `--images` also accepts file lists
or quoted wildcard patterns. Duplicate image stems receive stable suffixes.

Model comparisons:

```powershell
python feature_visualization/main.py --models RAF_blur0_pretrained0-8_freeze RAF_blur8_pretrained0-8_freeze_fix_projs --images face.jpg --sigmas 0 8 --all-blurs --mode compare_models
```

Use `--map-method gradcam --class-index 4` for Grad-CAM comparisons. Standalone
Grad-CAM uses `--mode gradcam`. The default class is each input's predicted
class; explicitly choose a common class for comparisons of the same class.

Dataset means, from saved files without reloading a model:

```powershell
python feature_visualization/main.py --mode mean_features --maps-dir "figures/apvit_features"
python feature_visualization/mean_maps.py --maps-dir "figures/apvit_features"
```

Mean mode defaults to all saved models, layers, and sigmas. Optional filters:
`--models NAME ...`, `--layers NAME ...`, `--sigmas 0 8`. Checkpoints and original
input images are not needed. Use `--mean-source aggregate` or `gradcam` to average
saved spatial maps instead of raw feature tensors. `--data-only` suppresses figures.

Emotion-specific means:

```powershell
python feature_visualization/main.py --mode mean_features --by-emotion
```

Default labels: `C:/Users/ilana/Documents/Zohary/Faces/Data/RAF-DB/list_patition_label.txt`,
resolved from the repository location as `../../Data/RAF-DB/list_patition_label.txt`.
Override with `--labels-file`. The file has 15,339 original RAF-DB image/label pairs.
Original IDs are 1 Surprise, 2 Fear, 3 Disgust, 4 Happy, 5 Sad, 6 Angry, 7 Neutral;
these differ from the classifier output indices. `_aligned`, `_112`, and `_224`
filename suffixes match original names. Missing labels raise an error.
Ground-truth emotion and Grad-CAM target class are independent grouping keys.
JSON/NPZ outputs record the emotion, original RAF label, and count. The global
mean behavior is unchanged when `--by-emotion` is omitted.

For one row with one column per available emotion, add `--emotion-layout row`.
Columns are ordered by original RAF label, show counts, and share a grayscale
colorbar. Raw mean feature tensors are summarized over all channels using
`mean_c(abs(mean_images(features))**p)` (default p=2), so there is one spatial
map per emotion. Saved aggregate/Grad-CAM means are displayed directly. Each
column is normalized by its own border-excluded spatial sum. Combined NPZ/JSON
preserve raw spatial summaries, display maps, counts, labels, and shared limits.
The default layout is `separate`; `both` saves both kinds of figure. All layouts
still honor `--data-only`. Separate per-emotion mean arrays are always saved.

Mean plotting now loads existing matching `mean_feature_map` NPZ/JSON outputs
first, without opening per-image map arrays. It searches the output/maps mean
folders, or a `--maps-dir` directly within `mean_feature_maps/`. Source-file
paths prevent reusing another dataset's means when a raw maps directory is
selected. Emotion/global groups, source type, model, layer, sigma, and Grad-CAM
target filters are respected. Cached emotion means can be plotted without the
original image arrays or RAF label file. If no matching means exist, compute
them as before. Existing caches do not automatically discover new inputs or
additional groups: pass `--recompute-means` after changing inputs/labels or when
new groups should be included. The console explicitly reports cache reuse.

`cached_mean_paths()` now constructs filenames directly for explicit
`--models`, `--sigmas`, and `--layers`. Emotion names are enumerated from the
fixed RAF label dictionary, without scanning emotion folders. Saved aggregate
means additionally use an explicit `--p` to construct an exact path; when p was
not supplied (in CLI or config), only matching `aggregate_p*` filenames are
discovered. Grad-CAM uses exact filenames when `--class-index` is supplied.
Without full selections, only immediate model/sigma folders and matching mean
filenames are discovered. There is no `rglob('*.json')` in cache loading, and
combined emotion-row metadata is skipped without reading it. Recursive NPZ
discovery remains only for genuinely recomputing per-image means.

## Computation and plotting decisions

- Inference mode defaults to `aggregate`; `features` displays individual channels,
  `filters` learned kernels, `both` both kinds, and `compare_models` shared-scale grids.
- `features`/`filters` default to the first extractor convolution. Aggregate,
  Grad-CAM, and comparison modes default to `extractor.body.2`.
- Feature grids show the first 16 channel indices, not the strongest channels.
  `--top-k` changes that count; `--channels` selects indices explicitly. All
  feature channels remain in the NPZ export, regardless of what is plotted.
- Filters require an individual Conv2d, e.g.
  `extractor.body.2.0.res_layer.1`, not an entire stage. The other main convolution
  in an IR-50 block is `res_layer.3`. Filters show output/input channel slices.
- Activation aggregation is `mean(abs(features)**p, axis=channels)`, default p=2.
  This measures activation strength, not class contribution.
- Raw arrays are preserved. Spatial display maps divide by their valid interior
  spatial sum. Independent normalization compares spatial distribution, not
  absolute magnitudes; retain that distinction in interpretation.
- `--border 1` masks one outer cell per side before display normalization and
  color scaling. Interior positions are not stretched to fill the image.
- Standalone spatial maps are white low / black high (`gray_r`). Overlays use
  `inferno`, uniformly 50% opaque in the valid interior. No value-dependent alpha.
- Comparison maps share numerical limits across all models and sigmas. Overlays
  have a separate chromatic colorbar with the same numerical limits.
- Ordinary comparison figures have input, map, and overlay rows. All-blur
  figures have two rows per sigma (map + overlay), with models as columns.
- Differences are signed first-minus-second maps, with a shared symmetric
  red-blue scale. In all-blur mode, compare model pairs at the same sigma.
- `--plots` selects maps, overlays, comparison grids, and/or differences;
  `--data-only` writes NPZ/JSON without invoking this package's plotting module.
- Grad-CAM uses APViT's differentiable `model.inference()` pre-softmax logits,
  averages target gradients over spatial dimensions, sums weighted feature
  channels, and applies ReLU. It supports frozen parameters by making the input
  differentiable. Hooks are removed even on errors and clones protect against
  downstream in-place operations. Discrete top-k token selection is not differentiated.
- Mean-map mode streams raw arrays and takes an elementwise arithmetic mean over
  distinct images within each model/layer/sigma/preprocessing group. Signed
  channel means remain signed. It does not average individually normalized maps.
  Different Grad-CAM classes and aggregate p values remain separate. Duplicate
  per-image exports are excluded. Original files are not overwritten.

## Outputs

Base directory: `figures/apvit_features/`, override with `--output-dir`.

- Per-image maps: `MODEL_testSIGMA/IMAGE_LAYER_features.npz` (or aggregate/Grad-CAM suffix).
- Filters: `MODEL/filters/`.
- Comparisons: `compare_models/input_sigmas_.../`, with `all_blurs_` prefix when appropriate.
- Means: `mean_feature_maps/MODEL_testSIGMA/LAYER_mean_features.png`, plus NPZ/JSON.
- Mean NPZ includes all channels (`mean_features`/`mean_map`) and image count;
  JSON includes source image and file lists.
- Individual feature plots use independent symmetric color scales per channel.
  Shared channel indices across independently trained models need not be semantic matches.

## Model names and local assets

| Checkpoint directory | Plot label |
|---|---|
| `RAF_blur8_pretrained0-8_freeze_fix_projs` | Mixed (LR finetune) |
| `RAF_blur0_pretrained0-8_freeze` | Mixed (HR finetune) |
| `RAF_blur8_freeze` | Low |
| `RAF_blur0_freeze` | High |

Names are in `feature_visualization/model_names.py`; original names remain in
checkpoint paths and model output directories.

Actual full classifier checkpoints: `../APViT/work_dirs/MODEL/epoch_40.pth`.
Actual local backbone path overrides, relative to `feature_visualization/paths.local.json`:

```json
{
  "extractor.pretrained": "../backbone_checkpoints_local/IR_SE_50_ArcFace_Blur8_2wrkrs_watchdog/checkpoint.pth.tar",
  "vit.pretrained": "../backbone_checkpoints_local/deit_blur8_BS128/best_checkpoint.pth"
}
```

These override `extractor.pretrained` and `vit.pretrained` from
`../APViT/args_for_build_mdl.json` without editing that original JSON.
Actual image used for integration checks:
`C:/Users/ilana/Documents/Zohary/Faces/Faces_Paper/images_for_intro_fig/test_0551.jpg`.

## Backbone architecture and BatchNorm findings

For 112x112 input, the stem outputs 64x112x112; body stages 0/1/2 output
64x56x56, 128x28x28, and 256x14x14. They contain 3/4/14 residual blocks with two
main 3x3 convolutions each. The stem convolution is also 3x3. The projection
`vit.projs.0` is a 1x1 convolution mapping 256 channels to 768. The returned CNN
is the stem plus the first three residual stages, not merely three layers.

The HR- and LR-finetuned mixed checkpoints were compared directly:

| Component | Result |
|---|---|
| CNN learned parameters | All 157 tensors identical |
| CNN BatchNorm running means | All 45 differ |
| CNN BatchNorm running variances | All 45 differ |
| Batch counters | All 45 identical |
| Frozen ViT backbone | All 149 tensors identical |
| Projection parameters | Both tensors differ |
| Head parameters | Both tensors differ |

Detailed reports: `figures/checkpoint_comparison/comparison.json` and `.csv`.
Frozen weights do not freeze BatchNorm buffers. Different buffers change CNN
outputs for identical inputs. Checkpoints establish the differences, not exactly
when they arose. Parameter freezing with adapting BatchNorm is defensible as
domain adaptation, but should not be described as a completely unchanged backbone.

The ViT uses LayerNorm, with no equivalent running-statistics issue. Its supplied
config leaves dropout and stochastic-depth rates at zero. Frozen ViT weights can
still give different outputs because projections/CNN normalization change inputs.

Current external `../APViT/train.py` was inspected on the handoff date. It now
defines `freeze_bn_statistics(module, inputs)` (including SyncBatchNorm) and
registers an extractor forward pre-hook when
`cfg.get('freeze_extractor_batchnorm', False)` is true. Set that config flag to
freeze CNN statistics. This survives the runner's repeated `model.train()` calls.
This is a newer user-side change than the initial suggestion to gate on
`freeze_backbone`/`freeze_cnn`. Do not replace that current flag blindly.
Start controlled comparisons from identical weights AND buffers.

## Environment and verification

Current environment: `.venv/Scripts/python.exe`, Python 3.9.1, torch 2.8.0,
torchvision 0.23.0, mmcv 1.7.2, numpy 2.0.2, matplotlib 3.9.4, Pillow 11.3.0.
The root requirements file describes an older stack; avoid blindly reinstalling it.
APViT uses MMCV 1.x APIs. MMCV was installed in this environment during the work.

Old APViT pretrained loads omit `weights_only`. `models.py` temporarily sets
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` during construction, then restores it.
The complete classifier checkpoint is loaded explicitly with weights_only=False
when supported. Use trusted checkpoint files only. Do not edit external load
calls just to fix this compatibility issue.

YAPF/MMCV imports can hang in the sandbox while trying to write a grammar cache
under AppData outside the workspace. Full APViT integration checks succeeded
with approved execution outside the sandbox. This is separate from map code;
the account switch does not transfer tool approval rules.

Verified during this work:

- All 33 focused visualization tests passed after direct-path loading was added.
  Coverage includes emotion grouping, original
  RAF label conversion, suffix matching, and missing/conflicting label errors.
- Emotion-row tests verify the one-row/one-column-per-emotion layout, shared
  color scale, raw-feature channel summary, and numeric-only output.
- Cache tests assert that per-image NPZ arrays are not opened, force-refresh
  includes new images, mean-only emotion plotting works without labels/source
  arrays, model/sigma filters work, and other datasets' means are not reused.
- Explicit cache-path tests disable both `Path.glob` and `Path.rglob` and pass
  for feature, aggregate, and Grad-CAM means. Discovery tests verify unrelated
  JSON and combined-row metadata are not opened.
- Full real Grad-CAM inference succeeded at `extractor.body.2`.
- Real batch check passed for 2 models x 2 input files x 2 sigmas, data-only Grad-CAM.
- Real saved-data averaging/plotting passed for two existing test images,
  yielding a mean tensor shaped (256, 14, 14).
- Real emotion-specific averaging with the user's RAF label file produced
  separate Angry and Neutral figures for those saved test images.

Run focused tests:

```powershell
python -m unittest discover -s tests -p "test_feature_visualization*.py" -v
python -m unittest discover -s tests -p "test_viz_features_apvit.py" -v
```

## Git state and recovery

Branch: main. Latest feature-code commit: `540f64dc9500d690261c2538c3433d13151e32a8`.
The handoff documentation is saved in a separate commit; use `git log` for current HEAD.
Recent commits:

- `540f64d` Add cached emotion mean-map visualizations
- `fa56e2a` Reorganize APViT visualization tools
- `9189f16` Add Grad-CAM visualization and model comparisons
- `5ef0f57` Add APViT checkpoint comparison
- `427880c` Add APViT feature visualization

All feature-code changes and tests have been committed.
Several tracked generated JSON/NPZ files are also modified; they are pre-existing
user work, not part of the handoff patch. Local checkpoint directories and other
generated files may be untracked. Inspect `git status` before staging anything.

`codex_handoff/` contains a manifest, a portable feature-source ZIP, and a patch
of current feature-code changes (empty when all code is committed).
The ZIP also includes local path settings and snapshots of the external APViT
training script/model-arguments JSON and the RAF-DB partition labels. These are recovery copies, not instructions
to overwrite the external repository automatically.

If staying on this computer, retain the existing workspace and external APViT
directory; no restore operation is needed. If using a fresh checkout, restore
the repository at the latest committed version and apply `working_changes.patch`
only when it is nonempty. Alternatively, selectively recover files from `source_snapshot.zip`.
Do not apply the patch over changes already present.

Checkpoint binaries, datasets, generated per-image maps, and the virtual
environment are not bundled. Preserve them separately if changing computers.
Their locations are recorded above. This handoff contains no account credentials.
After updating this handoff or project code, run `python codex_handoff/refresh.py`
to refresh the source archive, working-code patch, and manifest without staging
or committing anything.

## References discussed

- Reference notebook: https://github.com/shivvignesh/VGG-Feature-maps-GradCAM/blob/master/CNN_Visualization.ipynb
- APViT: https://arxiv.org/abs/2212.05463
- Feature visualization: https://distill.pub/2017/feature-visualization/
- Activation-based channel aggregation: https://arxiv.org/abs/1612.03928
- Grad-CAM: https://arxiv.org/abs/1610.02391
- Chefer attribution (existing repository context): https://arxiv.org/abs/2012.09838
- Adaptive BatchNorm: https://arxiv.org/abs/1603.04779
- Corruption robustness through statistics adaptation: https://arxiv.org/abs/2006.16971
