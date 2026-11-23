# PyTorch Implementation of [Transformer Interpretability Beyond Attention Visualization](https://arxiv.org/abs/2012.09838) [CVPR 2021]

#### Check out our new advancements- [Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers](https://github.com/hila-chefer/Transformer-MM-Explainability)!
Faster, more general, and can be applied to *any* type of attention!
Among the features:
* We remove LRP for a simple and quick solution, and prove that the great results from our first paper still hold!
* We expand our work to *any* type of Transformer- not just self-attention based encoders, but also co-attention encoders and encoder-decoders!
* We show that VQA models can actually understand both image and text and make connections!
* We use a DETR object detector and create segmentation masks from our explanations!
* We provide a colab notebook with all the examples. You can very easily add images and questions of your own!

<p align="center">
  <img width="400" height="450" src="new_work.jpg">
</p>

---
## ViT explainability notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hila-chefer/Transformer-Explainability/blob/main/Transformer_explainability.ipynb)

## BERT explainability notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hila-chefer/Transformer-Explainability/blob/main/BERT_explainability.ipynb)
---

## Updates
April 5 2021: Check out this new [post](https://analyticsindiamag.com/compute-relevancy-of-transformer-networks-via-novel-interpretable-transformer/) about our paper! A great resource for understanding the main concepts behind our work.

March 15 2021: [A Colab notebook for BERT for sentiment analysis added!](https://colab.research.google.com/github/hila-chefer/Transformer-Explainability/blob/main/BERT_explainability.ipynb)

Feb 28 2021: Our paper was accepted to CVPR 2021! 

Feb 17 2021: [A Colab notebook with all examples added!](https://github.com/hila-chefer/Transformer-Explainability/blob/main/Transformer_explainability.ipynb)

Jan 5 2021: [A Jupyter notebook for DeiT added!](https://github.com/hila-chefer/Transformer-Explainability/blob/main/DeiT_example.ipynb)


<p align="center">
  <img width="300" height="460" src="https://github.com/hila-chefer/Transformer-Explainability/blob/main/DeiT.PNG">
</p>


## Introduction
Official implementation of [Transformer Interpretability Beyond Attention Visualization](https://arxiv.org/abs/2012.09838).

We introduce a novel method which allows to visualize classifications made by a Transformer based model for both vision and NLP tasks.
Our method also allows to visualize explanations per class.

<p align="center">
  <img width="600" height="200" src="https://github.com/hila-chefer/Transformer-Explainability/blob/main/method-page-001.jpg">
</p>
Method consists of 3 phases:

1. Calculating relevance for each attention matrix using our novel formulation of LRP.

2. Backpropagation of gradients for each attention matrix w.r.t. the visualized class. Gradients are used to average attention heads.

3. Layer aggregation with rollout.

Please notice our [Jupyter notebook](https://github.com/hila-chefer/Transformer-Explainability/blob/main/example.ipynb) where you can run the two class specific examples from the paper.


![alt text](https://github.com/hila-chefer/Transformer-Explainability/blob/main/example.PNG)

To add another input image, simply add the image to the [samples folder](https://github.com/hila-chefer/Transformer-Explainability/tree/main/samples), and use the `generate_visualization` function for your selected class of interest (using the `class_index={class_idx}`), not specifying the index will visualize the top class.

## APViT convolutional filters and feature maps

### Grad-CAM

Use `--mode gradcam` to visualize standard
[Grad-CAM (Selvaraju et al.)](https://arxiv.org/abs/1610.02391). The default
target layer is `extractor.body.2`; `--layer`/`--layers` can select other spatial
modules. `--class-index` selects a zero-based checkpoint class index; if omitted,
each model/input's predicted class is used. APViT's differentiable `inference()`
path provides logits before softmax. The implementation spatially averages
target-logit gradients per channel, sums gradient-weighted activations, and
applies ReLU. Frozen CNN parameters are supported, without modifying the model
source or accumulating parameter gradients. `--p` is not used for Grad-CAM.

```powershell
python viz_features_apvit.py --apvit-root ../APViT --checkpoint /path/to/epoch_40.pth --image /path/to/face.jpg --mode gradcam --class-index 4
python viz_features_apvit.py --apvit-root ../APViT --checkpoints /path/to/model1/epoch_40.pth /path/to/model2/epoch_40.pth --image /path/to/face.jpg --mode compare_models --map-method gradcam --class-index 4 --blurs 0 8 --all-blurs
```

For comparisons, specify a common class index to explain the same class across
models; the predicted-class default may explain different classes. Grad-CAM
outputs have distinct filenames and record target/predicted class indices.
Standalone NPZ files also contain channel weights and logits. Grayscale maps,
chromatic overlays, border masking, and model/sigma folders follow the existing
plot conventions. Raw Grad-CAM values are preserved; displayed maps are
normalized by their valid interior spatial sum. `--border 0` includes the full
map, while the default `--border 1` masks its outer cells. Gradients pass through
the currently selected APViT tokens; discrete top-k selection itself is not
differentiated. This is class-specific attribution, separate from activation
aggregation.

For one spatial summary per model/input, use `--mode aggregate`. This computes
`mean(abs(features)**p, axis=channels)` over **all** channels. Defaults are
`--layer extractor.body.2 --p 2`. Select any supported spatial layer and any
finite `p >= 1`; channel-selection options are not accepted in this mode.

```powershell
python viz_features_apvit.py --apvit-root ../APViT --checkpoint /path/to/work_dirs/RAF_blur8/epoch_40.pth --image /path/to/face.jpg --mode aggregate --layer extractor.body.2 --p 2 --blur 8
```

Each layer produces a PNG with the input, aggregated map, and overlay, plus
an NPZ containing `raw_map` and `normalized_map`. Normalization divides by the
spatial sum, preserving an all-zero map as zero. The normalized map compares
spatial distributions; use the raw map or magnitude statistics in the JSON
to compare activation strength. PNG color limits are per map and shown in a
colorbar. Files include the layer and p and remain under the model/test-blur
subdirectory. Multiple `--layers` produce separate maps, without averaging
layers. This is activation aggregation, not class-specific attribution.

Aggregate plots exclude one outer map cell per side by default (`--border 1`).
The border is masked before display normalization and color scaling, without
stretching the interior over the image. Use `--border 0` to include the border.
The aggregate color scale runs from white (low) to black (high). Overlay
opacity is uniformly 0.5 in the interior. Original `raw_map` and `normalized_map` arrays remain
available; `display_map`, `valid_mask`, and `overlay_alpha` describe the
border-excluded rendering. The display map is normalized by its interior sum.

Pass multiple checkpoint paths using `--checkpoints` (aliases: `--checkpoint`,
`--models`). Supply one `--blurs` value per checkpoint in matching order, or a
single value to apply to every model (`--blur` is also accepted). Models run
sequentially and each keeps its own `MODEL_NAME_testBLUR` output directory.

```powershell
python viz_features_apvit.py --apvit-root ../APViT --checkpoints /path/to/work_dirs/RAF_blur0/epoch_40.pth /path/to/work_dirs/RAF_blur8/epoch_40.pth --blurs 0 8 --image /path/to/face.jpg --mode aggregate
```

Use `--blurs 8` in that command to test both models at blur 8 instead.

Add `--all-blurs` to evaluate the Cartesian product of models and input sigmas,
instead of pairing models with individual blurs. In `compare_models` mode,
columns remain models and each sigma gets two rows: standalone grayscale maps
and chromatic overlays on the corresponding blurred inputs. There is no
separate input-image row in this layout. Color limits are shared across all
models and all sigmas. Pairwise differences compare models at the same sigma,
with one row per sigma and one column per model pair. Outputs go under
`compare_models/all_blurs_input_sigmas_0_4_8/` for blurs 0, 4, and 8.

```powershell
python viz_features_apvit.py --apvit-root ../APViT --checkpoints /path/to/work_dirs/RAF_blur0/epoch_40.pth /path/to/work_dirs/RAF_blur8/epoch_40.pth --blurs 0 4 8 --all-blurs --image /path/to/face.jpg --mode compare_models
```

Use `--mode compare_models` with at least two checkpoints to generate two
figures per selected layer under
`OUTPUT_DIR/compare_models/input_sigmas_SIGMA1_SIGMA2_.../`:

1. A three-row grid, one column per model: the actual preprocessed RGB input
   (including that model's input blur), its aggregated feature map, and the
   map overlaid on that input with uniform 50% opacity in the valid interior.
   All maps share one white-to-black color scale and colorbar.
   Overlays use the chromatic `inferno` scale with a separate colorbar and
   the same numerical limits across models. Standalone aggregate overlays
   also use `inferno`.
2. Signed difference maps for every unordered pair of models, with labeled
   subtraction order and one shared symmetric red–blue scale. Red indicates
   larger values in the first model; blue indicates larger values in the second.

Visualization labels use the dictionary in `apvit_model_names.py` (Mixed, Low,
or High), with original names as a fallback. Comparison labels also show the
input sigma. Sigma values in the output subfolder follow the model order; for
example, `input_sigmas_0_8` or `input_sigmas_8_8`. All comparison PNG, NPZ, and
JSON outputs go in that subfolder. The bottom row has no subplot titles.

```powershell
python viz_features_apvit.py --apvit-root ../APViT --checkpoints /path/to/work_dirs/RAF_blur0/epoch_40.pth /path/to/work_dirs/RAF_blur8/epoch_40.pth --blurs 0 8 --image /path/to/face.jpg --mode compare_models --layer extractor.body.2 --p 2
```

As in aggregate mode, all channels are used, the default layer is
`extractor.body.2`, and the outer border is excluded. Each map is normalized by
its own interior spatial sum before plotting and subtraction: this compares
spatial distributions, not absolute activation magnitudes. Selected layers
must have matching spatial grid shapes across models. No map resizing is
performed for subtraction. NPZ exports contain raw maps, plotted maps, signed
differences, pair indices, model labels, and the valid mask; JSON records model
checkpoints, input blurs, normalization, and both shared color ranges.

For trusted legacy pretrained files, the script temporarily sets PyTorch's
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` during APViT model construction. This lets
the external APViT code load older checkpoints without source changes; the
previous environment setting is restored afterward.

Set `extractor.pretrained` and `vit.pretrained` in `apvit_paths.local.json`
to the local pretrained checkpoint files. This machine-specific file is ignored
by Git; `apvit_paths.example.json` provides a template. Use forward slashes in
Windows JSON paths (for example, `C:/models/best_checkpoint.pth`). Relative paths
are resolved from the mapping file's directory. The script applies these
overrides before building the model, without changing `args_for_build_mdl.json`.
Use `--local-paths FILE` to select another mapping file. Both files must exist.

`viz_features_apvit.py` adapts the first two approaches in the
[CNN Visualization notebook](https://github.com/shivvignesh/VGG-Feature-maps-GradCAM/blob/master/CNN_Visualization.ipynb):

- `--mode filters`: plot learned `Conv2d` kernel weights, one output filter per
  row and one input-channel slice per column. No input image or forward pass is
  required. Shared min/max normalization is used across the layer's weights.
- `--mode features`: plot intermediate spatial activations for a face image.
  Forward hooks capture the exact selected module outputs in evaluation mode.
- `--mode both` (default): produce both outputs for the selected layers.

The default layer is the first `Conv2d` in the CNN extractor (normally
`extractor.input_layer.0`). Use `--layers` to inspect several stages. Filters
mode requires convolutional layers; features mode accepts any module returning
`[1, C, H, W]` (or a single spatial tensor in a tuple/list). Transformer tokens
are not reshaped into grids. The 1x1 convolution `vit.projs.0` can also be
selected, but its kernel slices are single scalar weights, not spatial patterns.
Grad-CAM is available separately; the filters, features, and aggregate modes
remain direct weight/activation visualizations.

Each layer produces PNG grids, NPZ files containing unnormalized full arrays,
and JSON settings. Outputs are saved under `OUTPUT_DIR/MODEL_NAME_testBLUR/`
(for example, `figures/apvit_features/RAF_blur8_test8/`), where the
model name is the directory immediately after `work_dirs/` in `--checkpoint`.
For checkpoint paths without `work_dirs/`, the parent directory name is used
(or the checkpoint stem when there is no parent directory).
Filter exports include bias when present and the convolution
group count; input-channel indices refer to slices within each group. Feature
exports preserve signed values; each displayed channel uses its own symmetric
color scale (red positive, blue negative), so colors across panels do not
indicate equal magnitudes. Feature maps are raw module outputs: select an
activation module to inspect post-activation values, or a convolution module
for its direct output. The script uses the original APViT classifier, external
dependencies, matching `args_for_build_mdl.json`, and original classifier
checkpoint. Load only trusted checkpoints.

```powershell
python viz_features_apvit.py --apvit-root /path/to/APViT --checkpoint /path/to/epoch_40.pth --mode filters --layer extractor.input_layer.0
python viz_features_apvit.py --apvit-root /path/to/APViT --checkpoint /path/to/epoch_40.pth --mode features --image /path/to/face.jpg --layers extractor.input_layer.2 extractor.body.0 extractor.body.1 extractor.body.2
python viz_features_apvit.py --apvit-root /path/to/APViT --checkpoint /path/to/epoch_40.pth --mode both --image /path/to/face.jpg --layer extractor.input_layer.0 --channels 0 1 2 3 4 5
python viz_features_apvit.py --apvit-root /path/to/APViT --list-layers
```

`--channels 0 12 25` chooses output channels; otherwise the first `--top-k 16`
channels are shown in index order. Filter grids show the first three input
channel slices unless selected with `--input-channels 0 1 2`. Explicit indices
must be valid for every selected layer. Input preprocessing matches
`viz_attn_apvit.py`: RGB, optional blur before resizing to 112 x 112, and
ImageNet normalization. Override size, blur, device, model arguments, and output
directory with `--image-size`, `--blur`, `--device`, `--model-args`, and
`--output-dir`.

## Credits
ViT implementation is based on:
- https://github.com/rwightman/pytorch-image-models
- https://github.com/lucidrains/vit-pytorch
- pretrained weights from: https://github.com/google-research/vision_transformer

BERT implementation is taken from the huggingface Transformers library:
https://huggingface.co/transformers/

ERASER benchmark code adapted from the ERASER GitHub implementation: https://github.com/jayded/eraserbenchmark

Text visualizations in supplementary were created using TAHV heatmap generator for text: https://github.com/jiesutd/Text-Attention-Heatmap-Visualization

## Reproducing results on ViT

### Section A. Segmentation Results

Example:
```
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./:$PYTHONPATH python3 baselines/ViT/imagenet_seg_eval.py --method transformer_attribution --imagenet-seg-path /path/to/gtsegs_ijcv.mat

```
[Link to download dataset](http://calvin-vision.net/bigstuff/proj-imagenet/data/gtsegs_ijcv.mat).

In the exmaple above we run a segmentation test with our method. Notice you can choose which method you wish to run using the `--method` argument. 
You must provide a path to imagenet segmentation data in `--imagenet-seg-path`.

### Section B. Perturbation Results

Example:
```
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./:$PYTHONPATH python3 baselines/ViT/generate_visualizations.py --method transformer_attribution --imagenet-validation-path /path/to/imagenet_validation_directory
```

Notice that you can choose to visualize by target or top class by using the `--vis-cls` argument.

Now to run the perturbation test run the following command:
```
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./:$PYTHONPATH python3 baselines/ViT/pertubation_eval_from_hdf5.py --method transformer_attribution
```

Notice that you can use the `--neg` argument to run either positive or negative perturbation.

## Reproducing results on BERT

1. Download the pretrained weights:

- Download `classifier.zip` from https://drive.google.com/file/d/1kGMTr69UWWe70i-o2_JfjmWDQjT66xwQ/view?usp=sharing
- mkdir -p `./bert_models/movies`
- unzip classifier.zip -d ./bert_models/movies/

2. Download the dataset pkl file:

- Download `preprocessed.pkl` from https://drive.google.com/file/d/1-gfbTj6D87KIm_u1QMHGLKSL3e93hxBH/view?usp=sharing
- mv preprocessed.pkl ./bert_models/movies

3. Download the dataset:

- Download `movies.zip` from https://drive.google.com/file/d/11faFLGkc0hkw3wrGTYJBr1nIvkRb189F/view?usp=sharing
- unzip movies.zip -d ./data/

4. Now you can run the model.

Example:
```
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./:$PYTHONPATH python3 BERT_rationale_benchmark/models/pipeline/bert_pipeline.py --data_dir data/movies/ --output_dir bert_models/movies/ --model_params BERT_params/movies_bert.json
```
To control which algorithm to use for explanations change the `method` variable in `BERT_rationale_benchmark/models/pipeline/bert_pipeline.py` (Defaults to 'transformer_attribution' which is our method).
Running this command will create a directory for the method in `bert_models/movies/<method_name>`.

In order to run f1 test with k, run the following command:
```
PYTHONPATH=./:$PYTHONPATH python3 BERT_rationale_benchmark/metrics.py --data_dir data/movies/ --split test --results bert_models/movies/<method_name>/identifier_results_k.json
```

Also, in the method directory there will be created `.tex` files containing the explanations extracted for each example. This corresponds to our visualizations in the supplementary.

## Citing our paper
If you make use of our work, please cite our paper:
```
@InProceedings{Chefer_2021_CVPR,
    author    = {Chefer, Hila and Gur, Shir and Wolf, Lior},
    title     = {Transformer Interpretability Beyond Attention Visualization},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2021},
    pages     = {782-791}
}
```
