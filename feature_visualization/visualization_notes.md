# APViT feature visualization: layer choice, attention, and references

> Historical explanation of the initial script. The current script now supports
> convolutional kernel weights and intermediate feature maps with `--mode
> filters`, `--mode features`, or `--mode both`. Its default is the first CNN
> convolution, and it no longer creates the aggregate activation overlay
> discussed below. See feature_visualization/README.md for current usage.

I chose `vit.projs.0` as a practical starting point, **not because the literature identifies it as the best layer**. Also, “feature visualization” was a broad name for what I implemented: the script currently shows **activation maps for a supplied image**.

## Why that layer?

In your APViT, the processing sequence is approximately:

`CNN extractor → 1×1 projection → patch selection → transformer blocks → classification`

`vit.projs.0` is that projection. It mixes the CNN channels into the transformer’s embedding dimensions while preserving the spatial grid. I selected it because it:

- Shows the representation entering the transformer.
- Preserves spatial locations, making channel maps straightforward to display.
- Occurs before pooling removes patches.

It does **not** show features learned by the subsequent transformer blocks. For that, we would need to capture their token representations and map retained tokens back to their original spatial positions.

## Features versus attention

| Visualization | What it measures | Question it helps answer |
|---|---|---|
| Individual feature channel | Activation of one representation dimension at each location | “Where does this channel respond for this image?” |
| Mean absolute activation | Magnitude averaged across channels | “Where is this representation strongly activated?” |
| Transformer attention | Weights used to combine information from different tokens | “Which tokens exchange information in this head and layer?” |
| Class-specific attribution | Contribution or sensitivity relative to a selected output | “Which regions support this prediction?” |

A strong activation does not necessarily mean strong support for the predicted expression. Likewise, a large attention weight alone does not establish a token’s contribution to the final prediction. Your repository’s Chefer method goes beyond raw attention by incorporating gradients and relevance propagation. [Chefer et al., CVPR 2021](https://arxiv.org/abs/2012.09838)

There is an especially relevant detail in **your APViT implementation**: with `SUM_ABS_1` and attention computed **after** projection, patch selection uses:

```text
S(h, w) = sum over channels c of |F_c(h, w)|
```

Our overlay uses the **mean** absolute activation instead. These differ only by the constant number of channels, so after normalization they produce the same spatial map. Under that configuration, **our aggregate feature overlay is effectively APViT’s patch-selection attention map**, although the individual channel plots provide additional information. This is distinct from transformer self-attention. APViT explicitly distinguishes patch pooling on CNN features from token pooling within the transformer. [Xue et al., APViT](https://arxiv.org/abs/2212.05463)

## Which method does the literature support?

The method should follow the question you want to answer:

- **“What visual patterns does a channel encode?”** Use highly activating examples from a dataset, optionally combined with activation maximization—optimizing an input to activate that channel. Olah et al.’s *Feature Visualization* is a useful reference. A heatmap from one face alone is insufficient to establish that a channel represents “eyes” or “mouths.” [Olah et al., 2017](https://distill.pub/2017/feature-visualization/)
- **“Where are intermediate features responding?”** Inspect activations across several stages. Zeiler and Fergus provide a foundational reference, although their method projects activations back into image space using a deconvolutional network; our script does not implement that method. [Zeiler & Fergus, ECCV 2014](https://arxiv.org/abs/1311.2901)
- **“Which regions support this expression prediction?”** Use a class-specific method such as Grad-CAM on a spatial layer, or the Chefer transformer attribution already available in this repository. These address prediction explanations more directly than activation magnitude. [Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391)

For comparing your blur-trained models, my recommendation is to inspect corresponding layers before projection, after projection, and within the transformer. Keep channel selection and display scales consistent across conditions; the current script selects channels independently and scales each channel separately, which is useful for exploration but can obscure quantitative differences. Also, matching channel numbers across independently trained models does not guarantee matching semantic features.
