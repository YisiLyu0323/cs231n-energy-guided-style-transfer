# Methodology

## Problem

Reference-guided artistic style transfer asks for an output image that keeps the content layout of one image while adopting the visual style of another. In this project, the style reference comes from artwork-like images, where the signal can include color palette, texture, brushstroke statistics, composition, and higher-level semantic appearance.

The challenge is that "good style transfer" is not a single scalar objective. Pushing too hard toward the reference style can damage content structure; staying too close to the content image can make the output look like a weak edit. I designed Method 2 around that tradeoff.

## Baseline

The baseline is Stable Diffusion v1.5 image-to-image generation with IP-Adapter reference-image conditioning. This is a strong baseline because it already uses a reference image during generation, but it can still apply the reference style diffusely or weaken local structure depending on the pair.

## Proposed Method

Method 2 adds training-free energy guidance during sampling. At selected DDIM denoising steps, the sampler decodes the predicted clean latent into image space and evaluates it with frozen feature extractors:

- VGG Gram matrices measure low-level style statistics.
- VGG content features measure perceptual structure preservation.
- CLIP image embeddings measure higher-level visual similarity.
- RGB mean/std terms add a simple color-palette signal.

The total energy is differentiated with respect to the latent. The gradient is normalized and used to nudge the latent before the next scheduler step. All pretrained components stay frozen: Stable Diffusion, IP-Adapter, VAE, VGG, and CLIP.

## Ablations

The experiment runner supports three guided variants:

- `gram`: VGG Gram guidance with content and color regularization.
- `clip`: CLIP style guidance with content and color regularization.
- `combined`: both Gram and CLIP guidance with content and color regularization.

The baseline and guided variants reuse the same seed, image-to-image strength, IP-Adapter scale, prompt, and number of DDIM steps by default. The script prints a warning if guided settings differ from the baseline settings because that would make the comparison less clean.

## Evaluation

I report complementary metrics instead of relying on one score:

- LPIPS content distance for perceptual content preservation.
- CLIP content similarity for semantic content preservation.
- CLIP style similarity for semantic style alignment.
- VGG content distance for feature-space content preservation.
- VGG style distance for Gram-statistic style alignment.

The final project result showed a clear improvement over the IP-Adapter baseline: LPIPS content distance improved from 0.4517 to 0.2573, and CLIP style similarity improved by about 5.5% on the evaluated sample set.

## Design Tradeoffs

The method is deliberately training-free. That makes it practical for course-scale compute and easier to reproduce, but it also means the guidance weights matter. Stronger Gram guidance usually gives more texture but can pull on local structure. Stronger content guidance keeps layout stable but can limit style transfer. The best setting depends on the desired application, which is why the repo exposes the ablations directly.
