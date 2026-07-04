# Milestone 3 Notes: Proposed Method 2

## Slide Title

Proposed Method 2: Energy-Guided Reference Style Diffusion

## Short Slide Text

- Start from our SD v1.5 img2img + IP-Adapter baseline.
- Add training-free feature guidance during sampling.
- Style energy: VGG Gram statistics + CLIP image similarity to the WikiArt reference.
- Content energy: VGG perceptual distance to the original content image.
- Compare IP-Adapter only vs. Gram guidance vs. CLIP guidance vs. combined guidance.

## Speaker Notes

For my part, I focused on a training-free extension of the baseline rather than fine-tuning the whole diffusion model. The baseline already uses the reference painting through IP-Adapter, which is a good starting point, but from the current results it can still drift semantically or dilute the reference style. My method keeps the same pipeline and adds an explicit energy objective during sampling.

At each selected denoising step, I decode the predicted clean latent and evaluate it with frozen VGG and CLIP features. The VGG Gram loss pushes the output toward the reference painting's texture and color statistics, the CLIP style term encourages higher-level visual similarity to the style image, and the VGG content term keeps the generated image close to the original content structure. I then take the gradient of this loss with respect to the latent and use it as guidance before the next scheduler step.

This setup gives us a clear ablation study for Milestone 3. The baseline is IP-Adapter only. Then I test Gram guidance only, CLIP guidance only, and the combined objective. The quantitative metrics follow the same logic as our project evaluation: LPIPS and VGG content distance for content preservation, and CLIP/VGG style similarity for style alignment.

## How to Present the Results

After running `run_method2_experiments.py`, use:

- one comparison grid with `Content | Style | IP-Adapter | +Gram | +CLIP | +Combined`;
- one metric table from `method2_summary.csv`;
- one short analysis paragraph.

Suggested analysis wording after filling in the numbers:

> The preliminary results show the expected tradeoff. Compared with the IP-Adapter baseline, Gram guidance should improve low-level style transfer because it directly matches VGG feature correlations, but it can also increase content distance when the weight is too high. CLIP guidance is usually less texture-specific, but it gives a more semantic style signal. The combined model is the most useful setting to tune because it exposes the content-style balance directly through the guidance weights.

## Current Baseline Context

The current Milestone 3 draft reports the baseline over the first generated set as:

- LPIPS content distance: mean `0.4517`, std `0.0789`
- CLIP content similarity: mean `0.5144`, std `0.0908`
- CLIP style similarity: mean `0.7682`, std `0.0925`

Method 2 should be reported in the same table format so the comparison looks continuous with the current slides.

## Limitations and Next Steps

The main limitation is that energy guidance introduces weights that need tuning. If the style terms are too strong, the output can become more painterly but less faithful to the content image. If the content term is too strong, the output remains stable but may look too close to the baseline. For the next stage, I would tune these weights on a fixed validation subset, keep the best combined setting, and then run the full evaluation on the larger set used for the final report, including ArtFID if we have enough generated samples.
