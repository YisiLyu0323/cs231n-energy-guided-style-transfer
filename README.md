# Reference-Guided Artistic Style Transfer with Energy-Guided Diffusion

This is my CS231N final project implementation for **reference-guided artistic style transfer**. The goal is simple to describe but hard to do well: given a content image and a reference artwork, generate an output that keeps the structure of the content image while borrowing the reference image's texture, color, and visual style.

The project starts from a strong baseline, **Stable Diffusion v1.5 image-to-image generation with IP-Adapter reference conditioning**, and adds a training-free guidance method during DDIM sampling. Instead of fine-tuning the diffusion model, I keep all pretrained models frozen and guide the latent trajectory with perceptual losses from VGG and CLIP.

In the final evaluation, this method improved content preservation and style alignment compared with the IP-Adapter baseline. LPIPS content distance improved from **0.4517 to 0.2573**, and CLIP style similarity improved by about **5.5%** on the evaluated sample set.

## Why I Built This

I wanted this project to sit at the intersection of software engineering, computer vision, and data science: not only "run a model," but design a controlled experiment, implement the sampling logic carefully, and make the tradeoff between style strength and content fidelity measurable.

That is also why the repo includes the experiment runner, pair preparation script, ablation settings, metric evaluation, and a lightweight sanity check. The interesting part is not just the final images; it is the system around the method that makes the comparison fair and reproducible.

## What The Method Does

At selected denoising steps, the sampler:

1. Decodes the current predicted clean latent into image space.
2. Scores the image with a frozen perceptual energy objective.
3. Backpropagates the energy gradient to the latent.
4. Applies a normalized latent update before the next DDIM step.

The energy objective combines:

- **VGG Gram style loss** for brushstroke, texture, and low-level style statistics.
- **VGG content loss** to preserve the content image's higher-level structure.
- **CLIP style loss** for semantic visual similarity to the reference artwork.
- **RGB color statistics loss** for a lightweight palette-matching signal.

This gives a direct style/content control knob without paired training data, model fine-tuning, or updating any pretrained weights.

## Repository Structure

```text
.
├── src/
│   ├── energy_guided_style_diffusion.py   # Core diffusion sampler and energy guidance
│   ├── run_method2_experiments.py         # Baseline/guided ablation runner
│   ├── evaluate_style_transfer.py         # LPIPS, CLIP, and VGG metrics
│   ├── prepare_pairs.py                   # Build content/style pair CSVs
│   ├── summarize_metrics.py               # Aggregate experiment results
│   └── verify_guidance_improves.py        # Lightweight sanity check
├── examples/
│   ├── content_images/README.md
│   ├── style_images/README.md
│   └── pairs_template.csv
├── docs/
│   ├── methodology.md
│   └── recruiter_overview.md
├── tests/
│   └── test_summarize_metrics.py
├── method2_colab_runner.ipynb
└── requirements.txt
```

Generated images, large output batches, model checkpoints, datasets, and local cache folders are intentionally not committed. The repo is meant to show the implementation and make the experiment reproducible without publishing heavy or licensed artifacts.

## Quick Start

This project is easiest to run on a GPU environment such as Google Colab or a CUDA workstation.

```bash
git clone https://github.com/YisiLyu0323/cs231n-energy-guided-style-transfer.git
cd cs231n-energy-guided-style-transfer
python -m pip install -r requirements.txt
```

Prepare a CSV with one content image and one style image per row:

```csv
content_path,style_path
/path/to/content_0.jpg,/path/to/style_0.jpg
/path/to/content_1.jpg,/path/to/style_1.jpg
```

Or generate the CSV from two folders:

```bash
python src/prepare_pairs.py \
  --content_dir examples/content_images \
  --style_dir examples/style_images \
  --output_csv examples/pairs_auto.csv \
  --max_pairs 10
```

## Run The Main Experiment

The default comparison keeps the baseline and guided runs on the same image-to-image strength, IP-Adapter scale, number of DDIM steps, prompt, and seed. This matters because otherwise the improvement could come from stronger conditioning rather than the proposed guidance method.

```bash
python src/run_method2_experiments.py \
  --pairs_csv examples/pairs_auto.csv \
  --output_dir method2_outputs \
  --max_pairs 10 \
  --steps 30 \
  --variants all \
  --baseline_strength 0.55 \
  --baseline_ip_adapter_scale 0.6 \
  --model_id runwayml/stable-diffusion-v1-5 \
  --ip_adapter_cache_dir /path/to/hf_cache/hub \
  --prompt "" \
  --seed 0
```

For each content/style pair, the runner saves:

- `content.png`
- `style.png`
- `baseline.png`
- guided outputs for `gram`, `clip`, and/or `combined`
- `comparison_grid.png`
- per-step guidance logs
- `method2_metrics.csv`

Summarize the metrics:

```bash
python src/summarize_metrics.py \
  --metrics_csv method2_outputs/method2_metrics.csv
```

Run the lightweight local checks:

```bash
python -m py_compile src/*.py
python -m pytest tests
```

## Metrics

The project uses multiple metrics because style transfer has a real tradeoff: a model can look more artistic while damaging content structure, or preserve structure while barely transferring the style.

- **LPIPS content distance:** lower is better for content preservation.
- **CLIP content similarity:** higher is better for semantic content preservation.
- **CLIP style similarity:** higher is better for reference-style alignment.
- **VGG content distance:** lower is better for perceptual structure preservation.
- **VGG style distance:** lower is better for Gram-statistic style matching.

## Engineering Notes

The implementation is intentionally modular:

- The diffusion wrapper owns model loading, latent preparation, DDIM stepping, IP-Adapter conditioning, and latent decoding.
- The energy module owns VGG/CLIP feature extraction and the perceptual objective.
- The experiment runner owns ablation configuration, fairness checks, output logging, and metrics.
- The evaluation script separates quantitative reporting from generation so outputs can be re-scored later.

This structure makes it easier to debug the sampling loop, run controlled ablations, and extend the method with new energy terms without changing the experiment harness.

## Limitations

Energy guidance is sensitive to weights and step size. Strong style guidance can improve painterly texture but distort object layout, while stronger content guidance preserves geometry but may keep the image too close to the baseline. I treated this as an experimental design issue rather than hiding it: the repo exposes Gram-only, CLIP-only, and combined variants so the tradeoff can be measured directly.

## Background

This work was completed for **CS231N: Deep Learning for Computer Vision** at Stanford. It also builds on the broader foundation from my Stanford MS Data Science coursework in machine learning, statistical learning, NLP, deep reinforcement learning, randomized algorithms, causal inference, cloud computing, and software engineering.
