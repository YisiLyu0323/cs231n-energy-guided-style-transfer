"""Run Method 2 ablations on a folder of content/style image pairs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from energy_guided_style_diffusion import (
    EnergyGuidedStyleDiffusion,
    GenerationConfig,
    GuidanceConfig,
    load_image,
    make_comparison_grid,
    save_image,
)
from evaluate_style_transfer import StyleTransferEvaluator


# Weights are relative importance within the normalized-gradient update.
# step_size controls how far the latent moves (fraction of sigma-scaled displacement).
VARIANTS: Dict[str, GuidanceConfig] = {
    "gram": GuidanceConfig(
        gram_weight=1.0,
        content_weight=0.05,
        clip_weight=0.0,
        color_weight=0.4,
        adain_weight=0.0,
        step_size=0.06,
        guidance_steps=3,
        guidance_interval=1,
        start_fraction=0.2,
        end_fraction=0.95,
        final_refine_steps=15,
        final_refine_lr=0.03,
        image_polish_steps=0,
        use_color_transfer_post=False,
    ),
    "clip": GuidanceConfig(
        gram_weight=0.0,
        content_weight=0.05,
        clip_weight=1.0,
        clip_content_weight=0.0,
        color_weight=0.3,
        adain_weight=0.0,
        step_size=0.05,
        guidance_steps=3,
        guidance_interval=1,
        start_fraction=0.2,
        end_fraction=0.95,
        final_refine_steps=12,
        final_refine_lr=0.025,
        image_polish_steps=0,
        use_color_transfer_post=False,
    ),
    "combined": GuidanceConfig(
        gram_weight=0.6,
        content_weight=0.05,
        clip_weight=0.4,
        clip_content_weight=0.0,
        color_weight=0.3,
        adain_weight=0.0,
        step_size=0.07,
        guidance_steps=3,
        guidance_interval=1,
        start_fraction=0.2,
        end_fraction=0.95,
        final_refine_steps=20,
        final_refine_lr=0.03,
        image_polish_steps=0,
        use_color_transfer_post=False,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Energy-guided style diffusion ablations.")
    parser.add_argument("--pairs_csv", required=True)
    parser.add_argument("--output_dir", default="outputs_method2")
    parser.add_argument("--max_pairs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--baseline_strength", type=float, default=0.55)
    parser.add_argument(
        "--guided_strength",
        type=float,
        default=None,
        help="Img2img strength for guided runs. Defaults to --baseline_strength for a fair comparison.",
    )
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--baseline_ip_adapter_scale", type=float, default=0.6)
    parser.add_argument(
        "--guided_ip_adapter_scale",
        type=float,
        default=None,
        help="IP-Adapter scale for guided runs. Defaults to --baseline_ip_adapter_scale.",
    )
    parser.add_argument("--model_id", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--ip_adapter_cache_dir", default="/content/drive/MyDrive/hf_cache/hub")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--variants", default="combined")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def read_pairs(path: str, max_pairs: int) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in pairs_csv: {path}")
    required = {"content_path", "style_path"}
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"pairs_csv is missing columns: {sorted(missing)}")
    selected = rows[:max_pairs]
    missing_files = []
    for row in selected:
        for key in ("content_path", "style_path"):
            if not Path(row[key]).exists():
                missing_files.append(row[key])
    if missing_files:
        preview = "\n".join(missing_files[:6])
        raise FileNotFoundError(
            "Some image paths in pairs_csv do not exist.\nMissing examples:\n"
            f"{preview}"
        )
    return selected


def resolve_guided_settings(args: argparse.Namespace) -> tuple[float, float]:
    guided_strength = args.baseline_strength if args.guided_strength is None else args.guided_strength
    guided_ip_scale = (
        args.baseline_ip_adapter_scale
        if args.guided_ip_adapter_scale is None
        else args.guided_ip_adapter_scale
    )
    return guided_strength, guided_ip_scale


def print_comparison_settings(args: argparse.Namespace, guided_strength: float, guided_ip_scale: float) -> None:
    print("Comparison settings:")
    print(f"  baseline: strength={args.baseline_strength}, ip_adapter_scale={args.baseline_ip_adapter_scale}")
    print(f"  guided:   strength={guided_strength}, ip_adapter_scale={guided_ip_scale}")
    print(f"  shared:   steps={args.steps}, guidance_scale={args.guidance_scale}, seed={args.seed}")
    if guided_strength != args.baseline_strength:
        print(
            "  WARNING: guided strength differs from baseline. "
            "Improvements may come from stronger img2img, not energy guidance alone."
        )
    if guided_ip_scale != args.baseline_ip_adapter_scale:
        print(
            "  WARNING: guided IP-Adapter scale differs from baseline. "
            "Improvements may come from stronger style conditioning, not energy guidance alone."
        )


def main() -> None:
    args = parse_args()
    guided_strength, guided_ip_scale = resolve_guided_settings(args)
    print_comparison_settings(args, guided_strength, guided_ip_scale)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gen_config = GenerationConfig(
        model_id=args.model_id,
        ip_adapter_cache_dir=args.ip_adapter_cache_dir or None,
        prompt=args.prompt,
        num_inference_steps=args.steps,
        strength=args.baseline_strength,
        guidance_scale=args.guidance_scale,
        ip_adapter_scale=args.baseline_ip_adapter_scale,
        seed=args.seed,
        image_size=args.image_size,
    )
    model = EnergyGuidedStyleDiffusion(gen_config, device=args.device)
    evaluator = StyleTransferEvaluator(device=str(model.device), image_size=args.image_size)
    variant_names = list(VARIANTS) if args.variants == "all" else [
        name.strip() for name in args.variants.split(",") if name.strip()
    ]
    unknown = [name for name in variant_names if name not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Expected one of {sorted(VARIANTS)} or all.")

    metric_rows: List[Dict[str, float | str]] = []
    for pair_idx, pair in enumerate(read_pairs(args.pairs_csv, args.max_pairs)):
        content = load_image(pair["content_path"], args.image_size)
        style = load_image(pair["style_path"], args.image_size)
        pair_dir = output_dir / f"pair_{pair_idx:03d}"
        pair_dir.mkdir(parents=True, exist_ok=True)

        save_image(content, pair_dir / "content.png")
        save_image(style, pair_dir / "style.png")

        model.set_ip_adapter_scale(args.baseline_ip_adapter_scale)
        gen_config.strength = args.baseline_strength
        outputs = {"baseline": model.generate_baseline(content, style)}
        save_image(outputs["baseline"], pair_dir / "baseline.png")

        model.set_ip_adapter_scale(guided_ip_scale)
        for name in variant_names:
            guidance = VARIANTS[name]
            image, logs = model.generate_guided(
                content, style, guidance, strength=guided_strength
            )
            outputs[name] = image
            save_image(image, pair_dir / f"{name}.png")
            with open(pair_dir / f"{name}_guidance_log.json", "w") as f:
                json.dump(logs, f, indent=2)

        grid_images = [content, style, outputs["baseline"]] + [outputs[name] for name in variant_names]
        grid_labels = ["Content", "Style", "IP-Adapter"] + [f"+{name.title()}" for name in variant_names]
        diff_indices = (2, len(grid_images) - 1) if variant_names else None
        save_image(
            make_comparison_grid(grid_images, grid_labels, diff_indices=diff_indices),
            pair_dir / "comparison_grid.png",
        )

        for variant, image in outputs.items():
            metrics = evaluator.evaluate(content, style, image)
            metric_rows.append({"pair_id": pair_idx, "variant": variant, **metrics})
            print(pair_idx, variant, metrics)

    metrics_path = output_dir / "method2_metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        fieldnames = list(metric_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
