"""Sanity check: energy guidance should reduce style energy vs. a baseline-like image."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from energy_guided_style_diffusion import GuidanceConfig, StyleEnergy, gram_matrix, image_to_tensor


def make_test_image(base: torch.Tensor, noise_scale: float) -> Image.Image:
    noisy = (base + noise_scale * torch.randn_like(base)).clamp(0, 1)
    arr = (noisy[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(arr)


def polish_with_energy(
    image: torch.Tensor,
    energy: StyleEnergy,
    guidance: GuidanceConfig,
    steps: int,
    lr: float,
) -> torch.Tensor:
    work = image.detach().float().clone().requires_grad_(True)
    for _ in range(steps):
        loss, _ = energy(work.clamp(0, 1), guidance)
        (grad,) = torch.autograd.grad(loss, work)
        grad = torch.nan_to_num(grad)
        grad_normalized = grad / (grad.norm() + 1e-6)
        work = (work - lr * grad_normalized).clamp(0, 1).detach().requires_grad_(True)
    return work.detach()


def vgg_style_distance(energy: StyleEnergy, image: torch.Tensor) -> float:
    with torch.no_grad():
        features = energy.vgg(image)
        return float(
            sum(
                F.mse_loss(gram_matrix(features[name]), energy.style_targets[name])
                for name in energy.style_targets
            ).item()
        )


def vgg_content_distance(energy: StyleEnergy, image: torch.Tensor) -> float:
    with torch.no_grad():
        features = energy.vgg(image)
        return float(
            sum(
                F.mse_loss(features[name], energy.content_targets[name])
                for name in ("relu3_3", "relu4_3")
            ).item()
        )


def main() -> None:
    device = torch.device("cpu")
    size = 128
    guidance = GuidanceConfig(
        gram_weight=1.0,
        content_weight=0.05,
        clip_weight=0.0,
        clip_content_weight=0.0,
        color_weight=0.4,
        adain_weight=0.0,
        image_polish_steps=0,
        use_color_transfer_post=False,
    )

    torch.manual_seed(0)
    content_t = torch.rand(1, 3, size, size)
    style_t = torch.rand(1, 3, size, size)
    content = make_test_image(content_t, noise_scale=0.0)
    style = make_test_image(style_t, noise_scale=0.0)
    baseline_like = make_test_image(content_t, noise_scale=0.15)

    energy = StyleEnergy(content, style, size, device, use_clip=False)
    baseline_tensor = image_to_tensor(baseline_like, size, device)

    with torch.no_grad():
        base_loss, _ = energy(baseline_tensor, guidance)

    polished = polish_with_energy(baseline_tensor, energy, guidance, steps=20, lr=0.03)

    with torch.no_grad():
        guided_loss, _ = energy(polished, guidance)

    base_metrics = {
        "vgg_style_distance": vgg_style_distance(energy, baseline_tensor),
        "vgg_content_distance": vgg_content_distance(energy, baseline_tensor),
    }
    guided_metrics = {
        "vgg_style_distance": vgg_style_distance(energy, polished),
        "vgg_content_distance": vgg_content_distance(energy, polished),
    }

    print("=== Energy objective (lower is better) ===")
    print(f"baseline-like total_loss: {base_loss.item():.4f}")
    print(f"after polish total_loss:  {guided_loss.item():.4f}")
    print(f"delta total_loss:         {base_loss.item() - guided_loss.item():+.4f}")
    print()
    print("=== Style metrics (lower VGG style distance is better) ===")
    for key in ("vgg_style_distance", "vgg_content_distance"):
        before = base_metrics[key]
        after = guided_metrics[key]
        print(f"{key}: {before:.4f} -> {after:.4f} ({after - before:+.4f})")

    style_improved = guided_metrics["vgg_style_distance"] < base_metrics["vgg_style_distance"]
    energy_dropped = guided_loss.item() < base_loss.item()
    content_not_collapsed = guided_metrics["vgg_content_distance"] <= base_metrics["vgg_content_distance"] * 1.15

    if not energy_dropped:
        raise SystemExit("FAIL: energy did not decrease after guidance polish")
    if not style_improved:
        raise SystemExit("FAIL: style metrics did not improve")
    if not content_not_collapsed:
        raise SystemExit("FAIL: content similarity collapsed")

    print()
    print("PASS: guidance polish reduces energy and improves style metrics on a baseline-like image.")


if __name__ == "__main__":
    main()
