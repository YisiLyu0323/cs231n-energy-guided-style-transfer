"""Energy-guided reference style diffusion for CS231N Milestone 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torchvision import models
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import pil_to_tensor, resize
from tqdm.auto import tqdm


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
# Earlier VGG layers capture fine texture and brushstroke statistics more strongly.
GRAM_LAYER_WEIGHTS = {"relu1_2": 1.5, "relu2_2": 1.5, "relu3_3": 1.0, "relu4_3": 0.5}
CONTENT_LAYER_WEIGHTS = {"relu4_3": 1.0, "relu3_3": 0.35}


@dataclass
class GuidanceConfig:
    gram_weight: float = 0.6
    content_weight: float = 0.05
    clip_weight: float = 0.3
    clip_content_weight: float = 0.0
    color_weight: float = 0.3
    adain_weight: float = 0.0
    step_size: float = 0.04
    guidance_steps: int = 3
    guidance_interval: int = 1
    start_fraction: float = 0.2
    end_fraction: float = 0.95
    final_refine_steps: int = 12
    final_refine_lr: float = 0.03
    image_polish_steps: int = 0
    image_polish_lr: float = 0.008
    use_color_transfer_post: bool = False
    color_transfer_strength: float = 0.5


@dataclass
class GenerationConfig:
    model_id: str = "runwayml/stable-diffusion-v1-5"
    ip_adapter_id: str = "h94/IP-Adapter"
    ip_adapter_subfolder: str = "models"
    ip_adapter_weight: str = "ip-adapter_sd15.bin"
    ip_adapter_cache_dir: Optional[str] = "/content/drive/MyDrive/hf_cache/hub"
    prompt: str = ""
    negative_prompt: str = ""
    strength: float = 0.55
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    ip_adapter_scale: float = 0.6
    image_size: int = 512
    seed: int = 0
    torch_dtype: torch.dtype = torch.float16


def load_image(path: str | Path, size: Optional[int] = None) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return image


def save_image(image: Image.Image, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def image_to_tensor(image: Image.Image, size: int, device: torch.device) -> Tensor:
    tensor = pil_to_tensor(image).float().unsqueeze(0) / 255.0
    tensor = resize(tensor, [size, size], interpolation=InterpolationMode.BICUBIC, antialias=True)
    return tensor.to(device)


def normalize_batch(images: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    mean = mean.to(device=images.device, dtype=images.dtype)
    std = std.to(device=images.device, dtype=images.dtype)
    return (images - mean) / std


def gram_matrix(features: Tensor) -> Tensor:
    b, c, h, w = features.shape
    flat = features.view(b, c, h * w)
    return torch.bmm(flat, flat.transpose(1, 2)) / (c * h * w)


def adain_target(content_feat: Tensor, style_feat: Tensor) -> Tensor:
    content_mean = content_feat.mean(dim=(2, 3), keepdim=True)
    content_std = content_feat.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-5)
    style_mean = style_feat.mean(dim=(2, 3), keepdim=True)
    style_std = style_feat.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-5)
    normalized = (content_feat - content_mean) / content_std
    return normalized * style_std + style_mean


def apply_color_transfer(output: Image.Image, style: Image.Image, strength: float) -> Image.Image:
    """Match RGB mean/std to the style image for a visible palette shift."""
    if strength <= 0:
        return output
    out = np.asarray(output.convert("RGB"), dtype=np.float32) / 255.0
    ref = np.asarray(style.convert("RGB").resize(output.size), dtype=np.float32) / 255.0
    out_mean = out.mean(axis=(0, 1), keepdims=True)
    out_std = out.std(axis=(0, 1), keepdims=True).clip(1e-4)
    ref_mean = ref.mean(axis=(0, 1), keepdims=True)
    ref_std = ref.std(axis=(0, 1), keepdims=True).clip(1e-4)
    matched = (out - out_mean) / out_std * ref_std + ref_mean
    blended = np.clip(strength * matched + (1.0 - strength) * out, 0.0, 1.0)
    return Image.fromarray((blended * 255.0).round().astype(np.uint8))


class VGGFeatureExtractor(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1
        self.features = models.vgg16(weights=weights).features[:24].to(device).eval()
        for param in self.features.parameters():
            param.requires_grad_(False)
        self.layer_ids = {3: "relu1_2", 8: "relu2_2", 15: "relu3_3", 22: "relu4_3"}

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        x = normalize_batch(images, IMAGENET_MEAN, IMAGENET_STD)
        outputs: Dict[str, Tensor] = {}
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self.layer_ids:
                outputs[self.layer_ids[idx]] = x
        return outputs


class CLIPImageEncoder(nn.Module):
    def __init__(self, device: torch.device, model_id: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        from transformers import CLIPModel

        model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.model = model.vision_model
        self.projection = model.visual_projection
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, images: Tensor) -> Tensor:
        x = F.interpolate(images, size=(224, 224), mode="bicubic", align_corners=False)
        x = normalize_batch(x.clamp(0, 1), CLIP_MEAN, CLIP_STD)
        pooled = self.model(pixel_values=x).pooler_output
        return F.normalize(self.projection(pooled), dim=-1)


class StyleEnergy(nn.Module):
    def __init__(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        image_size: int,
        device: torch.device,
        use_clip: bool = True,
    ):
        super().__init__()
        self.vgg = VGGFeatureExtractor(device)
        self.clip_encoder = CLIPImageEncoder(device) if use_clip else None

        content = image_to_tensor(content_image, image_size, device)
        style = image_to_tensor(style_image, image_size, device)
        with torch.no_grad():
            self.content_targets = self.vgg(content)
            style_features = self.vgg(style)
            self.style_features = style_features
            self.style_targets = {name: gram_matrix(feat) for name, feat in style_features.items()}
            self.style_color_mean = style.mean(dim=(2, 3))
            self.style_color_std = style.std(dim=(2, 3), unbiased=False).clamp_min(1e-4)
            if self.clip_encoder is not None:
                self.clip_style_target = self.clip_encoder(style)
                self.clip_content_target = self.clip_encoder(content)
            else:
                self.clip_style_target = None
                self.clip_content_target = None

    def forward(self, image: Tensor, config: GuidanceConfig) -> Tuple[Tensor, Dict[str, float]]:
        features = self.vgg(image)
        gram_loss = image.new_tensor(0.0)
        for name, feat in features.items():
            weight = GRAM_LAYER_WEIGHTS.get(name, 1.0)
            gram_loss = gram_loss + weight * F.mse_loss(gram_matrix(feat), self.style_targets[name])

        content_loss = image.new_tensor(0.0)
        for name, weight in CONTENT_LAYER_WEIGHTS.items():
            content_loss = content_loss + weight * F.mse_loss(features[name], self.content_targets[name])
        color_loss = F.mse_loss(image.mean(dim=(2, 3)), self.style_color_mean)
        color_loss = color_loss + F.mse_loss(image.std(dim=(2, 3), unbiased=False), self.style_color_std)

        adain_loss = image.new_tensor(0.0)
        if config.adain_weight > 0:
            for name in ("relu3_3", "relu4_3"):
                target = adain_target(self.content_targets[name], self.style_features[name])
                adain_loss = adain_loss + F.mse_loss(features[name], target)

        clip_loss = image.new_tensor(0.0)
        clip_content_loss = image.new_tensor(0.0)
        if self.clip_encoder is not None and self.clip_style_target is not None:
            clip_embed = self.clip_encoder(image)
            clip_loss = 1.0 - F.cosine_similarity(clip_embed, self.clip_style_target).mean()
            if self.clip_content_target is not None and config.clip_content_weight > 0:
                clip_content_loss = 1.0 - F.cosine_similarity(clip_embed, self.clip_content_target).mean()

        total = (
            config.gram_weight * gram_loss
            + config.content_weight * content_loss
            + config.color_weight * color_loss
            + config.adain_weight * adain_loss
            + config.clip_weight * clip_loss
            + config.clip_content_weight * clip_content_loss
        )
        parts = {
            "gram_loss": float(gram_loss.detach().cpu()),
            "content_loss": float(content_loss.detach().cpu()),
            "color_loss": float(color_loss.detach().cpu()),
            "adain_loss": float(adain_loss.detach().cpu()),
            "clip_loss": float(clip_loss.detach().cpu()),
            "clip_content_loss": float(clip_content_loss.detach().cpu()),
            "total_loss": float(total.detach().cpu()),
        }
        return total, parts


class EnergyGuidedStyleDiffusion:
    def __init__(self, config: GenerationConfig, device: Optional[str] = None):
        from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = config.torch_dtype if self.device.type == "cuda" else torch.float32

        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            config.model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        ip_adapter_kwargs = {}
        if config.ip_adapter_cache_dir:
            ip_adapter_kwargs["cache_dir"] = config.ip_adapter_cache_dir
        self.pipe.load_ip_adapter(
            config.ip_adapter_id,
            subfolder=config.ip_adapter_subfolder,
            weight_name=config.ip_adapter_weight,
            **ip_adapter_kwargs,
        )
        self.pipe.set_ip_adapter_scale(config.ip_adapter_scale)
        self.pipe.set_progress_bar_config(disable=True)
        for module in (self.pipe.vae, self.pipe.unet, self.pipe.text_encoder, self.pipe.image_encoder):
            if module is not None:
                module.requires_grad_(False)

    def set_ip_adapter_scale(self, scale: float) -> None:
        self.pipe.set_ip_adapter_scale(scale)

    @torch.no_grad()
    def generate_baseline(self, content_image: Image.Image, style_image: Image.Image) -> Image.Image:
        generator = torch.Generator(device=self.device).manual_seed(self.config.seed)
        output = self.pipe(
            prompt=self.config.prompt,
            negative_prompt=self.config.negative_prompt,
            image=content_image.resize((self.config.image_size, self.config.image_size)),
            ip_adapter_image=style_image.resize((self.config.image_size, self.config.image_size)),
            strength=self.config.strength,
            guidance_scale=self.config.guidance_scale,
            num_inference_steps=self.config.num_inference_steps,
            generator=generator,
        )
        return output.images[0]

    def generate_guided(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        guidance: GuidanceConfig,
        strength: Optional[float] = None,
    ) -> Tuple[Image.Image, List[Dict[str, float]]]:
        generator = torch.Generator(device=self.device).manual_seed(self.config.seed)
        pipe = self.pipe
        do_cfg = self.config.guidance_scale > 1.0
        logs: List[Dict[str, float]] = []
        sample_strength = self.config.strength if strength is None else strength

        prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
            self.config.prompt,
            self.device,
            1,
            do_cfg,
            negative_prompt=self.config.negative_prompt,
        )
        encoder_hidden_states = (
            torch.cat([negative_prompt_embeds, prompt_embeds]) if do_cfg else prompt_embeds
        )
        ip_adapter_embeds = pipe.prepare_ip_adapter_image_embeds(
            ip_adapter_image=style_image.resize((self.config.image_size, self.config.image_size)),
            ip_adapter_image_embeds=None,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=do_cfg,
        )
        added_cond_kwargs = {"image_embeds": ip_adapter_embeds}

        latents, timesteps = self._prepare_img2img_latents(content_image, generator, sample_strength)
        energy = StyleEnergy(
            content_image=content_image,
            style_image=style_image,
            image_size=self.config.image_size,
            device=self.device,
            use_clip=guidance.clip_weight > 0,
        )

        start_idx = int(len(timesteps) * guidance.start_fraction)
        end_idx = int(len(timesteps) * guidance.end_fraction)
        for i, t in enumerate(tqdm(timesteps, desc="energy-guided sampling")):
            with torch.no_grad():
                noise_pred = self._predict_noise(latents, t, encoder_hidden_states, added_cond_kwargs, do_cfg)

            should_guide = (
                start_idx <= i <= end_idx
                and guidance.guidance_interval > 0
                and i % guidance.guidance_interval == 0
                and (
                    guidance.gram_weight
                    + guidance.content_weight
                    + guidance.clip_weight
                    + guidance.clip_content_weight
                    + guidance.color_weight
                    + guidance.adain_weight
                )
                > 0
            )
            if should_guide:
                latents, step_log = self._apply_energy_guidance(latents, noise_pred, t, energy, guidance)
                step_log["step"] = float(i)
                logs.append(step_log)

            with torch.no_grad():
                latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample.detach()

        if guidance.final_refine_steps > 0:
            latents, refine_log = self._refine_latents(latents, energy, guidance)
            refine_log["step"] = float(len(timesteps))
            logs.append(refine_log)

        with torch.no_grad():
            image = self._decode_latents(latents).clamp(0, 1)
        if guidance.image_polish_steps > 0:
            image, polish_log = self._polish_image(image, energy, guidance)
            polish_log["step"] = float(len(timesteps) + 1)
            logs.append(polish_log)

        result = self._tensor_to_pil(image)
        if guidance.use_color_transfer_post:
            result = apply_color_transfer(result, style_image, guidance.color_transfer_strength)
        return result, logs

    def _prepare_img2img_latents(
        self, content_image: Image.Image, generator: torch.Generator, strength: float
    ) -> Tuple[Tensor, Tensor]:
        from diffusers.utils.torch_utils import randn_tensor

        pipe = self.pipe
        dtype = next(pipe.unet.parameters()).dtype
        image = pipe.image_processor.preprocess(
            content_image.resize((self.config.image_size, self.config.image_size))
        ).to(device=self.device, dtype=dtype)
        init_latents = pipe.vae.encode(image).latent_dist.sample(generator)
        init_latents = init_latents * pipe.vae.config.scaling_factor

        pipe.scheduler.set_timesteps(self.config.num_inference_steps, device=self.device)
        init_timestep = min(int(self.config.num_inference_steps * strength), self.config.num_inference_steps)
        start_timestep = max(self.config.num_inference_steps - init_timestep, 0)
        timesteps = pipe.scheduler.timesteps[start_timestep:]
        noise = randn_tensor(init_latents.shape, generator=generator, device=self.device, dtype=dtype)
        latents = pipe.scheduler.add_noise(init_latents, noise, timesteps[:1])
        return latents, timesteps

    def _predict_noise(
        self,
        latents: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Tensor,
        added_cond_kwargs: Dict[str, Tensor],
        do_cfg: bool,
    ) -> Tensor:
        pipe = self.pipe
        latent_input = torch.cat([latents] * 2) if do_cfg else latents
        latent_input = pipe.scheduler.scale_model_input(latent_input, timestep)
        noise_pred = pipe.unet(
            latent_input,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs=added_cond_kwargs,
        ).sample
        if do_cfg:
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + self.config.guidance_scale * (noise_text - noise_uncond)
        return noise_pred

    def _scheduler_sigma(self, timestep: Tensor) -> float:
        try:
            idx = (self.pipe.scheduler.timesteps == timestep).nonzero(as_tuple=True)[0].item()
            return float(self.pipe.scheduler.sigmas[idx].detach().cpu())
        except Exception:
            # Fallback: approximate sigma from timestep value (0–1000 scale)
            t_frac = float(timestep.detach().cpu()) / 1000.0
            return float(t_frac ** 0.5)

    def _apply_energy_guidance(
        self,
        latents: Tensor,
        noise_pred: Tensor,
        timestep: Tensor,
        energy: StyleEnergy,
        guidance: GuidanceConfig,
    ) -> Tuple[Tensor, Dict[str, float]]:
        latents_work = latents.detach().float()
        sigma = max(self._scheduler_sigma(timestep), 0.05)
        parts: Dict[str, float] = {}
        grad = latents_work.new_zeros(latents_work.shape)

        for _ in range(guidance.guidance_steps):
            latents_for_grad = latents_work.detach().requires_grad_(True)
            # Cast noise_pred to float32 so scheduler arithmetic stays in float32,
            # giving a clean gradient path back through latents_for_grad.
            x0 = self.pipe.scheduler.step(noise_pred.detach().float(), timestep, latents_for_grad).pred_original_sample
            pred_image = self._decode_latents(x0).clamp(0, 1)
            loss, parts = energy(pred_image, guidance)
            (grad,) = torch.autograd.grad(loss, latents_for_grad)
            grad = torch.nan_to_num(grad)
            # Normalize gradient so step_size has a consistent, interpretable scale
            grad_normalized = grad / (grad.norm() + 1e-6)
            latents_work = (latents_for_grad - guidance.step_size * sigma * grad_normalized).detach()

        parts["grad_norm"] = float(grad.norm().detach().cpu())
        parts["sigma"] = sigma
        return latents_work.to(dtype=latents.dtype), parts

    def _refine_latents(
        self,
        latents: Tensor,
        energy: StyleEnergy,
        guidance: GuidanceConfig,
    ) -> Tuple[Tensor, Dict[str, float]]:
        latents_work = latents.detach().float().requires_grad_(True)
        parts: Dict[str, float] = {}
        prev_loss = float("inf")
        for _ in range(guidance.final_refine_steps):
            pred_image = self._decode_latents(latents_work).clamp(0, 1)
            loss, parts = energy(pred_image, guidance)
            if float(loss.detach().cpu()) > prev_loss * 2.0:
                break
            prev_loss = float(loss.detach().cpu())
            (grad,) = torch.autograd.grad(loss, latents_work)
            grad = torch.nan_to_num(grad)
            grad_normalized = grad / (grad.norm() + 1e-6)
            latents_work = (latents_work - guidance.final_refine_lr * grad_normalized).detach().requires_grad_(True)
        return latents_work.to(dtype=latents.dtype), parts

    def _polish_image(
        self,
        image: Tensor,
        energy: StyleEnergy,
        guidance: GuidanceConfig,
    ) -> Tuple[Tensor, Dict[str, float]]:
        image_work = image.detach().float().requires_grad_(True)
        parts: Dict[str, float] = {}
        for _ in range(guidance.image_polish_steps):
            pred = image_work.clamp(0, 1)
            loss, parts = energy(pred, guidance)
            (grad,) = torch.autograd.grad(loss, image_work)
            grad = torch.nan_to_num(grad)
            grad_normalized = grad / (grad.norm() + 1e-6)
            image_work = (image_work - guidance.image_polish_lr * grad_normalized).clamp(0, 1)
            image_work = image_work.detach().requires_grad_(True)
        return image_work.detach(), parts

    def _decode_latents(self, latents: Tensor) -> Tensor:
        vae = self.pipe.vae
        vae_dtype = next(vae.parameters()).dtype
        latents = latents.to(vae_dtype) / vae.config.scaling_factor
        image = vae.decode(latents).sample
        return (image.float() / 2 + 0.5).clamp(0, 1)

    @staticmethod
    def _tensor_to_pil(image: Tensor) -> Image.Image:
        image = image.detach().cpu().permute(0, 2, 3, 1).float().numpy()[0]
        image = (image * 255).round().clip(0, 255).astype("uint8")
        return Image.fromarray(image)


def make_comparison_grid(
    images: Iterable[Image.Image],
    labels: Iterable[str],
    diff_indices: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    images = list(images)
    labels = list(labels)
    if diff_indices is not None:
        from PIL import ImageChops, ImageEnhance

        left, right = diff_indices
        diff = ImageChops.difference(images[left], images[right]).convert("RGB")
        diff = ImageEnhance.Contrast(diff).enhance(2.5)
        images = images + [diff]
        labels = labels + ["Diff"]

    width, height = images[0].size
    label_h = 32
    grid = Image.new("RGB", (width * len(images), height + label_h), "white")

    from PIL import ImageDraw

    draw = ImageDraw.Draw(grid)
    for i, (image, label) in enumerate(zip(images, labels)):
        grid.paste(image.resize((width, height)), (i * width, label_h))
        draw.text((i * width + 8, 8), label, fill=(0, 0, 0))
    return grid
