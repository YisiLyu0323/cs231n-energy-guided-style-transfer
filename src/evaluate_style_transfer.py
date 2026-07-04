"""Metrics for reference-guided artistic style transfer results."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from energy_guided_style_diffusion import (
    CLIPImageEncoder,
    VGGFeatureExtractor,
    gram_matrix,
    image_to_tensor,
)


class StyleTransferEvaluator:
    """Reports the same quantities used in the Milestone 3 slides."""

    def __init__(self, device: Optional[str] = None, image_size: int = 512):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.vgg = VGGFeatureExtractor(self.device)
        self.clip_model = None
        self.clip_preprocess = None
        self.clip_fallback = None
        self._load_openai_clip()
        self.lpips = self._load_lpips()
        self.lpips_preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def evaluate(self, content: Image.Image, style: Image.Image, output: Image.Image) -> Dict[str, float]:
        content_t = image_to_tensor(content, self.image_size, self.device)
        style_t = image_to_tensor(style, self.image_size, self.device)
        output_t = image_to_tensor(output, self.image_size, self.device)

        with torch.no_grad():
            content_feat = self.vgg(content_t)
            style_feat = self.vgg(style_t)
            output_feat = self.vgg(output_t)

            vgg_content = 0.0
            for name in ("relu3_3", "relu4_3"):
                vgg_content += F.mse_loss(output_feat[name], content_feat[name]).item()

            vgg_style = 0.0
            for name in style_feat:
                vgg_style += F.mse_loss(gram_matrix(output_feat[name]), gram_matrix(style_feat[name])).item()

            content_clip = self.compute_clip_similarity(content, output)
            style_clip = self.compute_clip_similarity(style, output)

        lpips_content = float("nan")
        if self.lpips is not None:
            with torch.no_grad():
                content_lpips = self.lpips_preprocess(content).unsqueeze(0).to(self.device) * 2 - 1
                output_lpips = self.lpips_preprocess(output).unsqueeze(0).to(self.device) * 2 - 1
                lpips_content = self.lpips(output_lpips, content_lpips).mean().item()

        return {
            "lpips_content_distance": lpips_content,
            "clip_content_similarity": content_clip,
            "clip_style_similarity": style_clip,
            "vgg_content_distance": vgg_content,
            "vgg_style_distance": vgg_style,
        }

    def _load_lpips(self):
        try:
            import lpips

            model = lpips.LPIPS(net="alex").to(self.device).eval()
            for param in model.parameters():
                param.requires_grad_(False)
            return model
        except Exception:
            return None

    def _load_openai_clip(self) -> None:
        try:
            import clip

            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=str(self.device))
            self.clip_model.eval()
        except Exception:
            self.clip_fallback = CLIPImageEncoder(self.device)

    def compute_clip_similarity(self, image_a: Image.Image, image_b: Image.Image) -> float:
        if self.clip_model is not None and self.clip_preprocess is not None:
            tensor_a = self.clip_preprocess(image_a).unsqueeze(0).to(self.device)
            tensor_b = self.clip_preprocess(image_b).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat_a = self.clip_model.encode_image(tensor_a)
                feat_b = self.clip_model.encode_image(tensor_b)
                feat_a = feat_a / feat_a.norm(dim=-1, keepdim=True)
                feat_b = feat_b / feat_b.norm(dim=-1, keepdim=True)
                return (feat_a @ feat_b.T).item()

        tensor_a = image_to_tensor(image_a, self.image_size, self.device)
        tensor_b = image_to_tensor(image_b, self.image_size, self.device)
        with torch.no_grad():
            return F.cosine_similarity(self.clip_fallback(tensor_a), self.clip_fallback(tensor_b)).mean().item()
