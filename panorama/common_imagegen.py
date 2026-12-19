"""Shared code for compositional panorama generation.

The model container, the sliding-window layout and the helpers below follow the
official CDGS image implementation (https://github.com/UtkarshMishra04/CDGS_imgvideo),
so that GSC and MaxCD are generated with the same Stable Diffusion 2.0 setup, window
layout and decoding.
"""

import json
import os

import torch
import torch.nn as nn
import torchvision.transforms as T
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer, logging

# suppress partial model loading warning (as in official code)
logging.set_verbosity_error()

# Stable Diffusion 2.0 base (512x512-native), the same checkpoint key as the official CDGS code.
SD20_MODEL_KEY = "Manojb/stable-diffusion-2-base"

# Default negative prompt of the official CDGS CLI.
DEFAULT_NEGATIVE = "a jittery unclear photo with random artifacts"


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_views_cdgs(panorama_height, panorama_width, image_height=64, image_width=64,
                   overlap_width=None):
    """Sliding-window layout in latent space (as in the official CDGS implementation).

    Default: 512-px windows (64 latent), 50% overlap (stride 256 px).
    Returns (views, covered_width_latent); each view is (h_start, h_end, w_start, w_end)
    in latent coordinates.
    """
    panorama_height /= 8
    panorama_width /= 8

    if overlap_width is None:
        overlap_width = image_width // 2

    assert panorama_height == image_height

    views = [(0, int(panorama_height), 0, int(image_width))]
    covered_width = image_width
    while covered_width < panorama_width:
        w_start = int(covered_width) - overlap_width
        w_end = int(w_start + image_width)
        views.append((0, int(panorama_height), w_start, w_end))
        covered_width += image_width - overlap_width

    return views, covered_width


class StableDiffusionPanorama(nn.Module):
    """Stable Diffusion 2.0 module container and helpers (sampling loops live in the
    per-method scripts)."""

    def __init__(self, device, model_key=SD20_MODEL_KEY):
        super().__init__()
        self.device = device

        print(f"[INFO] loading stable diffusion from {model_key} ...")
        self.vae = AutoencoderKL.from_pretrained(model_key, subfolder="vae").to(device)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_key, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            model_key, subfolder="text_encoder").to(device)
        self.unet = UNet2DConditionModel.from_pretrained(
            model_key, subfolder="unet").to(device)
        self.scheduler = DDIMScheduler.from_pretrained(model_key, subfolder="scheduler")
        print("[INFO] loaded stable diffusion!")

    @torch.no_grad()
    def get_text_embeds(self, prompt, negative_prompt):
        """Returns cat([uncond, cond])."""
        text_input = self.tokenizer(
            prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt")
        text_embeddings = self.text_encoder(text_input.input_ids.to(self.device))[0]

        uncond_input = self.tokenizer(
            negative_prompt, padding="max_length",
            max_length=self.tokenizer.model_max_length, return_tensors="pt")
        uncond_embeddings = self.text_encoder(uncond_input.input_ids.to(self.device))[0]

        return torch.cat([uncond_embeddings, text_embeddings])

    @torch.no_grad()
    def decode_latents(self, latents):
        latents = 1 / 0.18215 * latents
        imgs = self.vae.decode(latents).sample
        imgs = (imgs / 2 + 0.5).clamp(0, 1)
        return imgs


def save_images(imgs, outdir, meta=None):
    """Save a list of PIL images as 0.png, 1.png, ... plus optional meta.json."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for idx, img in enumerate(imgs):
        p = os.path.join(outdir, f"{idx}.png")
        img.save(p)
        paths.append(p)
        print(f"[INFO] saved {p}")
    if meta is not None:
        with open(os.path.join(outdir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    return paths


def to_pil(imgs_tensor):
    """[B,3,H,W] in [0,1] -> list of PIL images."""
    return [T.ToPILImage()(imgs_tensor[i].cpu()) for i in range(imgs_tensor.shape[0])]


def add_common_args(parser):
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--negative", type=str, default=DEFAULT_NEGATIVE)
    parser.add_argument("--H", type=int, default=512)
    parser.add_argument("--W", type=int, default=1536,
                        help="panorama width in px")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--outdir", type=str, required=True)
    return parser
