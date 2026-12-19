"""GSC (score-averaging composition) panorama generation.

At every denoising step the classifier-free-guided noise predictions of the
overlapping windows are averaged on the shared latent columns, followed by one
global DDIM step. The loop follows the official CDGS implementation
(mode `noise`, https://github.com/UtkarshMishra04/CDGS_imgvideo).

Usage:
    python gsc_imagegen.py --prompt "..." --W 4608 --seed $SEED --outdir results/gsc/landscape_s$SEED
"""

import argparse

import torch
from tqdm import tqdm

from common_imagegen import (StableDiffusionPanorama, add_common_args,
                             get_views_cdgs, save_images, seed_everything, to_pil)


@torch.no_grad()
def text2panorama_gsc(sd, prompts, negative_prompts="", height=512, width=2048,
                      num_inference_steps=50, guidance_scale=7.5):
    """Score-averaging composition with a global DDIM step (official `text2panorama_noise`)."""
    if isinstance(prompts, str):
        prompts = [prompts]
    if isinstance(negative_prompts, str):
        negative_prompts = [negative_prompts]

    text_embeds = sd.get_text_embeds(prompts, negative_prompts)  # [2, 77, 1024]

    views, covered_width = get_views_cdgs(height, width)
    latent = torch.randn((1, sd.unet.config.in_channels, height // 8, covered_width),
                         device=sd.device)
    count = torch.zeros_like(latent)
    value = torch.zeros_like(latent)

    sd.scheduler.set_timesteps(num_inference_steps)

    with torch.autocast("cuda"):
        for i, t in enumerate(tqdm(sd.scheduler.timesteps)):
            count.zero_()
            value.zero_()

            for h_start, h_end, w_start, w_end in views:
                latent_view = latent[:, :, h_start:h_end, w_start:w_end]

                # classifier-free guidance in a single forward pass
                latent_model_input = torch.cat([latent_view] * 2)
                noise_pred = sd.unet(latent_model_input, t,
                                     encoder_hidden_states=text_embeds)["sample"]
                noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (
                    noise_pred_cond - noise_pred_uncond)

                # GSC: accumulate scores (noise predictions) over overlaps
                value[:, :, h_start:h_end, w_start:w_end] += noise_pred
                count[:, :, h_start:h_end, w_start:w_end] += 1

            noise_combined = torch.where(count > 0, value / count, value)
            latent = sd.scheduler.step(noise_combined, t, latent)["prev_sample"]

    imgs = sd.decode_latents(latent)
    return to_pil(imgs), views, covered_width


if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser())
    opt = parser.parse_args()

    seed_everything(opt.seed)
    device = torch.device("cuda")
    sd = StableDiffusionPanorama(device)

    imgs, views, covered_width = text2panorama_gsc(
        sd, opt.prompt, opt.negative, opt.H, opt.W, opt.steps, opt.guidance)

    save_images(imgs, opt.outdir, meta={
        "method": "gsc",
        "prompt": opt.prompt, "negative": opt.negative,
        "H": opt.H, "W_requested": opt.W, "W_actual": int(covered_width * 8),
        "num_windows": len(views), "overlap": "50% (stride 256 px)",
        "seed": opt.seed, "steps": opt.steps, "guidance": opt.guidance,
        "model": "Manojb/stable-diffusion-2-base",
    })
