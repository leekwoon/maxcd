"""MaxCD panorama generation: GSC with maximal-noise transitions and the spatial spectral split.

GSC averages the guided noise predictions of the overlapping windows on the shared
panorama latent. MaxCD keeps this composition and changes the transition for the
noise levels t / T >= gamma: the low-frequency band of the latent (|f| <= rho in
Nyquist units, 2-D radial mask) follows the maximal-noise transition

    x_{t-1} = sqrt(abar_{t-1}) x0_hat + sqrt(1 - abar_{t-1}) L_rho(z),

while the high-frequency band keeps the deterministic DDIM direction term used by
GSC. Below gamma the original DDIM step is used. One denoiser call per window and
step, as in GSC.

Usage:
    python maxcd_imagegen.py --prompt "..." --W 4608 --seed $SEED --rho 0.25 --gamma 0.2 \
        --outdir results/maxcd/landscape_s$SEED
"""
import argparse
import time

import torch
from tqdm import tqdm

from common_imagegen import (StableDiffusionPanorama, add_common_args, get_views_cdgs,
                             save_images, seed_everything, to_pil)


@torch.no_grad()
def gsc_eps(sd, latent, t, views, text_embeds, guidance_scale):
    """Score-averaged (GSC) noise prediction of the whole panorama latent at timestep t."""
    count = torch.zeros_like(latent)
    value = torch.zeros_like(latent)
    for h0, h1, w0, w1 in views:
        lv = latent[:, :, h0:h1, w0:w1]
        noise_pred = sd.unet(torch.cat([lv] * 2), t, encoder_hidden_states=text_embeds)["sample"]
        nu, nc = noise_pred.chunk(2)
        value[:, :, h0:h1, w0:w1] += nu + guidance_scale * (nc - nu)
        count[:, :, h0:h1, w0:w1] += 1
    return torch.where(count > 0, value / count, value)


def lowpass_mask(h, w, rho, device):
    """Radial low-pass mask in 2-D FFT space: |f| <= rho * Nyquist."""
    fy = torch.fft.fftfreq(h, device=device) * 2.0
    fx = torch.fft.fftfreq(w, device=device) * 2.0
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return (r <= rho).to(torch.float32)


def split_lf(v, mask):
    """(low band, high band) of v with the FFT mask over the last two dims."""
    F = torch.fft.fft2(v.float())
    lp = torch.fft.ifft2(F * mask).real
    return lp.to(v.dtype), (v.float() - lp).to(v.dtype)


def text2panorama_maxcd(sd, prompts, negative_prompts="", height=512, width=4608,
                        num_inference_steps=50, guidance_scale=7.5, rho=0.25, gamma=0.2):
    if isinstance(prompts, str):
        prompts = [prompts]
    if isinstance(negative_prompts, str):
        negative_prompts = [negative_prompts]
    text_embeds = sd.get_text_embeds(prompts, negative_prompts)
    views, covered_width = get_views_cdgs(height, width)
    latent = torch.randn((1, sd.unet.config.in_channels, height // 8, covered_width), device=sd.device)
    sd.scheduler.set_timesteps(num_inference_steps)
    T = sd.scheduler.config.num_train_timesteps
    ts = sd.scheduler.timesteps
    mask = None
    n_maximal = 0
    with torch.autocast("cuda"):
        for i, t in enumerate(tqdm(ts)):
            eps = gsc_eps(sd, latent, t, views, text_embeds, guidance_scale)
            if gamma <= float(t) / float(T) and i < len(ts) - 1:
                a_t = sd.scheduler.alphas_cumprod[t]
                a_prev = sd.scheduler.alphas_cumprod[ts[i + 1]]
                x0 = (latent - (1 - a_t).sqrt() * eps) / a_t.sqrt()
                if mask is None:
                    mask = lowpass_mask(latent.shape[-2], latent.shape[-1], rho, latent.device)
                z = torch.randn_like(latent)
                z_lp, _ = split_lf(z, mask)
                _, eps_hp = split_lf(eps, mask)
                hp = (1 - a_prev).sqrt() * eps_hp
                latent = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * z_lp + hp
                n_maximal += 1
            else:
                latent = sd.scheduler.step(eps, t, latent)["prev_sample"]
    imgs = sd.decode_latents(latent)
    return to_pil(imgs), views, covered_width, n_maximal


if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--rho", type=float, default=0.25, help="spectral bandwidth (fraction of Nyquist)")
    parser.add_argument("--gamma", type=float, default=0.2, help="maximal-noise transition for t/T >= gamma")
    opt = parser.parse_args()
    seed_everything(opt.seed)
    sd = StableDiffusionPanorama(torch.device("cuda"))
    t0 = time.time()
    imgs, views, covered_width, n_maximal = text2panorama_maxcd(
        sd, opt.prompt, opt.negative, opt.H, opt.W, opt.steps, opt.guidance, rho=opt.rho, gamma=opt.gamma)
    dt = time.time() - t0
    save_images(imgs, opt.outdir, meta={
        "method": "maxcd", "prompt": opt.prompt, "negative": opt.negative, "H": opt.H,
        "W_requested": opt.W, "W_actual": int(covered_width * 8), "num_windows": len(views),
        "overlap": "50% (stride 256 px)", "seed": opt.seed, "steps": opt.steps, "guidance": opt.guidance,
        "rho": opt.rho, "gamma": opt.gamma, "n_maximal_noise_steps": n_maximal, "gen_time_sec": dt,
        "model": "Manojb/stable-diffusion-2-base"})
    print(f"[INFO] done in {dt:.1f}s ({n_maximal} maximal-noise steps)")
