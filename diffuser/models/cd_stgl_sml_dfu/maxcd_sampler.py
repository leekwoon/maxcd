"""
MaxCD sampler.

Replaces the compositional sampling loop of CompDiffuser (comp_pred_p_loop_n).
The neighbor conditioning, the denoiser calls and the candidate ranking are the
same as in the original sampler.

Implementation detail:
  1. while t / T > gamma, the overlaps of the interior local plans use the
     maximal-noise transition on the low-frequency band (|f| <= rho) and the
     original transition on the high-frequency band
  2. all other coordinates, the first and the last local plans, and the steps
     with t / T <= gamma use the original transition
"""
import torch

import diffuser.utils as utils
from diffuser.models.helpers import apply_conditioning, extract_2d
from diffuser.models.cd_stgl_sml_dfu.stgl_sml_diffusion_v1 import (
    Stgl_Sml_GauDiffusion_InvDyn_V1,
)

CFG = dict(rho=0.25, gamma=0.2)


def lowpass_split(v, rho):
    """Split (B, H, D) along the horizon into (low, high) bands, |f| <= rho * Nyquist."""
    H = v.shape[1]
    f = torch.fft.rfftfreq(H, device=v.device) * 2.0
    mask = (f <= rho).to(torch.float32)[None, :, None]
    F = torch.fft.rfft(v.float(), dim=1)
    lp = torch.fft.irfft(F * mask, n=H, dim=1).to(v.dtype)
    return lp, v - lp


def predict_x0(self, x, tj_cond, timesteps):
    """Classifier-free-guided, clipped denoised estimate (as in the original DDIM step)."""
    assert tj_cond["do_cond"]
    x_2, t_2d_2, tj_cond_2 = utils.batch_repeat_tensor_in_dict(x, timesteps, tj_cond, n_rp=2)
    out = self.model(x_2, t_2d_2[:, 0], tj_cond_2, force_dropout=True, half_fd=True)
    out_cd, out_uncd = out[: len(x)], out[len(x):]
    out_model = out_uncd + self.condition_guidance_w * (out_cd - out_uncd)
    assert not self.predict_epsilon
    return out_model.clamp(-1.0, 1.0)


def ddim_step(self, x, x_recon, timesteps, rho=None):
    """One transition from x_t to x_{t-1} given the denoised estimate.

    rho=None: the original DDIM transition of the codebase (eta = self.ddim_eta).
    rho in (0, 1]: maximal-noise transition on the low-frequency band, original
    transition on the high-frequency band.
    """
    eta = self.ddim_eta
    prev_timestep = timesteps - self.num_train_timesteps // self.ddim_num_inference_steps
    alpha_prod_t = extract_2d(self.alphas_cumprod, timesteps, x.shape)
    if prev_timestep[0, 0] >= 0:
        alpha_prod_t_prev = extract_2d(self.alphas_cumprod, prev_timestep, x.shape)
    else:
        alpha_prod_t_prev = extract_2d(
            self.final_alpha_cumprod.to(timesteps.device), torch.zeros_like(timesteps), x.shape
        )
    beta_prod_t = 1 - alpha_prod_t
    variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
    std_dev_t = eta * variance ** 0.5
    model_output = (x - alpha_prod_t ** 0.5 * x_recon) / beta_prod_t ** 0.5
    if rho is not None and 0 < rho <= 1.0:
        z = torch.randn_like(model_output)
        z_lp, z_hp = lowpass_split(z, rho)
        _, dir_hp = lowpass_split(model_output, rho)
        std_full = (1 - alpha_prod_t_prev) ** 0.5
        hp = (1 - alpha_prod_t_prev - std_dev_t ** 2).clamp(min=0) ** 0.5 * dir_hp + std_dev_t * z_hp
        x0_lp, _ = lowpass_split(x_recon, rho)
        _, x0_hp = lowpass_split(x_recon, rho)
        return alpha_prod_t_prev ** 0.5 * (x0_lp + x0_hp) + std_full * z_lp + hp
    pred_dir = (1 - alpha_prod_t_prev - std_dev_t ** 2) ** 0.5 * model_output
    prev_sample = alpha_prod_t_prev ** 0.5 * x_recon + pred_dir
    if self.use_eta_noise and eta > 0:
        prev_sample = prev_sample + std_dev_t * torch.randn_like(model_output)
    return prev_sample


def masked_step(self, x, tj_cond, timesteps, mask, rho):
    """Denoise one local plan. mask (H,) selects the coordinates that use the
    maximal-noise transition. rho=None means the original transition everywhere."""
    x0 = predict_x0(self, x, tj_cond, timesteps)
    if mask is None or rho is None:
        return ddim_step(self, x, x0, timesteps)
    stoch = ddim_step(self, x, x0, timesteps, rho=rho)
    base = ddim_step(self, x, x0, timesteps)
    m = mask.to(x.dtype).view(1, -1, 1)
    return m * stoch + (1 - m) * base


@torch.no_grad()
def comp_pred_p_loop_n_maxcd(self, shape, stgl_cond, n_comp, do_mcmc=False, verbose=True,
                             return_diffusion=False):
    """Interleaved compositional sampling with maximal-noise transitions on the overlaps."""
    assert n_comp >= 2 and not do_mcmc
    assert self.use_ddim
    device = self.betas.device
    batch_size, hzn = shape[0], shape[1]
    rho, gamma = float(CFG["rho"]), float(CFG["gamma"])
    len_ovlp = self.len_ovlp_cd

    x_p_list = [torch.randn(shape, device=device) for _ in range(n_comp)]
    x_dfu_all = [x_p_list]
    assert len(stgl_cond[0]) == shape[0]
    time_idx = self.ddim_set_timesteps(self.ddim_num_inference_steps)

    # Overlap coordinates of a local plan: the first and the last len_ovlp steps.
    overlap = torch.zeros(hzn, device=device)
    overlap[:len_ovlp] = 1
    overlap[hzn - len_ovlp:] = 1
    no_overlap = torch.zeros_like(overlap)

    def mask_for(i_tj):
        # The start- and goal-conditioned local plans keep the original transition.
        if i_tj == 0 or i_tj == n_comp - 1:
            return no_overlap
        return overlap

    from tqdm import tqdm
    for i_t in tqdm(time_idx, disable=not verbose):
        timesteps = torch.full((batch_size, self.horizon), i_t, device=device, dtype=torch.long)
        in_band = gamma <= float(i_t) / float(self.n_timesteps) <= 1.0
        rho_t = rho if in_band else None
        for i_tj in range(n_comp):
            x_p_i = x_p_list[i_tj]
            if i_tj == 0:
                st_traj_2, _ = self.extract_ovlp_from_full(x_p_list[i_tj + 1])
                x_p_i, tj_cond = self.create_eval_tj_cond(
                    x_et=x_p_i, st_traj=None, end_traj=st_traj_2,
                    t_1d_st=timesteps[:, 0], t_1d_end=timesteps[:, 0],
                    t_type="0", is_noisy=True, stgl_cond={0: stgl_cond[0]})
            elif i_tj < n_comp - 1:
                _, end_traj_prev = self.extract_ovlp_from_full(x_p_list[i_tj - 1])
                st_traj_next, _ = self.extract_ovlp_from_full(x_p_list[i_tj + 1])
                x_p_i, tj_cond = self.create_eval_tj_cond(
                    x_et=x_p_i, st_traj=end_traj_prev, end_traj=st_traj_next,
                    t_1d_st=timesteps[:, 0] - 1, t_1d_end=timesteps[:, 0],
                    t_type="0", is_noisy=True, stgl_cond={})
            else:
                _, end_traj_prev = self.extract_ovlp_from_full(x_p_list[i_tj - 1])
                x_p_i, tj_cond = self.create_eval_tj_cond(
                    x_et=x_p_i, st_traj=end_traj_prev, end_traj=None,
                    t_1d_st=timesteps[:, 0] - 1, t_1d_end=timesteps[:, 0],
                    t_type="0", is_noisy=True, stgl_cond={hzn - 1: stgl_cond[hzn - 1]})
            tj_cond["do_cond"] = True
            x_p_list[i_tj] = masked_step(self, x_p_i, tj_cond, timesteps, mask_for(i_tj), rho_t)
        if return_diffusion:
            x_dfu_all.append([_ for _ in x_p_list])

    x_p_list[0] = apply_conditioning(x_p_list[0], {0: stgl_cond[0]}, 0)
    x_p_list[-1] = apply_conditioning(x_p_list[-1], {hzn - 1: stgl_cond[hzn - 1]}, 0)
    if return_diffusion:
        return x_p_list, x_dfu_all
    return x_p_list


def apply_monkeypatch(rho=None, gamma=None):
    """Replace the compositional sampler of the diffusion class by the MaxCD sampler."""
    if rho is not None:
        CFG["rho"] = float(rho)
    if gamma is not None:
        CFG["gamma"] = float(gamma)
    assert 0 < CFG["rho"] <= 1.0 and 0 <= CFG["gamma"] <= 1.0, CFG
    Stgl_Sml_GauDiffusion_InvDyn_V1.comp_pred_p_loop_n = comp_pred_p_loop_n_maxcd
    print(f"[maxcd] sampler installed: rho={CFG['rho']} gamma={CFG['gamma']}")
