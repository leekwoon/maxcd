"""Toy example: composing three local plans around a circular ring.

A small noise-prediction network is trained on short clips of three positions
along a 60-degree arc of the unit circle. At test time, three overlapping local
plans (stride 2, total length 7) are composed with score averaging on the shared
positions, with the start (-1, 0) and the goal (1, 0) in-painted. The two
samplers differ only in the sampling transition:

    'ddim_eta1' : DDIM with eta = 1 (the transition of the CompDiffuser planner)
    'maxcd'     : the maximal-noise transition applied at every step (gamma = 0)

A composed route is valid when all of its states and segment midpoints lie
inside the ring |r - 1| < 0.15 covered by the training clips.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def dataset(seed, n=24000):
    """Training clips: three positions along a 60-degree arc, either direction."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi, n)
    direction = rng.choice([-1.0, 1.0], n)
    angles = phase[:, None] + direction[:, None] * np.deg2rad(30) * np.arange(-1, 2)[None]
    radius = 1 + rng.normal(0, 0.025, (n, 1))
    x = radius[:, :, None] * np.stack([np.cos(angles), np.sin(angles)], -1)
    x += rng.normal(0, 0.025, x.shape)
    return x.astype(np.float32)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear1 = nn.Linear(width, width * 2)
        self.linear2 = nn.Linear(width * 2, width)

    def forward(self, x):
        return (x + self.linear2(F.silu(self.linear1(self.norm(x))))) / math.sqrt(2)


class Denoiser(nn.Module):
    def __init__(self, dim, width=192, blocks=3):
        super().__init__()
        self.dim, self.width, self.blocks = dim, width, blocks
        self.register_buffer("freq", torch.exp(torch.arange(32) * (-math.log(10000) / 31)))
        self.role = nn.Embedding(3, 16)
        self.input = nn.Linear(dim + 64 + 16, width)
        self.body = nn.Sequential(*[Residual(width) for _ in range(blocks)])
        self.output = nn.Linear(width, dim)

    def forward(self, x, t, role):
        u = t[:, None] * self.freq[None]
        emb = torch.cat([u.sin(), u.cos()], -1)
        z = torch.cat([x, emb, self.role(role)], -1)
        return self.output(self.body(F.silu(self.input(z))))


def alphas(device="cpu"):
    return torch.cumprod(1 - torch.linspace(0.0001, 0.02, 1000, device=device), 0)


def train(out_dir, seed=810, updates=8000, batch=512, device="cuda:0", width=192):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = dataset(seed + 10000)
    np.savez_compressed(out_dir / f"train_clips_seed{seed}.npz", clips=data)
    x = torch.as_tensor(data.reshape(len(data), -1), device=device)
    roles = torch.zeros(len(data), dtype=torch.long, device=device)
    architecture = dict(dim=x.shape[1], width=width, blocks=3)
    model = Denoiser(**architecture).to(device)
    ema = {key: value.detach().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-6)
    schedule = alphas(device)
    for step in range(1, updates + 1):
        idx = torch.randint(len(x), (batch,), device=device)
        clean, r = x[idx], roles[idx]
        t = torch.randint(0, 1000, (batch,), device=device)
        a = schedule[t, None]
        noise = torch.randn_like(clean)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        loss = F.mse_loss(model(noisy, t.float(), r), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for key, value in model.state_dict().items():
                ema[key].lerp_(value, 0.005)
        if step % 1000 == 0:
            print(f"seed {seed} step {step} noise mse {float(loss):.4f}", flush=True)
    torch.save(dict(ema=ema, architecture=architecture, seed=seed, updates=updates),
               out_dir / f"model_seed{seed}.pt")


def load_model(path, device="cuda:0"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = Denoiser(**checkpoint["architecture"]).to(device)
    model.load_state_dict(checkpoint["ema"])
    model.eval()
    return model


def time_grid(steps):
    ts = np.rint(np.linspace(999, 0, steps)).astype(int)
    if len(set(ts)) != steps:
        raise ValueError("Repeated timesteps")
    return ts


def variance_share(method, a, ap, t, gamma):
    """Share of the transition variance taken by fresh noise (0: deterministic)."""
    if ap >= 1:
        return 0.0
    if method == "ddim_eta1":
        return float((1 - a / ap) / (1 - a))
    if method == "maxcd":
        return 0.0 if t / 1000 < gamma else 1.0
    raise ValueError(method)


@torch.inference_mode()
def sample(model, length=7, n=512, seed=901, method="ddim_eta1", steps=100, stride=2, gamma=0.0):
    """Compose overlapping length-3 local plans into one route of `length` states."""
    device = next(model.parameters()).device
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    starts = np.arange(0, length - 2, stride)
    if starts[-1] + 3 != length:
        raise ValueError("Window coverage must reach the final state")
    index = torch.as_tensor(starts[:, None] + np.arange(3)[None], device=device)
    flatindex = index.reshape(-1)
    count = torch.bincount(flatindex, minlength=length).float()[None, :, None]
    role_batch = torch.zeros(n * len(starts), dtype=torch.long, device=device)
    x = torch.randn((n, length, 2), device=device, generator=g)
    start = torch.tensor([-1.0, 0.0], device=device)
    goal = torch.tensor([1.0, 0.0], device=device)
    x[:, 0] = start
    x[:, -1] = goal
    schedule = alphas(device).cpu().numpy()
    ts = time_grid(steps)
    for k, t in enumerate(ts):
        a = float(schedule[t])
        ap = float(schedule[ts[k + 1]]) if k + 1 < len(ts) else 1.0
        windows = x[:, index, :].reshape(n * len(starts), -1)
        t_batch = torch.full((len(windows),), float(t), device=device)
        eps_local = model(windows, t_batch, role_batch)
        x0_local = (windows - math.sqrt(1 - a) * eps_local) / math.sqrt(a)
        x0_local = x0_local.clamp(-1.5, 1.5).reshape(n, len(starts) * 3, 2)
        x0 = torch.zeros_like(x)
        x0.index_add_(1, flatindex, x0_local)
        x0 /= count
        x0[:, 0] = start
        x0[:, -1] = goal
        eps = (x - math.sqrt(a) * x0) / math.sqrt(1 - a)
        r = min(1.0, max(0.0, variance_share(method, a, ap, t, gamma)))
        z = torch.randn(x.shape, device=device, generator=g)
        x = math.sqrt(ap) * x0 + math.sqrt((1 - ap) * (1 - r)) * eps + math.sqrt((1 - ap) * r) * z
        x[:, 0] = start
        x[:, -1] = goal
    return x.cpu().numpy()


def inside_ring(routes, tol=0.15):
    """Valid routes: every state and every segment midpoint satisfies |r - 1| < tol."""
    r = np.linalg.norm(routes, axis=-1)
    mid = np.linalg.norm(0.5 * (routes[:, 1:] + routes[:, :-1]), axis=-1)
    return (np.abs(r - 1) < tol).all(1) & (np.abs(mid - 1) < tol).all(1)
