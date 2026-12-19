"""Draw the four toy panels: python make_figure.py [--steps 400]

(a) training clips, (b) routes of the CompDiffuser transition (DDIM, eta = 1),
(c) routes of MaxCD, (d) valid rate against the number of denoising steps.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

from toy import inside_ring

HERE = Path(__file__).resolve().parent
RING_TOL = 0.15
COLOR = dict(valid="#2ca25f", invalid="#f28482", circle="#bdbdbd", clip=["#2980b9", "#27ae60", "#e74c3c"],
             base="#c94153", ours="#1f5d94")


def markers(ax):
    for c in [(-1, 0), (1, 0)]:
        ax.scatter([c[0]], [c[1]], marker="o", facecolor="white", edgecolor="black", s=200, linewidth=1.6, zorder=8)
    ax.scatter([-1], [0], marker="o", facecolor="black", edgecolor="black", s=50, zorder=9)
    ax.scatter([1], [0], marker="*", facecolor="black", edgecolor="black", s=170, zorder=9)


def scene(ax):
    ax.add_patch(Wedge((0, 0), 1 + RING_TOL, 0, 360, width=2 * RING_TOL, facecolor="#dfe9f3",
                       edgecolor="#a9bccf", lw=0.8, zorder=0))
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=COLOR["circle"], lw=0.9, ls=(0, (2, 2)), zorder=1))
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")


def load_routes(results, steps, method, train_seeds):
    return np.concatenate([np.load(results / f"routes_m{s}_K{steps}_{method}.npy") for s in train_seeds])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400, help="budget shown in panels (b) and (c)")
    parser.add_argument("--train_seeds", type=int, nargs="+", default=[810, 811, 812])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--checkpoints", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)

    # (a) training clips of the first model
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    scene(ax)
    clips = np.load(args.checkpoints / f"train_clips_seed{args.train_seeds[0]}.npz")["clips"]
    ang = np.arctan2(clips[:, 1, 1], clips[:, 1, 0])
    for col, center in zip(COLOR["clip"], [np.deg2rad(115), np.deg2rad(215), np.deg2rad(-5)]):
        ids = np.where(np.abs(np.angle(np.exp(1j * (ang - center)))) < np.deg2rad(9))[0]
        for j in rng.choice(ids, 4, replace=False):
            ax.plot(clips[j, :, 0], clips[j, :, 1], "-o", color=col, lw=2.0, ms=4.2, alpha=0.7, zorder=3)
    markers(ax)
    fig.savefig(args.out / "a_training_clips.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # (b), (c) composed routes at the selected budget
    for name, method in [("b_compdiffuser", "ddim_eta1"), ("c_maxcd", "maxcd")]:
        routes = load_routes(args.results, args.steps, method, args.train_seeds)
        ok = inside_ring(routes, RING_TOL)
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        scene(ax)
        idx = rng.choice(len(routes), 120, replace=False)
        for r in idx[ok[idx]]:
            ax.plot(routes[r, :, 0], routes[r, :, 1], color=COLOR["valid"], lw=1.0, alpha=0.22, zorder=3)
        for r in idx[~ok[idx]]:
            ax.plot(routes[r, :, 0], routes[r, :, 1], color=COLOR["invalid"], lw=1.0, alpha=0.28, zorder=4)
        markers(ax)
        fig.savefig(args.out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        print(name, "steps", args.steps, "valid", round(float(ok.mean()), 4), "routes", len(routes))

    # (d) valid rate against the number of denoising steps
    summary = json.loads((args.results / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for method, col, mk, ls, label in [("ddim_eta1", COLOR["base"], "o", (0, (2.2, 1.6)), "CompDiffuser"),
                                       ("maxcd", COLOR["ours"], "s", "-", "MaxCD (ours)")]:
        rows = sorted((v for v in summary.values() if v["method"] == method), key=lambda v: v["steps"])
        ks = [v["steps"] for v in rows]
        mean = np.array([v["valid"] for v in rows])
        lo = np.array([min(v["per_model"]) for v in rows])
        hi = np.array([max(v["per_model"]) for v in rows])
        ax.plot(ks, 100 * mean, marker=mk, ms=6.5, color=col, lw=2.2, ls=ls, label=label)
        ax.fill_between(ks, 100 * lo, 100 * hi, color=col, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Denoising steps")
    ax.set_ylabel("Valid rate (%)")
    ax.grid(axis="y", color="#d0d0d0", lw=0.7, alpha=0.45)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(args.out / "d_valid_rate.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("figures written to", args.out)
