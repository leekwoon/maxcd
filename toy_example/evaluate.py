"""Sample composed routes with both transitions at several denoising budgets.

python evaluate.py --steps 20 50 100 200 400 800

For every trained model (seeds 810, 811, 812) and every budget, 4 sampling seeds x
256 routes are drawn per method. The routes and the valid rates are stored under
results/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from toy import inside_ring, load_model, sample

HERE = Path(__file__).resolve().parent
METHODS = ["ddim_eta1", "maxcd"]
SAMPLING_SEEDS = [31801, 31802, 31803, 31804]
N_PER_SEED = 256

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, nargs="+", default=[20, 50, 100, 200, 400, 800])
    parser.add_argument("--train_seeds", type=int, nargs="+", default=[810, 811, 812])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoints", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for steps in args.steps:
        for method in METHODS:
            per_model = []
            for train_seed in args.train_seeds:
                model = load_model(args.checkpoints / f"model_seed{train_seed}.pt", args.device)
                routes = np.concatenate([
                    sample(model, n=N_PER_SEED, seed=s, method=method, steps=steps) for s in SAMPLING_SEEDS])
                np.save(args.out / f"routes_m{train_seed}_K{steps}_{method}.npy", routes)
                per_model.append(float(inside_ring(routes).mean()))
            key = f"K{steps}_{method}"
            summary[key] = dict(steps=steps, method=method, valid=float(np.mean(per_model)), per_model=per_model)
            print(f"steps {steps:4d} {method:10s} valid {summary[key]['valid']:.3f} per model {np.round(per_model, 3).tolist()}", flush=True)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
