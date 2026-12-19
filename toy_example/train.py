"""Train the local diffusion models of the toy example: python train.py --seeds 810 811 812"""
import argparse
from pathlib import Path

import torch

from toy import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[810, 811, 812])
    parser.add_argument("--updates", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for seed in args.seeds:
        train(args.out, seed=seed, updates=args.updates, device=args.device)
