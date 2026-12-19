"""
MaxCD rollout entrypoint.

Implementation detail:
  1. monkeypatch the compositional sampler on the diffusion class
  2. run the original rollout entrypoint unchanged

Extra arguments:
  --maxcd_rho    spectral bandwidth (default 0.25)
  --maxcd_gamma  noise-level threshold (default 0.2)
"""
import argparse
import os
import runpy
import sys

sys.path.append("./")
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["MUJOCO_GL"] = "egl"

from diffuser.models.cd_stgl_sml_dfu import maxcd_sampler


def parse_maxcd_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--maxcd_rho", type=float, default=0.25)
    parser.add_argument("--maxcd_gamma", type=float, default=0.2)
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return args


if __name__ == "__main__":
    maxcd_args = parse_maxcd_args()
    maxcd_sampler.apply_monkeypatch(rho=maxcd_args.maxcd_rho, gamma=maxcd_args.maxcd_gamma)
    runpy.run_path("./diffuser/ogb_task/ogb_maze_v1/plan_ogb_stgl_sml.py", run_name="__main__")
