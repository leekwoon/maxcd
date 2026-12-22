# Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning

[[Project page]](https://max-comp-diffusion.github.io/)
[[Paper]](https://arxiv.org/pdf/2612.34797)
[[ArXiv]](https://arxiv.org/abs/2612.34797)
<!-- declare variables -->


[Kyowoon Lee](https://leekwoon.github.io/)<sup>1</sup>,
[Haedong Jeong](https://cail-sogang.github.io/professor/)<sup>2</sup>

<sup>1</sup>Ajou University,
<sup>2</sup>Sogang University


This is the official implementation for "*Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning*" (**MaxCD**), built on top of [CompDiffuser](https://github.com/devinluo27/comp_diffuser_release).

**MaxCD** is a *training-free* method that modifies sampling transitions on the overlaps of local plans in compositional diffusion planning. It combines (1) a **maximal-noise transition** that constructs the next noisy state from the denoised estimate and fresh Gaussian noise, removing the predicted noise direction, and (2) a **spectral split** that applies maximal-noise transitions to low-frequency components and retains the original transition on high-frequency components to preserve fine details, without retraining or additional denoiser evaluations.


## 🛠️ Installation
The following procedure should work well for a GPU machine with cuda 12.1. Our machine is installed with Ubuntu 20.04.6 LTS.

Please follow the steps below to create a conda environment to reproduce our results on OGBench environments.

1. Create a python env.
```console
conda create -n compdfu_ogb_release python=3.9.20
```
Please keep the conda env name as above, since it is used as an identifier in the python code.

2. Install packages in `requirements.txt`.
```console
pip install -r conda_env/requirements.txt
```

3. Install gymnasium, gymnasium-robotics, and torch 2.5.0.
```console
./conda_env/install_pre.sh
```

4. Clone the CompDiffuser-customized OGBench codebase [ogbench_cpdfu_release](https://github.com/devinluo27/ogbench_cpdfu_release) and install it into the conda env `compdfu_ogb_release`.
```console
## Please set the OGBench path in the script before running this line
./conda_env/install_ogb.sh
```

After these steps, you can use conda env `compdfu_ogb_release` to launch experiments.


## 🗃️ Prepare Data
We provide a jupyter notebook file at `conda_env/ogb_dset_download.ipynb` to download the official OGBench datasets. The datasets will be downloaded to `~/.ogbench/data/` by default. The evaluation problem sets are stored in this repo at `data/ogb_maze/ev_probs`. Each of those `.hdf5` files stores 100 pairs of start state and goal state (5 evaluation tasks with 20 evaluation problems per task).


## 🧪 Toy Experiment
A self-contained reproduction of the toy example (Figure 1 of the paper) is provided under `toy_example/`. It includes training of the local diffusion models, compositional sampling with the CompDiffuser transition and the maximal-noise transition, and figure assembly. See `toy_example/README.md` for instructions.


## 📊 Using Pretrained Models

Since MaxCD is a training-free method, one can directly reuse the pre-trained CompDiffuser planners and inverse dynamics models released by Luo et al. Please follow the [CompDiffuser release](https://github.com/devinluo27/comp_diffuser_release) for the download links and corresponding config files. After unzipping, the files should be placed under `logs/` with the following structure:

```
└── logs
    ├── ${environment_1}
    │   ├── diffusion
    │   │   └── ${experiment_name}
    │   │       ├── model-${iter}.pt
    │   │       └── {dataset, trainer}_config.pkl
    │   └── plans
    │       └── ${experiment_name}
    │           └── ...
    │
    ├── ${environment_2}
    │   └── ...
```


## 🚀 Running MaxCD

We provide an evaluation entry point at `diffuser/ogb_task/ogb_maze_v1/plan_ogb_stgl_sml_maxcd.py`, which monkey-patches the compositional sampler with MaxCD and then delegates to the standard rollout loop. `$GPU` is the GPU index, `$N_EP` the number of episodes (use `100` for the full evaluation), `$SEED` an integer seed. For example:

### AntMaze-Giant-Stitch
```bash
CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU \
python diffuser/ogb_task/ogb_maze_v1/plan_ogb_stgl_sml_maxcd.py \
    --config config/ogb_ant_maze/og_antM_Gi_o2d_Cd_Stgl_PadBuf_Ft64_ts512.py \
    --logbase logs --save_logbase logs_rollout_maxcd \
    --pl_seeds $SEED --plan_n_ep $N_EP \
    --maxcd_rho 0.25 --maxcd_gamma 0.2
```

### PointMaze-Giant-Stitch
```bash
CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU \
python diffuser/ogb_task/ogb_maze_v1/plan_ogb_stgl_sml_maxcd.py \
    --config config/ogb_pnt_maze/og_pntM_Gi_o2d_Cd_Stgl_PadBuf_Ft64_ts512.py \
    --logbase logs --save_logbase logs_rollout_maxcd \
    --pl_seeds $SEED --plan_n_ep $N_EP
```

Replace the `--config` path with any other env-specific config under `config/`. The `--maxcd_rho` and `--maxcd_gamma` flags set the spectral bandwidth and the noise-level threshold, and default to the values used in the paper (`0.25` and `0.2`). Setting `--maxcd_rho 1.0` gives the full-band variant without the spectral split. The CompDiffuser baseline is obtained by running `plan_ogb_stgl_sml.py` with the same arguments. Rollout videos and per-episode rollout JSON summaries are saved under `logs_rollout_maxcd/${env_name}/plans/${experiment_name}/${seed}/${experiment_time}/`.


## 🖼️ Panorama Generation
The scripts for panorama generation with Stable Diffusion 2.0 are provided under `panorama/`, including the GSC baseline and MaxCD. See `panorama/README.md` for instructions.


## 🏷️ License
This repository is released under the MIT license. See [LICENSE](LICENSE) for additional details.


## 🙏 Acknowledgement
* Thanks to [CompDiffuser](https://github.com/devinluo27/comp_diffuser_release), on which our implementation is built.
* The panorama scripts follow the official implementation of [CDGS](https://github.com/UtkarshMishra04/CDGS_imgvideo).
* We thank the [OGBench](https://github.com/seohongpark/ogbench) authors for the evaluation benchmark.
