# Panoramic image generation

Compositional generation of 512 x 4608 panoramas with Stable Diffusion 2.0 by composing
17 overlapping 512 x 512 windows (50% overlap, stride 256 px). `gsc_imagegen.py` is the
score-averaging baseline (GSC) and `maxcd_imagegen.py` applies MaxCD on top of it: for
noise levels t / T >= gamma the low-frequency band of the shared panorama latent follows
the maximal-noise transition while the high-frequency band keeps the DDIM direction term.
Both use one denoiser call per window and step.

```
panorama/
├── common_imagegen.py   # model container, window layout, saving (follows the official CDGS code)
├── gsc_imagegen.py      # GSC baseline
├── maxcd_imagegen.py    # MaxCD (rho = 0.25, gamma = 0.2 by default)
├── prompts.json         # the 14 prompts used in the paper
└── run_panoramas.sh     # loop over prompts and seeds
```

## Setup

The scripts need `torch`, `diffusers`, `transformers` and `torchvision`. The model
weights (`Manojb/stable-diffusion-2-base`, a mirror of Stable Diffusion 2.0 base) are
downloaded from the Hugging Face hub on first use.

```bash
pip install diffusers==0.31.0 transformers==4.46.3 accelerate
```

## Usage

`$SEED` is an integer random seed.

```bash
cd panorama
python maxcd_imagegen.py --prompt "A beautiful landscape with mountains and a river" \
    --W 4608 --seed $SEED --rho 0.25 --gamma 0.2 --outdir results/maxcd/landscape_s$SEED
python gsc_imagegen.py --prompt "A beautiful landscape with mountains and a river" \
    --W 4608 --seed $SEED --outdir results/gsc/landscape_s$SEED

# all 14 prompts of prompts.json for a list of seeds
METHOD=maxcd SEEDS="$SEED" bash run_panoramas.sh
METHOD=gsc   SEEDS="$SEED" bash run_panoramas.sh
```

Each run writes `0.png` and a `meta.json` with the settings. The same seed gives the
same initial latent for GSC and MaxCD. The consistency and alignment metrics reported in
the paper (Intra-LPIPS, Intra-Style-L, CLIP-S) follow the evaluation protocol of the
CDGS and SyncDiffusion papers and are not included in this repository.
