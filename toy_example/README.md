# Toy example

A self-contained reproduction of the toy composition example of the paper. Three local
diffusion models (one per training seed) are trained on short clips of three positions
along a 60-degree arc of the unit circle. At test time, three overlapping local plans
(stride 2, seven states in total) are composed by averaging the denoised estimates on the
shared positions, with the start and the goal in-painted. The two samplers share the
model, the composition rule, the schedule, the initial noise and the number of steps and
differ only in the sampling transition:

- `ddim_eta1`: DDIM with eta = 1, the transition of the CompDiffuser planner
- `maxcd`: the maximal-noise transition at every step (gamma = 0, no spectral split)

A composed route is valid when every state and every segment midpoint lies inside the
ring |r - 1| < 0.15 covered by the training clips.

```
toy_example/
├── toy.py          # data, network, training, composed sampling, validity test
├── train.py        # train the local models (seeds 810, 811, 812)
├── evaluate.py     # sample both transitions at several denoising budgets
└── make_figure.py  # panels (a)-(d)
```

## Reproduction

```bash
cd toy_example
python train.py --seeds 810 811 812            # ~1 min per model on one GPU
python evaluate.py --steps 20 50 100 200 400 800
python make_figure.py --steps 400
```

`evaluate.py` draws 4 sampling seeds x 256 routes per model and budget and writes the
routes and the valid rates to `results/`. `make_figure.py` writes the four panels to
`figures/`. With the default seeds the valid rate at 400 steps is about 44% for the
DDIM transition and 98% for the maximal-noise transition (mean over the three models).
