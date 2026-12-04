# SuperFlex-4D: Temporally Consistent Primitive Decomposition of Dynamic Scenes

This repo extends [SuperFlex](https://github.com/gabrieltavernini/superflex) (ECCV 2026), which decomposes a point cloud into deformable superquadric primitives, so that it can fit animated meshes from [DeformingThings4D](https://github.com/rabbityl/DeformingThings4D) (DT4D).

The original SuperFlex was designed for static 3D point clouds and can only fit each frame of an animation independently, so there is no link between the primitives of different frames. As an object deforms over time, this lack of consistency makes it much harder to identify the object's underlying structure for manipulation.

Our extension tackles this: we produce primitives once and track them from frame to frame.

## Repository layout

```
sfdt4d/
├── consistent.py  # Updated optimisation and Procrustes transfer
├── dt4d.py        # Dataset processing: import files, sample points, normalise data
└── metrics.py     # Evaluation metrics (IoU, Chamfer distance, jitter, etc.)
runner.py          # Runs our method (start here)
superflex/         # Original SuperFlex code
```
For splitting, go to the feature/splitting branch and run split-runner.py
For metrics, go to the feature/procrustes-variation branch and run regulariser_experiments.py

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
bash scripts/download_checkpoints.sh
```

Then download [DeformingThings4D](https://github.com/rabbityl/DeformingThings4D) (access must be requested).

A GPU is recommended: there is a fair amount of data, and processing on a CPU takes a very long time.

## Usage

Edit the settings at the top of `runner.py` (data source, output folder, etc.), then run:

```bash
python runner.py
```

## Outputs

```
results/duck_fly/
├── shape_free/
├── frame_0000.npz ...
├── labels.npy
├── samples.npz
├── run_meta.json
├── report.json
└── metrics.json
```
