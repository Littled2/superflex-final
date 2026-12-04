# SuperFlex-4D: Temporally Consistent Primitive Decomposition of Dynamic Scenes

This repo extends [SuperFlex](https://github.com/gabrieltavernini/superflex) (ECCV 2026), which decomposes a point cloud into deformable superquadric primitives, so that it can fit animated meshes from [DeformingThings4D](https://github.com/rabbityl/DeformingThings4D) (DT4D).

The original SuperFlex was designed for static 3D point clouds and can only fit each frame of an animation independently, so there is no link between the primitives of different frames. As an object deforms over time, this lack of consistency makes it much harder to identify the object's underlying structure for manipulation.

Our extension tackles this: we produce primitives once and track them from frame to frame.


## Repository layout

```
sfdt4d/
├── consistent.py          # Updated optimisation and Procrustes transfer
├── dt4d.py                # Dataset processing: import files, sample points, normalise data
└── metrics.py             # Evaluation metrics (IoU, Chamfer distance, jitter, etc.)
results/
├── data                   # Raw data from testing
└── figures                # Figures: graphs etc... used for the report
runner.py                  # Runs a slightly simplified version of the method (start here)
superflex/                 # Original SuperFlex code
regulariser_experiments.py # Experiments runner
split-runner.py            # Split Runner
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
bash scripts/download_checkpoints.sh
```

Then download [DeformingThings4D](https://github.com/rabbityl/DeformingThings4D) (access must be requested).
The deforming things 4D dataset is split into animals and humanoids. Each has a set of animation folders containing anime files.
```
Deforming Things 4D/
├──humanoids (200 animations, 34228 frames)
|   ├── swatguy_RunningToTurn  #animation folder [objectID]_[ActionID])
|       |--swatguy_RunningToTurn.anime # anime file
|       |--screenshots # some of them have screenshots
└── animals (1772 animations, 88137 frames)
```

A GPU is recommended: there is a fair amount of data, and processing on a CPU takes a very long time.

## Usage
Here's how to run our method:
The SuperFlex model comes pre-trained so there is no training necessary.
Edit the settings at the bottom of `runner.py` (data source, output folder, etc. such that the data source is in the form DT4D/animals_humanoids/<name>/<name>.anime), then run:

```bash
python runner.py
```

## Splitting
Splitting is the full method including procrustes, averaging, and regularization, plus splitting and merging of primitives. 
In order to run it, set ANIMATION_PATH and OUTPUT_FOLDER at the bottom of split-runner.py, then run:

```bash
python split-runner.py
```
## Regulariser Experiments
This was our experimentation for final method comparison. You can run it the following way:

```bash
python regulariser_experiments.py <experiment> <path to .anime> <output folder>
```

The experiments are: 

 - m_baseline: Procrustes
 - m_avg: + averaging
 - m_reg: + regularisation
 - m_avg_reg

## Outputs
Below you'll find an example of what a normal run writes to the results or outputs folder you defined in the runner.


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

## Results
We used 14 anime files, covering different types of movement and base shape. We ran an array of different versions of our method on them, and measured the performance. To view the results, some of which are html files, it would be easiest to clone the repo locally and view the html files.
Here is an example of some of our tests:
![Example runs](results/figures/qualitative/1_categories/fig_categories_ortiz_Flair.png)
