SuperFlex-4D: Temporally consistent primitive decomposition of dynamic scenes 

This repo extends SuperFlex (ECCV 2026) which processes a point cloud into deformable superquadric primitives, so that it can fit animated meshes from DeformingThings4D (DT4D). 
The original SuperFlex was designed to fit static 3D point clouds, and is only capable of fitting each frame of an animation independently. This gives no link between the primitives of different frames.
As an object deforms over time,  lack of primitive consistency over frames makes it much more difficult to identify the underlying structure of an object for manipulation.
Our extension tackles this. We produce primitives once and track them frame to frame.

Repository layout:
sfdt4d/
├── consistent.py  # Handles updated optimization and procrustes
├── dt4d.py        # Dataset Processing: import files, sample points, normalize data
└── metrics.py     # Computes the metrics that we use (IoU, Chamfer Distance, Jitter, etc...)
runner.py          # Runs our method
superflex/         # Original SuperFlex repo

Setup:
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
bash scripts/download_checkpoints.sh

Then download Deforming Things 4D (Access must be requested)

A GPU is recommended, as it is a fair amount of data and the processing will take a very long time locally,

Edit the settings at the top of your runner.py file (data source etc...) and then run it.

Outputs:
results/duck_fly/
├── shape_free/
├── frame_0000.npz ...
├── labels.npy
├── samples.npz
├── run_meta.json
├── report.json
└── metrics.json 
