| Method | Fit / Chamfer ↓ | Fit / IoU ↑ | Fit / F-score ↑ | Compactness / Primitives | Temporal consistency / Label stability ↑ | Temporal consistency / Rotation jitter (°) ↓ | Temporal consistency / Position jitter (%) ↓ | Temporal consistency / Bending jitter ↓ |
|---|---|---|---|---|---|---|---|---|
| SuperFlex (per frame) | 0.0171 | 0.655 | 0.443 | 7.5 | 0.523 | 7.77 | 3.25 | 1.00 † |
| Procrustes | 0.0119 | 0.814 | 0.606 | 7.7 | 0.865 | 7.30 | 0.83 | 3.24 |
| + averaging | **0.0111** | **0.833** | **0.642** | 7.7 | 0.823 | 6.70 | 0.80 | 2.78 |
| + regularisation | 0.0126 | 0.791 | 0.575 | 7.7 | **0.889** | **0.33** | 0.63 | 1.42 |
| Full method | 0.0121 | 0.806 | 0.594 | 7.7 | 0.862 | 0.35 | **0.63** | **1.07** |
| Full method + splitting | 0.0118 | 0.809 | 0.604 | 8.7 | 0.856 | 0.34 | 0.66 | 1.66 |
