| Method | Fit / Chamfer ↓ | Fit / IoU ↑ | Fit / F-score ↑ | Compactness / Primitives | Temporal consistency / Label stability ↑ | Temporal consistency / Rotation jitter (°) ↓ | Temporal consistency / Position jitter (%) ↓ | Temporal consistency / Bending jitter ↓ |
|---|---|---|---|---|---|---|---|---|
| SuperFlex (per frame) | 0.0189 | 0.671 | 0.371 | 8.3 | 0.621 | 7.40 | 3.07 | 0.82 † |
| Procrustes | 0.0128 | 0.810 | 0.542 | 7.3 | 0.881 | 8.76 | 1.24 | 3.50 |
| + averaging | **0.0121** | **0.838** | **0.572** | 7.3 | 0.860 | 6.80 | 0.87 | 2.62 |
| + regularisation | 0.0134 | 0.787 | 0.513 | 7.3 | **0.928** | 0.33 | 0.70 | 1.65 |
| Full method | 0.0127 | 0.818 | 0.547 | 7.3 | 0.898 | 0.36 | **0.68** | **1.12** |
| Full method + splitting | 0.0122 | 0.833 | 0.563 | 8.9 | 0.885 | **0.32** | 0.70 | 1.89 |
