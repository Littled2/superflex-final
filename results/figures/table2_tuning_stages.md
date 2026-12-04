|  | Chamfer ↓ | IoU ↑ | Label stability ↑ | Rotation jitter (°) ↓ | Run |
|---|---|---|---|---|---|
| ('E1 size and roundness', 'free') | 0.0119 | 0.848 | 0.841 | 6.82 | e1_intr_none |
| ('E1 size and roundness', 'fixed (selected)') | 0.0121 | 0.838 | 0.860 | 6.80 | e2_ton_bfull |
| ('E1 size and roundness', 'soft pull, w=1') | 0.0119 | 0.844 | 0.862 | 6.34 | e1_intr_soft1 |
| ('E1 size and roundness', 'soft pull, w=10') | 0.0120 | 0.840 | 0.864 | 6.68 | e1_intr_soft10 |
| ('E1 size and roundness', 'soft pull, w=100') | 0.0120 | 0.837 | 0.866 | 6.69 | e1_intr_soft100 |
| ('E2 taper × bending', 'taper free, bending free') | 0.0121 | 0.838 | 0.860 | 6.80 | e2_ton_bfull |
| ('E2 taper × bending', 'taper fixed, bending free') | 0.0122 | 0.834 | 0.866 | 6.98 | e2_tfrz_bfull |
| ('E2 taper × bending', 'taper fixed, single-axis bending (selected)') | 0.0126 | 0.822 | 0.888 | 6.60 | e2_tfrz_bsingle |
| ('E2 taper × bending', 'taper fixed, bending fixed') | 0.0130 | 0.813 | 0.896 | 6.36 | e2_tfrz_bfrz |
| ('E2 taper × bending', 'taper fixed, bending off') | 0.0149 | 0.734 | 0.838 | 8.21 | e2_tfrz_boff |
| ('E3 regularisers (single-axis)', 'none') | 0.0126 | 0.822 | 0.888 | 6.60 | e3s_base |
| ('E3 regularisers (single-axis)', 'pose anchor 10 (selected)') | 0.0127 | 0.818 | 0.898 | 0.36 | e3s_pose10 |
| ('E3 regularisers (single-axis)', 'pose anchor 100') | 0.0129 | 0.814 | 0.907 | 0.06 | e3s_pose100 |
| ('E3 regularisers (single-axis)', 'bend pull to frame 0, 1') | 0.0127 | 0.822 | 0.889 | 6.24 | e3s_dx1 |
| ('E3 regularisers (single-axis)', 'bend pull to previous, 10') | 0.0127 | 0.820 | 0.885 | 6.25 | e3s_dtemp10 |
| ('E3 regularisers (single-axis)', 'L1 on bending, 1') | 0.0128 | 0.816 | 0.891 | 6.47 | e3s_l1d1 |
| ('E3 regularisers (single-axis)', 'pose anchor 10 + bend pull 1') | 0.0128 | 0.816 | 0.904 | 0.36 | cs_pose10_dx1 |
