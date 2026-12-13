Target-test / source-val accuracy (%), mean ± sample std over seeds 0-2. Only BN running statistics differ between columns; no weights were changed.

| Dataset | Variant | Target: stored BN | Target: BN from source_train | Target: AdaBN (target_train) | Source-val: stored BN | Source-val: AdaBN |
|---|---|---|---|---|---|---|
| fog | baseline | 78.3 ± 2.5 | 80.6 ± 1.4 | 92.3 ± 1.3 | 96.2 ± 0.0 | 44.4 ± 6.6 |
| fog | C0 | 64.0 ± 1.2 | 27.4 ± 2.5 | 88.6 ± 0.4 | 96.7 ± 1.0 | 58.7 ± 5.1 |
| cloudy | baseline | 90.3 ± 0.9 | 90.9 ± 0.3 | 92.7 ± 0.7 | 96.2 ± 0.0 | 90.4 ± 1.6 |
| cloudy | C0 | 86.5 ± 1.6 | 78.5 ± 7.9 | 91.2 ± 1.4 | 96.5 ± 0.7 | 92.3 ± 2.2 |

Per seed, target-test accuracy (%): stored → AdaBN

| Dataset | Variant | s0 | s1 | s2 |
|---|---|---|---|---|
| fog | baseline | 75.9 → 91.9 | 80.9 → 93.8 | 78.1 → 91.2 |
| fog | C0 | 63.1 → 88.4 | 65.3 → 88.4 | 63.4 → 89.1 |
| cloudy | baseline | 89.4 → 92.5 | 90.3 → 93.4 | 91.2 → 92.2 |
| cloudy | C0 | 84.7 → 90.9 | 87.8 → 92.8 | 86.9 → 90.0 |
