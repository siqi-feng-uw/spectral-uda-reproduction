Raw softmax (T = 1). target_test labels used only to measure. Mean ± sample std over seeds 0-2; range over seeds in brackets.

| Dataset | Variant | Target-test acc (%) | Target-test mean conf | Conf − acc (points) | ECE (15 bins) | Mean conf, unlabeled target_train |
|---|---|---|---|---|---|---|
| fog | baseline | 78.3 ± 2.5 | 0.762 ± 0.037 | -2.1 [-6.2, +2.1] | 0.058 [0.048, 0.065] | 0.768 ± 0.039 |
| fog | baseline + AdaBN | 92.3 ± 1.3 | 0.907 ± 0.024 | -1.5 [-3.2, +0.8] | 0.038 [0.032, 0.049] | 0.904 ± 0.024 |
| fog | C (baseline + IM) | 89.8 ± 2.2 | 0.933 ± 0.017 | +3.5 [+2.5, +4.4] | 0.057 [0.053, 0.062] | 0.978 ± 0.018 |
| fog | SUDA + IM (v2) | 90.1 ± 1.8 | 0.934 ± 0.015 | +3.3 [+3.0, +3.6] | 0.048 [0.041, 0.060] | 0.984 ± 0.015 |
| cloudy | baseline | 90.3 ± 0.9 | 0.873 ± 0.024 | -3.1 [-6.7, -0.4] | 0.048 [0.034, 0.069] | 0.887 ± 0.025 |
| cloudy | baseline + AdaBN | 92.7 ± 0.7 | 0.914 ± 0.024 | -1.3 [-3.5, +0.6] | 0.042 [0.030, 0.053] | 0.912 ± 0.024 |
| cloudy | C (baseline + IM) | 92.1 ± 1.2 | 0.952 ± 0.008 | +3.1 [+2.6, +3.5] | 0.040 [0.039, 0.042] | 0.997 ± 0.003 |
| cloudy | SUDA + IM (v2) | 92.2 ± 0.8 | 0.955 ± 0.004 | +3.3 [+2.8, +3.8] | 0.040 [0.037, 0.046] | 0.994 ± 0.004 |
