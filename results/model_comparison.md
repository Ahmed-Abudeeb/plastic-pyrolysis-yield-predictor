# Model comparison (GroupKFold by source DOI, 5 folds x 3 shuffles)

Oil-yield task: n = 1831 runs from 192 papers.

| model            | rmse         | mae          | r2          |
|:-----------------|:-------------|:-------------|:------------|
| lightgbm         | 20.08 ± 1.83 | 15.70 ± 1.42 | 0.30 ± 0.13 |
| random_forest    | 20.31 ± 2.00 | 15.80 ± 1.57 | 0.29 ± 0.14 |
| xgboost          | 20.60 ± 1.60 | 16.03 ± 1.47 | 0.27 ± 0.10 |
| gaussian_process | 21.50 ± 1.71 | 17.12 ± 1.40 | 0.20 ± 0.13 |
| ridge            | 21.82 ± 2.47 | 17.16 ± 1.35 | 0.16 ± 0.28 |
| neural_net       | 22.30 ± 1.73 | 17.29 ± 1.51 | 0.14 ± 0.17 |



Product-distribution task: n = 1227 runs from 152 papers. RMSE (wt%):

| model                      | oil          | gas          | solid        |
|:---------------------------|:-------------|:-------------|:-------------|
| gaussian_process           | 21.54 ± 3.21 | 18.56 ± 3.42 | 16.84 ± 2.33 |
| lightgbm                   | 19.85 ± 2.39 | 17.71 ± 2.82 | 15.38 ± 2.16 |
| lightgbm_direct_normalised | 18.19 ± 1.89 | 16.70 ± 2.86 | 15.00 ± 2.00 |
| neural_net                 | 22.06 ± 3.21 | 18.81 ± 3.24 | 17.97 ± 2.28 |
| random_forest              | 19.23 ± 2.09 | 16.91 ± 2.35 | 14.95 ± 2.05 |
| ridge                      | 22.62 ± 2.78 | 20.44 ± 3.54 | 18.21 ± 1.56 |
| xgboost                    | 20.41 ± 2.01 | 17.60 ± 2.51 | 15.57 ± 2.15 |



## Leakage check (oil yield)

| model    | split             | rmse         | mae          | r2          |
|:---------|:------------------|:-------------|:-------------|:------------|
| ridge    | random KFold      | 18.78 ± 0.42 | 14.96 ± 0.33 | 0.40 ± 0.03 |
| lightgbm | random KFold      | 12.90 ± 0.62 | 9.37 ± 0.41  | 0.72 ± 0.03 |
| lightgbm | GroupKFold by DOI | 20.08 ± 1.83 | 15.70 ± 1.42 | 0.30 ± 0.13 |
| ridge    | GroupKFold by DOI | 21.82 ± 2.47 | 17.16 ± 1.35 | 0.16 ± 0.28 |



## Uncertainty calibration (90 % nominal, held-out papers)

| product                    | method                  |   nominal |   coverage |   mean_width |   median_width |   spearman_sd_vs_abs_error |
|:---------------------------|:------------------------|----------:|-----------:|-------------:|---------------:|---------------------------:|
| oil (oil-only model)       | normalised              |       0.9 |      0.897 |       67.999 |         64.799 |                      0.242 |
| oil (oil-only model)       | constant                |       0.9 |      0.888 |       65.579 |         66.325 |                      0.242 |
| oil (distribution model)   | normalised              |       0.9 |      0.891 |       66.151 |         63.965 |                      0.141 |
| oil (distribution model)   | constant                |       0.9 |      0.897 |       63.278 |         62.706 |                      0.141 |
| gas (distribution model)   | normalised              |       0.9 |      0.896 |       58.075 |         55.61  |                      0.215 |
| gas (distribution model)   | constant                |       0.9 |      0.897 |       57.046 |         57.32  |                      0.215 |
| solid (distribution model) | normalised              |       0.9 |      0.895 |       43.886 |         37.886 |                      0.485 |
| solid (distribution model) | constant                |       0.9 |      0.885 |       51.024 |         50.722 |                      0.485 |
| oil                        | gaussian_process_native |       0.9 |      0.91  |       70.504 |         73.11  |                    nan     |



## Lab-offset calibration (oil, LightGBM)

|   k |   rmse_raw |   rmse_corrected |   n_papers |
|----:|-----------:|-----------------:|-----------:|
|   1 |      17.65 |            16.65 |        114 |
|   2 |      17.55 |            14.64 |        114 |
|   3 |      17.52 |            13.85 |        114 |

