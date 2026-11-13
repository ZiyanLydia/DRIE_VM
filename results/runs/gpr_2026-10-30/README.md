# Sayyed et al. 2026 reimplemented (2026-10-30)

Signal cleaning (constant or non-temporal signals and the SF6 phase reference dropped; signal_cleaning_*.csv), fPCA per signal and cycle (95% variance, at most 6 components), 7 descriptors per component over the cycles, correlation filter with the threshold by 5-fold CV (cap 45), one Matern+white GPR per site with the length scale and nu by 5-fold CV. cover90_site: fraction of test sites inside the GPR's 90% predictive interval (mean +- 1.645 sd, white noise included). Their reported numbers on their split and targets: RMSE 116.1 nm; baseline 194.6 nm.

```
                                           protocol                            model  n_test  n_features  rmse_site  rmse_mean  mse_mean  cover90_site  rmse_nine
                      Sayyed split, 9-point targets GPR, sensors only (their design)      25      35.000      0.150      0.129     0.017         0.951      0.150
                      Sayyed split, 9-point targets       GPR, sensors + position id      25      35.000      0.147      0.125     0.016         0.956      0.147
                        Sayyed split, 89-point maps GPR, sensors only (their design)      25      30.416      0.192      0.128     0.016         0.962      0.143
                        Sayyed split, 89-point maps       GPR, sensors + position id      25      30.416      0.190      0.126     0.016         0.964      0.142
ours: train lots 1-7, test lots 8-10, 89-point maps GPR, sensors only (their design)      23      33.562      0.166      0.112     0.013         0.930      0.115
ours: train lots 1-7, test lots 8-10, 89-point maps       GPR, sensors + position id      23      33.562      0.169      0.115     0.013         0.934      0.115
```
