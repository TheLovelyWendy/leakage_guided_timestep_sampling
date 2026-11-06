# Independent-split validation with DCR audit


## adult (3 seeds)

| config | joint AUC | DCR AUC | closer to member | TSTR | WD | TV |
|---|---|---|---|---|---|---|
| uniform@3000 | 0.633 ± 0.002 | 0.517 ± 0.005 | 0.562 | 0.872 ± 0.009 | 0.144 | 0.129 |
| uniform@9000 | 0.715 ± 0.008 | 0.536 ± 0.006 | 0.588 | 0.887 ± 0.003 | 0.100 | 0.095 |
| uniform@15000 | 0.793 ± 0.010 | 0.556 ± 0.006 | 0.631 | 0.882 ± 0.007 | 0.100 | 0.098 |
| tilt_l4 | 0.637 ± 0.007 | 0.520 ± 0.003 | 0.564 | 0.871 ± 0.002 | 0.135 | 0.135 |
| tilt_l8 | 0.568 ± 0.005 | 0.511 ± 0.002 | 0.542 | 0.852 ± 0.004 | 0.179 | 0.150 |
| tilt_l8_same | 0.567 ± 0.004 | 0.510 ± 0.003 | 0.538 | 0.854 ± 0.014 | 0.163 | 0.161 |

Stored results2 tilt_l8 (old index, same-data g): joint AUC 0.561, TSTR 0.857

Correlation of g_dev and g_same per seed: [0.998, 0.996, 0.996]

Per-seed joint AUC / DCR AUC / TSTR:

- seed 0: uniform 0.806/0.560/0.889, tilt_l8 0.576/0.508/0.847, tilt_l8_same 0.571/0.511/0.845
- seed 1: uniform 0.783/0.548/0.873, tilt_l8 0.564/0.512/0.856, tilt_l8_same 0.561/0.507/0.844
- seed 2: uniform 0.789/0.559/0.884, tilt_l8 0.565/0.513/0.852, tilt_l8_same 0.569/0.513/0.873

## default (3 seeds)

| config | joint AUC | DCR AUC | closer to member | TSTR | WD | TV |
|---|---|---|---|---|---|---|
| uniform@3000 | 0.644 ± 0.005 | 0.518 ± 0.006 | 0.569 | 0.746 ± 0.009 | 0.095 | 0.101 |
| uniform@9000 | 0.790 ± 0.009 | 0.540 ± 0.011 | 0.628 | 0.733 ± 0.012 | 0.085 | 0.071 |
| uniform@15000 | 0.864 ± 0.003 | 0.565 ± 0.008 | 0.658 | 0.735 ± 0.017 | 0.079 | 0.062 |
| tilt_l4 | 0.619 ± 0.008 | 0.518 ± 0.006 | 0.575 | 0.738 ± 0.004 | 0.121 | 0.115 |
| tilt_l8 | 0.545 ± 0.013 | 0.510 ± 0.005 | 0.550 | 0.734 ± 0.013 | 0.167 | 0.119 |
| tilt_l8_same | 0.548 ± 0.013 | 0.512 ± 0.006 | 0.546 | 0.740 ± 0.005 | 0.167 | 0.104 |

Stored results2 tilt_l8 (old index, same-data g): joint AUC 0.562, TSTR 0.751

Correlation of g_dev and g_same per seed: [0.998, 0.999, 0.999]

Per-seed joint AUC / DCR AUC / TSTR:

- seed 0: uniform 0.861/0.563/0.723, tilt_l8 0.559/0.505/0.725, tilt_l8_same 0.563/0.506/0.734
- seed 1: uniform 0.863/0.558/0.724, tilt_l8 0.527/0.507/0.752, tilt_l8_same 0.531/0.511/0.746
- seed 2: uniform 0.868/0.576/0.759, tilt_l8 0.548/0.517/0.725, tilt_l8_same 0.552/0.520/0.741