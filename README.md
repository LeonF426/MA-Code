# MA-Code

The earlier SSAM gradient-descent and ODE experiments remain in `main.py`,
`utils.py`, and the other original files. The projected stochastic examples
are in `projected_examples.py`.

## Run and configure

Edit `CONFIG` at the top of `projected_examples.py` and run the file directly
in PyCharm, or use command-line overrides:

```bash
python projected_examples.py
python projected_examples.py --example general_l3 --paint R_min projection
python -m unittest -v test_projected_examples
```

`example` selects one of the five cases below or `"all"`. `paint` selects
which radii are drawn; `paint=["R_min"]` shows only that radius and `paint=[]`
shows none. All radii are still computed. Each run writes an exact-moment
report to `plots/projected_examples/<example>.json` and one trajectory figure
to the PNG beside it.

## Data laws

All examples draw **fresh continuous samples** at every outer-batch position:

`X ~ N(0, Sigma_X)` and
`Y = beta @ X + c * (X[0]**2 - Sigma_X[0,0]) + epsilon`,
where `epsilon ~ N(0, noise_std**2)` is independent of `X`. The data
distribution is specified by the parameters of this law; the code stores no
finite pool of data atoms. `c=0` gives a linear conditional mean. `c>0` makes
the conditional mean nonlinear, so no exact linear teacher generates `Y`.

| Example | Network | `Sigma_X` | `beta` | `c` | Noise std. |
| --- | --- | --- | --- | --- | --- |
| `simple` | `L=2,d=1` | `[1]` | `[1]` | `0` | `0.2` |
| `legacy` | `L=2,d=1` | `[1]` | `[3.14159]` | `0` | `0.2` |
| `general_l2` | `L=2,d=1` | `[2.5]` | `[0.5]` | `0.2` | `0.3` |
| `general_l3` | `L=3,d=2` | `[[2/3,1/3],[1/3,2/3]]` | `[19/12,-5/12]` | `0.3` | `0.2` |
| `continuous_l3` | `L=3,d=4` | Diagonal `1`, off-diagonal `0.25` | `[1,-0.8,0.6,-0.4]` | `0.4` | `0.2` |

For `simple` and `legacy`, the population loss as a function of weights is
the original scalar objective plus the constant noise variance `0.04`;
the gradient and landscape contours otherwise agree with the original
`w_*` examples. The `beta` vector is the least-squares product target for
all five examples, even when the response is nonlinear.

Gaussian centered third moments give `b = E[XY] = Sigma_X @ beta`. Also
`E[Y**2] = beta @ Sigma_X @ beta + 2*c**2*Sigma_X[0,0]**2 + noise_std**2`.
Thus `Sigma_X`, `b`, and `E[Y**2]` are **analytical population values**, not
batch estimates. In particular, `general_l3` has `lambda_min=1/3` and
`b=(11/12,1/4)`; `continuous_l3` has `lambda_min=0.75`,
`b=(0.85,-0.5,0.55,-0.2)`, `R_min≈0.841`, and `R_max≈3.991`.

The JSON also reports `P_crit = ||b||/lambda_min`,
`P_min = min_{i:b_i != 0}|b_i|/||Sigma_X||_op`,
`R_min = sqrt(L)*P_min**(1/L)`, and
`R_max = sqrt(L*d)*P_crit**(1/L)`. `P_min` is the ratio inside the
predraft's definition of `R_min`. In the three scalar cases `R_min=R_max`.

## Iteration and plots

At step `k`, the outer batch contains
`N_k = ceil(32*(k+1)**0.4)` independently drawn data pairs by default.
Each pair gets `8` independent Gaussian parameter perturbations (inner
batch), producing the nested estimator `g_k`. The update projects
`theta[k] - alpha[k]*g_k` onto the centered ball of radius `r`, where
`alpha[k]=0.08/(k+1)**0.65`, `eta[k]=0.7/(k+1)**0.05`, and the default
`r=R_max+0.5`. Change these in `CONFIG`; the JSON records both the initial
and final outer batch sizes. The growing outer batch makes the batch-size
assumption `sum(alpha_k/N_k)<infinity` hold for these exponents, and the
mixed sum `sum(alpha_k*eta_k**(2L-2))` diverges for `L=2` and `L=3`.
The predraft also requires an upper bound on the step-size constant involving
the smoothness constant; that bound is **not** certified for these defaults.

For the scalar cases, the PNG shows exact regularized population-loss
contours at the final perturbation scale, the projected iterate path with
start/end points, and the selected parameter-space circles. For `general_l3`,
the four panels show the actual two-coordinate product trajectory on the
unregularized population loss, the full parameter norm and selected radii,
the exact regularized/unregularized population-loss gaps, and layer imbalance.
For `continuous_l3`, all four product coordinates are plotted against their
least-squares targets instead of showing an arbitrary two-coordinate slice;
the other three panels again show full norm, losses, and imbalance. In both
`L=3` cases the selected ball radii appear as thresholds on the **full** norm
plot; circles in product coordinates would not represent parameter balls.
