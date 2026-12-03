# MA-Code

This repository contains the earlier SSAM gradient-descent and ODE plots in
`main.py`, `utils.py`, and the other experiment files. Their existing entry
points are unchanged.

## Projected S-SAM examples

Edit the `CONFIG` dictionary near the top of `projected_examples.py` to choose
examples, radii to paint, step count, batch sizes, schedules, radius, seed,
and output directory. Run `projected_examples.py` directly in PyCharm, or
run from the repository root (with the dependencies in `pyproject.toml`):

```bash
python projected_examples.py
python projected_examples.py --example general_l3 --paint R_min
python projected_examples.py --example continuous_l3 --paint R_max projection
python projected_examples.py --example legacy --paint R_min R_max projection
python -m unittest -v test_projected_examples
```

Command-line options override `CONFIG`. `paint=["R_min"]` shows only that
radius, and `paint=[]` shows none. All numerical values are calculated and
written to `<output_dir>/<example>.json` in every run; a PNG is saved beside
it. The Python API likewise accepts, for example,
`run_example(examples()["simple"], Path("plots/projected_examples"),
paint=["R_min"])`.

The five examples currently available are:

| Name | Layers and coordinates | Exact distribution |
| --- | --- | --- |
| `simple` | `L=2, d=1` | `X=±1` equiprobably, `Y=X` |
| `legacy` | `L=2, d=1` | `X=±1` equiprobably, `Y=3.14159 X`; same `w_*` and population objective as the original plots |
| `general_l2` | `L=2, d=1` | Four equally likely atoms `(X,Y)=(-2,-1),(-1,0),(1,1),(2,1)`; no exact linear teacher |
| `general_l3` | `L=3, d=2` | Six equally likely atoms listed below; correlated input coordinates and no exact linear teacher |
| `continuous_l3` | `L=3, d=4` | Correlated Gaussian inputs, nonlinear response, and independent Gaussian response noise |

Each run creates one `<example>.png` and one `<example>.json` in the configured
output directory. For the three scalar examples, the PNG contains a contour
plot of the exact population loss at the final perturbation scale, the complete
projected stochastic iterate path (with marked start, end, and intermediate
points), and the selected circles centered at zero. The `projection` circle
has radius `r`. The green contour indicates the least-squares product.

For `general_l3`, the four panels show: (1) the **actual** product vector
`p(theta_k)` on the unregularized population loss `L(p)` in two product
coordinates, colored by iteration, together with the least-squares product;
(2) the norm of the **full six-dimensional parameter** against the selected
ball radii; (3) the unregularized and regularized population loss gaps above
the least-squares minimum; and (4) squared layer imbalance. The path really
does lie on the unregularized product-space landscape. The regularized loss
also depends on the individual factors, so it is shown as a time series.
These product coordinates are not parameter coordinates: parameter-space
balls are represented by thresholds on the full norm panel, not by circles
on the product plot.
Its six `(X,Y)` atoms, each with probability `1/6`, are
`((1,0),2)`, `((0,1),-1)`, `((-1,0),-1)`, `((0,-1),0)`,
`((1,1),2)`, and `((-1,-1),-0.5)`. These give
`Sigma_X = [[2/3,1/3],[1/3,2/3]]`, `E[XY] = (11/12,1/4)`,
and `lambda_min = 1/3` exactly.

For `continuous_l3` (`d=4`), a four-dimensional product vector has no
faithful two-dimensional loss contour. The first panel instead tracks **all
four** product coordinates against their least-squares targets (dashed
lines); the other three panels retain the full norm, exact losses, and
imbalance. The JSON records distribution parameters, analytical population
moments and bounds, configuration, and final result.

The continuous dataset is sampled independently at each outer draw:
`X ~ N(0, Sigma_X)` with diagonal entries 1 and off-diagonal entries 0.25,
and `Y = beta @ X + 0.4 * (X[0]**2 - 1) + epsilon` where
`beta=(1, -0.8, 0.6, -0.4)` and independent `epsilon ~ N(0, 0.2**2)`.
Its nonlinear term means there is no exact linear teacher for `Y`.
The Gaussian identities give **exact** `Sigma_X`, `E[XY] = Sigma_X @ beta
= (0.85, -0.5, 0.55, -0.2)`, and `E[Y**2] = 2.02`; the code computes
`lambda_min = 0.75`, `||Sigma_X||_op = 1.75`, `P_min = 0.2/1.75`,
`P_crit = ||E[XY]||/0.75`, `R_min ≈ 0.841`, and `R_max ≈ 3.991`.
All moments exist. No finite-sample estimate of these bounds is needed.

The implementation uses the nested estimator from the predraft: it draws
`N=32` independent data samples and `b=8` independent Gaussian parameter
perturbations **per data sample** by default. Each step applies
`theta[k+1] = project_ball(theta[k] - alpha[k] * g[k], r)`, with
`alpha[k]=0.08/(k+1)^0.65` and `eta[k]=0.7/(k+1)^0.1`. The initial values can
also be overridden through command-line flags; the decay exponents are in
`CONFIG`. The default is 1200 steps and a fixed random seed.
The default projection radius is `r = R_max + 0.5`. The JSON records whether
projection was active on any step and the largest full parameter norm.
These defaults illustrate the iteration, but do not certify every convergence
assumption in the predraft: in particular, the fixed outer batch size does
not satisfy its summability condition, and the default eta decay does not
meet the predraft's mixed-sum condition for `L=3`.

Population quantities are obtained from the **distribution**, not from the
training batch: `Sigma_X = E[XX^T]`, `b = E[XY]`,
`lambda_min = lambda_min(Sigma_X)`, `P_crit = ||b||/lambda_min`, and
`P_min = min_{i:b_i != 0}|b_i|/||Sigma_X||_op`. Here `P_min` names the ratio
inside the predraft's definition of `R_min`; it is not an additional assumption.
The plotted radii use
`R_min = sqrt(L) * P_min^(1/L)` and
`R_max = sqrt(L*d) * P_crit^(1/L)` (the square root of the bound on the
**squared** parameter norm). For all three scalar examples these two radii
coincide exactly; selecting both draws two styles on the same circle.

