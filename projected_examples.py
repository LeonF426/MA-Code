"""Reproducible projected S-SAM examples for the diagonal linear network.

Run ``python projected_examples.py --example all --paint R_min R_max projection``.
Population moments and radii are computed analytically, never from a batch.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


# Edit this block to run experiments directly from PyCharm.
# Command-line options, when supplied, override the corresponding values.
CONFIG = {
    "example": "all",  # simple, legacy, general_l2, general_l3, continuous_l3, or all
    "paint": ["R_min", "R_max", "projection"],
    "steps": 1200,
    "outer_batch": 32,
    "inner_batch": 8,
    "eta0": 0.7,
    "alpha0": 0.08,
    "eta_decay": 0.1,
    "alpha_decay": 0.65,
    "radius": None,  # None means R_max + 0.5 for each example
    "seed": 42,
    "output_dir": Path("plots/projected_examples"),
}


@dataclass(frozen=True)
class DiscreteDistribution:
    name: str
    x: np.ndarray  # shape (number of atoms, d)
    y: np.ndarray  # shape (number of atoms,)
    probability: np.ndarray

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        y = np.asarray(self.y, dtype=float)
        p = np.asarray(self.probability, dtype=float)
        if x.ndim != 2 or y.shape != (len(x),) or p.shape != (len(x),):
            raise ValueError("Expected x=(atoms,d), y=(atoms,), probability=(atoms,).")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Data atoms must be finite.")
        if (p < 0).any() or not np.isclose(p.sum(), 1.0):
            raise ValueError("Probabilities must be nonnegative and sum to one.")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "probability", p)

    def sample(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        indices = rng.choice(len(self.y), size=n, p=self.probability)
        return self.x[indices], self.y[indices]

    def moments(self) -> tuple[np.ndarray, np.ndarray, float]:
        return (self.x.T @ (self.probability[:, None] * self.x),
                self.x.T @ (self.probability * self.y),
                float(self.probability @ self.y**2))

    def description(self) -> dict:
        return {"type": "finite support", "X_atoms": self.x.tolist(),
                "Y_atoms": self.y.tolist(), "probabilities": self.probability.tolist()}


@dataclass(frozen=True)
class GaussianNonlinearDistribution:
    """X ~ N(0,Sigma), Y = beta.X + c(X_1^2-Sigma_11) + independent noise."""

    name: str
    covariance: np.ndarray
    beta: np.ndarray
    curvature: float
    noise_std: float

    def sample(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.standard_normal((n, len(self.beta))) @ np.linalg.cholesky(self.covariance).T
        y = x @ self.beta + self.curvature * (x[:, 0] ** 2 - self.covariance[0, 0])
        y += self.noise_std * rng.standard_normal(n)
        return x, y

    def moments(self) -> tuple[np.ndarray, np.ndarray, float]:
        sigma = self.covariance
        b = sigma @ self.beta  # Gaussian centered third moments vanish.
        ey2 = (self.beta @ b + 2 * self.curvature**2 * sigma[0, 0]**2
               + self.noise_std**2)
        return sigma, b, float(ey2)

    def description(self) -> dict:
        return {"type": "continuous Gaussian nonlinear", "X_law": "N(0, covariance)",
                "covariance": self.covariance.tolist(), "linear_coefficient": self.beta.tolist(),
                "quadratic_coefficient": self.curvature, "noise_std": self.noise_std,
                "Y_formula": "beta @ X + curvature * (X[0]**2 - covariance[0,0]) + epsilon; epsilon independent Gaussian"}


@dataclass(frozen=True)
class Example:
    distribution: DiscreteDistribution | GaussianNonlinearDistribution
    initial: np.ndarray  # shape (L,d)

    @property
    def L(self) -> int:
        return self.initial.shape[0]

    @property
    def d(self) -> int:
        return self.initial.shape[1]


def examples() -> dict[str, Example]:
    # A Rademacher input gives X^2=1 exactly, matching the old scalar contours.
    def scalar(name: str, target: float) -> Example:
        return Example(
            DiscreteDistribution(name, np.array([[-1.0], [1.0]]),
                                 np.array([-target, target]), np.array([0.5, 0.5])),
            np.array([[0.0], [-1.0]]),
        )

    return {
        "simple": scalar("simple", 1.0),
        "legacy": scalar("legacy", 3.14159),
        # Y is not a multiple of X: there is positive irreducible squared loss.
        "general_l2": Example(
            DiscreteDistribution("general_l2", np.array([[-2.0], [-1.0], [1.0], [2.0]]),
                                 np.array([-1.0, 0.0, 1.0, 1.0]), np.full(4, 0.25)),
            np.array([[0.0], [-1.0]]),
        ),
        # Correlated features, nonzero b in both coordinates, and nonteacher labels.
        "general_l3": Example(
            DiscreteDistribution(
                "general_l3",
                np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.],
                          [1., 1.], [-1., -1.]]),
                np.array([2., -1., -1., 0., 2., -0.5]), np.full(6, 1 / 6),
            ),
            np.array([[-0.8, 0.3], [-0.8, 0.3], [0.8, -0.3]]),
        ),
        "continuous_l3": Example(
            GaussianNonlinearDistribution(
                "continuous_l3", 0.75 * np.eye(4) + 0.25 * np.ones((4, 4)),
                np.array([1.0, -0.8, 0.6, -0.4]), curvature=0.4, noise_std=0.2,
            ),
            np.array([[-0.8, 0.6, 0.5, -0.4],
                      [-0.8, 0.6, 0.5, -0.4],
                      [0.8, -0.6, 0.5, -0.4]]),
        ),
    }


def population_numbers(example: Example) -> dict:
    """Apply the predraft's Section 6 bounds to exact distribution moments.

    P_min names the ratio inside its definition of R_min. R_max is a radius:
    take the square root of the bound on ||theta||^2 in Lemma 6.4.
    """
    sigma, b, ey2 = example.distribution.moments()
    eigenvalues = np.linalg.eigvalsh(sigma)
    lam, sigma_op = float(eigenvalues[0]), float(eigenvalues[-1])
    if lam <= 0:
        raise ValueError("The input second-moment matrix must be positive definite.")
    nonzero = np.abs(b) > 1e-12
    if not nonzero.any():
        raise ValueError("R_min requires E[XY] != 0; choose another example.")
    p_min = float(np.min(np.abs(b[nonzero])) / sigma_op)
    p_crit = float(np.linalg.norm(b) / lam)
    L, d = example.L, example.d
    return {
        "L": L, "d": d,
        "Sigma_X": sigma.tolist(), "b_E_XY": b.tolist(),
        "E_Y_squared": ey2,
        "lambda_min": lam, "Sigma_operator_norm": sigma_op,
        "P_min": p_min, "P_crit": p_crit,
        "R_min": float(np.sqrt(L) * p_min ** (1 / L)),
        "R_max": float(np.sqrt(L * d) * p_crit ** (1 / L)),
        "least_squares_product": np.linalg.solve(sigma, b).tolist(),
    }


def population_loss(weights: np.ndarray, eta: float, numbers: dict) -> float | np.ndarray:
    """Exact Gaussian-perturbation average, also accepts a grid of weights."""
    w = np.asarray(weights)
    p = np.prod(w, axis=-2)
    sigma = np.asarray(numbers["Sigma_X"])
    b = np.asarray(numbers["b_E_XY"])
    base = numbers["E_Y_squared"] - 2 * np.sum(b * p, axis=-1)
    base = base + np.einsum("...i,ij,...j->...", p, sigma, p)
    sharpness = np.sum(np.diag(sigma) *
                       (np.prod(w**2 + eta**2, axis=-2) - p**2), axis=-1)
    return base + sharpness


def nested_gradient(weights: np.ndarray, eta: float,
                    data: DiscreteDistribution | GaussianNonlinearDistribution,
                    outer_batch: int, inner_batch: int,
                    rng: np.random.Generator) -> np.ndarray:
    """One g_k: independent Z_a, and independent xi_(a,s) for each Z_a."""
    if outer_batch < 1 or inner_batch < 1:
        raise ValueError("Both batch sizes must be positive.")
    x, y = data.sample(rng, outer_batch)
    perturbed = weights + eta * rng.standard_normal((outer_batch, inner_batch, *weights.shape))
    products = np.prod(perturbed, axis=2)
    residual = np.sum(products * x[:, None, :], axis=-1) - y[:, None]
    gradients = np.empty_like(perturbed)
    for layer in range(len(weights)):
        # Explicit product avoids division by zero at zero-valued weights.
        other = np.prod(np.delete(perturbed, layer, axis=2), axis=2)
        gradients[:, :, layer, :] = 2 * residual[:, :, None] * x[:, None, :] * other
    return gradients.mean(axis=(0, 1))


def project_ball(weights: np.ndarray, radius: float) -> np.ndarray:
    norm = np.linalg.norm(weights)
    return weights * min(1.0, radius / norm) if norm else weights.copy()


def projected_iteration(example: Example, numbers: dict, *, steps: int, outer_batch: int,
                        inner_batch: int, eta0: float, alpha0: float, radius: float,
                        seed: int) -> tuple[np.ndarray, int]:
    if steps < 1 or eta0 < 0 or alpha0 <= 0 or radius <= numbers["R_max"]:
        raise ValueError("Require steps >= 1, eta0 >= 0, alpha0 > 0, r > R_max.")
    if np.linalg.norm(example.initial) > radius:
        raise ValueError("Initial weights must lie in the projection ball.")
    rng = np.random.default_rng(seed)
    path = np.empty((steps + 1, *example.initial.shape))
    path[0] = example.initial
    projected_steps = 0
    for k in range(steps):
        eta_k = eta0 / (k + 1) ** CONFIG["eta_decay"]
        alpha_k = alpha0 / (k + 1) ** CONFIG["alpha_decay"]
        g_k = nested_gradient(path[k], eta_k, example.distribution,
                              outer_batch, inner_batch, rng)
        candidate = path[k] - alpha_k * g_k
        projected_steps += int(np.linalg.norm(candidate) > radius)
        path[k + 1] = project_ball(candidate, radius)
    return path, projected_steps


RADII = ("R_min", "R_max", "projection")


def plot_multilayer(example: Example, path: np.ndarray, numbers: dict, radius: float,
                    paint: tuple[str, ...] | list[str], filename: Path, eta0: float) -> None:
    """Use product space and exact full-parameter diagnostics; no parameter slice."""
    products = np.prod(path, axis=1)
    optimum = np.asarray(numbers["least_squares_product"])
    indices = np.arange(len(path))
    sigma = np.asarray(numbers["Sigma_X"])
    b = np.asarray(numbers["b_E_XY"])
    minimum_loss = numbers["E_Y_squared"] - b @ optimum
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_product, ax_norm, ax_loss, ax_balance = axes.flat
    if example.d == 2:
        # L(theta) is exactly a function of its two products: this is the
        # landscape traversed by the displayed product trajectory.
        lo = np.minimum(products.min(axis=0), optimum)
        hi = np.maximum(products.max(axis=0), optimum)
        padding = np.maximum((hi - lo) * .22, .15)
        x, y = np.meshgrid(np.linspace(lo[0] - padding[0], hi[0] + padding[0], 230),
                           np.linspace(lo[1] - padding[1], hi[1] + padding[1], 230))
        p = np.stack((x, y), axis=-1)
        gap = np.einsum("...i,ij,...j->...", p - optimum, sigma, p - optimum)
        ax_product.contourf(x, y, gap, levels=30, cmap="bone")
        ax_product.plot(products[:, 0], products[:, 1], color="#e3563f", lw=1.6)
        sampled = indices[::max(1, len(path) // 35)]
        dots = ax_product.scatter(products[sampled, 0], products[sampled, 1],
                                  c=sampled, cmap="plasma", s=17, zorder=3)
        fig.colorbar(dots, ax=ax_product, label="iteration k", fraction=.046)
        ax_product.scatter(*products[0], color="#56c575", edgecolors="black", s=70,
                           zorder=4, label="start")
        ax_product.scatter(*products[-1], color="#f6ce4b", edgecolors="black", s=70,
                           zorder=4, label="end")
        ax_product.scatter(*optimum, marker="*", color="white", edgecolors="black",
                           s=180, zorder=4, label="least-squares product")
        ax_product.set(xlabel=r"$p_1 = \prod_\ell w_{\ell,1}$",
                       ylabel=r"$p_2 = \prod_\ell w_{\ell,2}$",
                       title=r"Actual product path on $L(p)-\min L$")
        ax_product.legend(fontsize=8)
    else:
        # In four product dimensions, show all coordinates against their
        # exact targets instead of projecting onto a misleading loss slice.
        for i in range(example.d):
            line, = ax_product.plot(indices, products[:, i], label=fr"$p_{i+1}$")
            ax_product.axhline(optimum[i], color=line.get_color(), ls="--", lw=1)
        ax_product.set(xlabel="iteration k", ylabel="product coordinate",
                       title="All product coordinates (dashed: least-squares targets)")
        ax_product.legend(ncol=2, fontsize=8)

    norms = np.linalg.norm(path.reshape(len(path), -1), axis=1)
    ax_norm.plot(indices, norms, color="#e3563f", label=r"$\|\theta_k\|_2$")
    colors = {"R_min": "#4287c2", "R_max": "#ffab45", "projection": "#aa64bd"}
    for key in paint:
        value = radius if key == "projection" else numbers[key]
        ax_norm.axhline(value, color=colors[key],
                        linestyle="--" if key == "R_max" else (":" if key == "projection" else "-"),
                        label=f"{key} = {value:.3f}")
    ax_norm.set(xlabel="iteration k", ylabel=r"full $\|\theta_k\|_2$",
                title="Full parameter norm and selected ball radii")
    ax_norm.legend(fontsize=8)

    unregularized = np.asarray([population_loss(w, 0, numbers) for w in path])
    regularized = np.asarray([population_loss(w, eta0 / (k + 1) ** CONFIG["eta_decay"], numbers)
                              for k, w in enumerate(path)])
    ax_loss.plot(indices, np.maximum(unregularized - minimum_loss, 1e-12),
                 label=r"$L(\theta_k)-\min L$")
    ax_loss.plot(indices, np.maximum(regularized - minimum_loss, 1e-12),
                 label=r"$L_R(\eta_k,\theta_k)-\min L$")
    ax_loss.set_yscale("log")
    ax_loss.set(xlabel="iteration k", ylabel="population loss gap (log scale)",
                title="Exact population losses")
    ax_loss.legend(fontsize=8)

    imbalance = np.sum(np.diff(path**2, axis=1)**2, axis=(1, 2))
    ax_balance.plot(indices, imbalance, color="#497fbb")
    ax_balance.set(xlabel="iteration k", ylabel=r"$\sum_\ell\|W_{\ell+1}^2-W_\ell^2\|_F^2$",
                   title="Layer imbalance")
    fig.suptitle(f"{example.distribution.name}: L={example.L}, d={example.d}")
    fig.tight_layout()
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=170)
    plt.close(fig)


def plot_example(example: Example, path: np.ndarray, numbers: dict, radius: float,
                 paint: tuple[str, ...] | list[str], filename: Path, eta0: float) -> None:
    unknown = set(paint) - set(RADII)
    if unknown:
        raise ValueError(f"Unknown radii {sorted(unknown)}; choose from {RADII}.")
    if example.initial.size != 2:
        plot_multilayer(example, path, numbers, radius, paint, filename, eta0)
        return
    eta = eta0 / len(path) ** CONFIG["eta_decay"]
    xy = np.column_stack((path[:, 0, 0], path[:, 1, 0]))
    fig, ax = plt.subplots(figsize=(7, 6))
    displayed = [numbers[key] if key != "projection" else radius for key in paint]
    extent = max(1.2, np.abs(xy).max() * 1.2, *(v * 1.08 for v in displayed))
    grid = np.linspace(-extent, extent, 260)
    u, v = np.meshgrid(grid, grid)
    weights = np.stack((u, v), axis=-1)[..., :, None]
    contours = population_loss(weights, eta, numbers)
    ax.contourf(u, v, contours, 35, cmap="bone", alpha=0.9)
    product = numbers["least_squares_product"][0]
    ax.contour(u, v, u * v, levels=[product], colors=["#78d091"], linewidths=1)
    colors = {"R_min": "#4287c2", "R_max": "#ffab45", "projection": "#aa64bd"}
    for key in paint:
        value = radius if key == "projection" else numbers[key]
        # Only the scalar examples have a two-dimensional parameter ball.
        ax.add_patch(Circle((0, 0), value, fill=False, lw=2.6 if key == "R_min" else 1.6,
                            linestyle="--" if key == "R_max" else (":" if key == "projection" else "-"),
                            ec=colors[key], label=f"{key} = {value:.3f}"))
    ax.plot(xy[:, 0], xy[:, 1], color="#f25842", lw=1.6, label="projected iterates")
    markers = xy[::max(1, len(xy) // 30)]
    ax.scatter(markers[:, 0], markers[:, 1], s=8, color="#f25842", zorder=3)
    ax.scatter(*xy[0], s=60, c="#52c974", edgecolors="black", zorder=4, label="start")
    ax.scatter(*xy[-1], s=60, c="#ffdf62", edgecolors="black", zorder=4, label="end")
    ax.set(xlabel=r"$w_{1,1}$", ylabel=r"$w_{2,1}$", xlim=(-extent, extent),
           ylim=(-extent, extent), title=example.distribution.name)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=180)
    plt.close(fig)


def run_example(example: Example, output_dir: Path, *, paint: tuple[str, ...] | list[str],
                steps: int = 1200, outer_batch: int = 32, inner_batch: int = 8,
                eta0: float = 0.7, alpha0: float = 0.08, radius: float | None = None,
                seed: int = 42) -> dict:
    numbers = population_numbers(example)
    radius = radius if radius is not None else numbers["R_max"] + 0.5
    path, projected_steps = projected_iteration(
        example, numbers, steps=steps, outer_batch=outer_batch, inner_batch=inner_batch,
        eta0=eta0, alpha0=alpha0, radius=radius, seed=seed)
    name = example.distribution.name
    plot_example(example, path, numbers, radius, paint, output_dir / f"{name}.png",
                 eta0=eta0)
    report = {
        "example": name,
        "distribution": example.distribution.description(),
        "population": numbers, "projection_radius": radius,
        "paint": list(paint), "steps": steps, "outer_batch": outer_batch,
        "inner_batch": inner_batch, "seed": seed, "eta0": eta0, "alpha0": alpha0,
        "projected_steps": projected_steps, "last_weights": path[-1].tolist(),
        "last_product": np.prod(path[-1], axis=0).tolist(),
        "maximum_iterate_norm": float(np.linalg.norm(path.reshape(len(path), -1), axis=1).max()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=["all", *examples()], default=CONFIG["example"])
    parser.add_argument("--paint", nargs="*", choices=RADII, default=CONFIG["paint"],
                        help="Radii to draw; all values are computed regardless of this selection.")
    parser.add_argument("--steps", type=int, default=CONFIG["steps"])
    parser.add_argument("--outer-batch", type=int, default=CONFIG["outer_batch"])
    parser.add_argument("--inner-batch", type=int, default=CONFIG["inner_batch"])
    parser.add_argument("--eta0", type=float, default=CONFIG["eta0"])
    parser.add_argument("--alpha0", type=float, default=CONFIG["alpha0"])
    parser.add_argument("--radius", type=float, default=CONFIG["radius"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--output-dir", type=Path, default=CONFIG["output_dir"])
    args = parser.parse_args()
    selected = examples()
    if args.example != "all":
        selected = {args.example: selected[args.example]}
    for index, example in enumerate(selected.values()):
        report = run_example(example, args.output_dir, paint=args.paint, steps=args.steps,
                             outer_batch=args.outer_batch, inner_batch=args.inner_batch,
                             eta0=args.eta0, alpha0=args.alpha0, radius=args.radius,
                             seed=args.seed + index)
        numbers = report["population"]
        print(f"{report['example']}: lambda_min={numbers['lambda_min']:.6g}, "
              f"P_min={numbers['P_min']:.6g}, P_crit={numbers['P_crit']:.6g}, "
              f"R_min={numbers['R_min']:.6g}, R_max={numbers['R_max']:.6g}, "
              f"r={report['projection_radius']:.6g}; "
              f"projection active on {report['projected_steps']} steps")
        print(f"  {args.output_dir / (report['example'] + '.png')}")
        print(f"  {args.output_dir / (report['example'] + '.json')}")


if __name__ == "__main__":
    main()
