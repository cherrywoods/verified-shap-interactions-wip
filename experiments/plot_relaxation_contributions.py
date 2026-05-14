# Copyright 2025 David Boetius
"""Plot the contribution of the mask continuous relaxation to the value bounds.

For each of the Adult, Obesity, and German networks in ``experiments/resources``,
this script computes three half-ranges of the SHAP value function
``v(mask) = model(mask * sample + (1 - mask) * baseline)`` and renders them
side-by-side:

  - **CROWN-IBP** (dark green): a single-pass CROWN-IBP bound from fmx on the
    continuous mask box ``[0, 1]^n``.
  - **MILP** (light green): the *exact* value-function range over the same
    continuous mask box, computed via a mixed-integer linear program. Each
    ReLU is encoded with binary indicators and big-M constraints using
    CROWN-IBP pre-activation bounds; Gurobi solves to global optimality.
  - **Brute force** (purple): the exact range over discrete coalitions
    ``{0, 1}^n`` by enumeration.

Run with::

    python -m experiments.plot_relaxation_contributions
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import equinox as eqx
import gurobipy as gp
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from fmx import Box, crown_ibp
from gurobipy import GRB

from .datasets import load_dataset
from .models import MLP

RESOURCE_DIR = Path(__file__).parent / "resources"


@dataclass(frozen=True)
class DatasetSpec:
    title: str
    model_file: str
    dataset: str


SPECS = (
    DatasetSpec("Adult", "adult-mlp-32x2.eqx", "adult"),
    DatasetSpec("Obesity", "obesity-mlp-32x2.eqx", "obesity"),
    DatasetSpec("German", "german-mlp-8x1.eqx", "german"),
)


# ============================================================================
# Value function and three quantities to plot
# ============================================================================


def make_value_fn(model: MLP, sample: jax.Array, baseline: jax.Array, output: int):
    """Returns an unbatched ``v(mask) -> scalar`` value function."""
    sample = sample.astype(jnp.float32)
    baseline = baseline.astype(jnp.float32)
    out_dim = model.output_dim

    def value(mask: jax.Array) -> jax.Array:
        z = mask * sample + (1.0 - mask) * baseline
        y = model(z)
        if out_dim == 1:
            return jnp.squeeze(y)
        return y[output]

    return value


def brute_force_range(value_fn, n: int, batch_size: int = 65536):
    """Exact min/max of ``value_fn`` over the 2^n binary masks."""
    total = 1 << n
    batched_value = jax.jit(jax.vmap(value_fn))
    bits = jnp.arange(n, dtype=jnp.int32)
    lo, hi = jnp.array(jnp.inf), jnp.array(-jnp.inf)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        idx = jnp.arange(start, end, dtype=jnp.int32)
        masks = ((idx[:, None] >> bits[None, :]) & 1).astype(jnp.float32)
        out = batched_value(masks)
        lo = jnp.minimum(lo, jnp.min(out))
        hi = jnp.maximum(hi, jnp.max(out))
    return float(lo), float(hi)


def crown_ibp_range(value_fn, n: int):
    """Single-pass CROWN-IBP bound on ``value_fn`` over [0, 1]^n."""
    in_box = Box(jnp.zeros(n, dtype=jnp.float32), jnp.ones(n, dtype=jnp.float32))
    lb, ub = crown_ibp(value_fn)(in_box).concrete
    return float(jnp.ravel(lb)[0]), float(jnp.ravel(ub)[0])


# ============================================================================
# MILP encoding with CROWN-IBP pre-activation bounds
# ============================================================================


def _num_relus(model: MLP) -> int:
    return sum(1 for layer in model.layers if layer is jax.nn.relu)


def _linear_layers(model: MLP) -> list[eqx.nn.Linear]:
    return [layer for layer in model.layers if isinstance(layer, eqx.nn.Linear)]


def _preact_fn(model: MLP, sample: jax.Array, baseline: jax.Array, relu_idx: int):
    """Build the unbatched function mapping ``mask`` to the pre-activation of
    the ``relu_idx``-th ReLU (1-indexed). For 2-hidden-layer MLPs, ``relu_idx``
    ranges over ``{1, 2}``."""
    target = 2 * (relu_idx - 1)  # index of relu_idx-th Linear layer in model.layers

    def f(mask):
        z = mask * sample + (1.0 - mask) * baseline
        x = model.input_norm(z)
        for i, layer in enumerate(model.layers):
            z = layer(x)
            if model.residual_connection == "True":
                x = z + x
            else:
                x = z
            if i == target:
                return x
        raise AssertionError("relu_idx out of range")

    return f


def crown_ibp_preact_bounds(
    model: MLP, sample: jax.Array, baseline: jax.Array, n: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a list of ``(l, u)`` CROWN-IBP pre-activation bounds, one entry
    per ReLU layer in the model."""
    bounds = []
    in_box = Box(jnp.zeros(n, dtype=jnp.float32), jnp.ones(n, dtype=jnp.float32))
    for k in range(1, _num_relus(model) + 1):
        f = _preact_fn(model, sample, baseline, k)
        lb, ub = crown_ibp(f)(in_box).concrete
        bounds.append(
            (np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64))
        )
    return bounds


def milp_range(
    model: MLP,
    sample: jax.Array,
    baseline: jax.Array,
    output: int,
    preact_bounds: list[tuple[np.ndarray, np.ndarray]],
    *,
    silent: bool = True,
):
    """Solve for the exact min and max of the value function over [0, 1]^n
    using a MILP encoding with the given pre-activation bounds."""
    sample_np = np.asarray(sample, dtype=np.float64)
    baseline_np = np.asarray(baseline, dtype=np.float64)
    n = sample_np.shape[0]
    mu_in = np.asarray(model.input_norm.mean, dtype=np.float64)
    sigma_in = np.asarray(model.input_norm.std, dtype=np.float64)
    mu_out = np.asarray(model.output_norm.mean, dtype=np.float64)
    sigma_out = np.asarray(model.output_norm.std, dtype=np.float64)

    linears = _linear_layers(model)
    Ws = [np.asarray(l.weight, dtype=np.float64) for l in linears]
    bs = [np.asarray(l.bias, dtype=np.float64) for l in linears]

    # Build the affine map (mask -> input to first linear layer):
    #   y_i = mask_i * (sample_i - baseline_i) / sigma_i + (baseline_i - mu_i) / sigma_i
    c1 = (sample_np - baseline_np) / sigma_in  # shape (n,)
    c2 = (baseline_np - mu_in) / sigma_in  # shape (n,)

    def solve(sense):
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0 if silent else 1)
        env.start()
        m = gp.Model(env=env)

        mask = m.addMVar(n, lb=0.0, ub=1.0, name="mask")

        # First pre-activation: h_1 = W_1 @ y + b_1, y_i affine in mask_i
        # h_1 = W_1 @ (c1 * mask + c2) + b_1
        #     = (W_1 * c1[None, :]) @ mask + W_1 @ c2 + b_1
        A = Ws[0] * c1[None, :]
        c = Ws[0] @ c2 + bs[0]

        prev_a = None  # post-activation of previous ReLU layer
        for k, (l_k, u_k) in enumerate(preact_bounds):
            hidden = l_k.shape[0]
            # numerical safety: clamp infinitesimal mismatches
            l_k = np.minimum(l_k, u_k)
            h = m.addMVar(hidden, lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"h{k}")
            if k == 0:
                m.addConstr(h == A @ mask + c)
            else:
                m.addConstr(h == Ws[k] @ prev_a + bs[k])

            # ReLU big-M with the (l, u) bracket
            a = m.addMVar(hidden, lb=0.0, ub=np.maximum(u_k, 0.0), name=f"a{k}")
            z = m.addMVar(hidden, vtype=GRB.BINARY, name=f"z{k}")
            for j in range(hidden):
                if u_k[j] <= 0.0:
                    m.addConstr(a[j] == 0.0)
                elif l_k[j] >= 0.0:
                    m.addConstr(a[j] == h[j])
                else:
                    m.addConstr(a[j] >= h[j])
                    m.addConstr(a[j] <= u_k[j] * z[j])
                    m.addConstr(a[j] <= h[j] - l_k[j] * (1 - z[j]))
            prev_a = a

        # Final linear (no activation). Output logits = W_L @ prev_a + b_L
        out_lin = Ws[-1] @ prev_a + bs[-1]
        # Apply output_norm: out = out_lin * sigma_out + mu_out, pick scalar
        if mu_out.ndim == 0:
            objective_lin = out_lin[0] * float(sigma_out) + float(mu_out)
        else:
            objective_lin = out_lin[output] * float(sigma_out[output]) + float(
                mu_out[output]
            )

        m.setObjective(objective_lin, sense)
        m.optimize()
        if m.status != GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi did not solve to optimality: status {m.status}")
        return float(m.ObjVal)

    lo = solve(GRB.MINIMIZE)
    hi = solve(GRB.MAXIMIZE)
    return lo, hi


# ============================================================================
# Orchestration
# ============================================================================


def compute_for_dataset(
    spec: DatasetSpec, sample_idx: int, baseline: str, output: int
) -> dict:
    print(f"\n=== {spec.title} ({spec.model_file}) ===", flush=True)
    model = MLP.load(str(RESOURCE_DIR / spec.model_file))
    model = eqx.nn.inference_mode(model)
    n = model.input_dim

    data, _ = load_dataset(spec.dataset)
    sample = jnp.asarray(data[sample_idx], dtype=jnp.float32)
    if baseline == "zero":
        baseline_arr = jnp.zeros_like(sample)
    elif baseline == "mean":
        baseline_arr = jnp.asarray(data.mean(axis=0), dtype=jnp.float32)
    else:
        raise ValueError(f"unknown baseline: {baseline}")

    value_fn = make_value_fn(model, sample, baseline_arr, output)
    fx = float(value_fn(jnp.ones((n,), dtype=jnp.float32)))
    f0 = float(value_fn(jnp.zeros((n,), dtype=jnp.float32)))
    print(f"  n={n}, v(1)={fx:.6f}, v(0)={f0:.6f}", flush=True)

    t0 = perf_counter()
    bf_lo, bf_hi = brute_force_range(value_fn, n)
    bf_half = (bf_hi - bf_lo) / 2.0
    print(
        f"  brute-force [{bf_lo:.6f}, {bf_hi:.6f}]  half={bf_half:.6f}"
        f"  ({perf_counter() - t0:.2f}s)",
        flush=True,
    )

    t0 = perf_counter()
    ci_lo, ci_hi = crown_ibp_range(value_fn, n)
    ci_half = (ci_hi - ci_lo) / 2.0
    print(
        f"  CROWN-IBP   [{ci_lo:.6f}, {ci_hi:.6f}]  half={ci_half:.6f}"
        f"  ({perf_counter() - t0:.2f}s)",
        flush=True,
    )

    t0 = perf_counter()
    preact_bounds = crown_ibp_preact_bounds(model, sample, baseline_arr, n)
    milp_lo, milp_hi = milp_range(model, sample, baseline_arr, output, preact_bounds)
    milp_half = (milp_hi - milp_lo) / 2.0
    print(
        f"  MILP (exact) [{milp_lo:.6f}, {milp_hi:.6f}]  half={milp_half:.6f}"
        f"  ({perf_counter() - t0:.2f}s)",
        flush=True,
    )

    eps = 1e-3
    assert milp_half + eps >= bf_half, (
        f"{spec.title}: MILP bound tighter than brute force "
        f"({milp_half} vs {bf_half}) — this is unsound"
    )
    assert ci_half + eps >= milp_half, (
        f"{spec.title}: CROWN-IBP tighter than MILP "
        f"({ci_half} vs {milp_half}) — this is unsound"
    )

    return {
        "title": spec.title,
        "brute_force": (bf_lo, bf_hi),
        "crown_ibp": (ci_lo, ci_hi),
        "milp": (milp_lo, milp_hi),
        # The total SHAP attribution magnitude — sum of all feature
        # contributions equals f(sample) - f(baseline).
        "attribution": abs(fx - f0),
    }


def plot(results: list[dict], out_file: Path, *, normalize: bool = True):
    fig, axes = plt.subplots(1, len(results), figsize=(3.5 * len(results), 4.2))
    if len(results) == 1:
        axes = [axes]

    teal = "#2c8b8a"
    light_green = "#7bb53e"
    purple = "#8076c0"

    for ax, r in zip(axes, results, strict=True):
        ci_half = (r["crown_ibp"][1] - r["crown_ibp"][0]) / 2.0
        milp_half = (r["milp"][1] - r["milp"][0]) / 2.0
        bf_half = (r["brute_force"][1] - r["brute_force"][0]) / 2.0
        if normalize:
            scale = r["attribution"]
            if scale <= 0:
                raise ValueError(
                    f"{r['title']}: |v(1) - v(0)| is zero, cannot normalize"
                )
            ci_half, milp_half, bf_half = (
                ci_half / scale,
                milp_half / scale,
                bf_half / scale,
            )

        x = [r["title"]]
        ax.bar(
            x,
            [ci_half],
            color=teal,
            zorder=1,
            label="Half-Range of CROWN-IBP Bounds",
        )
        ax.bar(
            x,
            [milp_half],
            color=light_green,
            zorder=2,
            label="Half-Range of Value Function over Continuous Relaxation",
        )
        ax.bar(
            x,
            [bf_half],
            color=purple,
            zorder=3,
            label="Half-Range of Value Function over Coalitions",
        )
        ax.set_title(r["title"])
        ax.set_ylim(bottom=0)
        ax.margins(x=0.3)

    if normalize:
        axes[0].set_ylabel(r"Half-range $/\ |v(1) - v(0)|$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=1,
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    print(f"\nWrote {out_file}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--baseline", choices=["zero", "mean"], default="zero")
    parser.add_argument("--output-feature", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "relaxation_contributions.png",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Plot raw half-ranges instead of dividing by |v(1) - v(0)|.",
    )
    args = parser.parse_args()

    results = [
        compute_for_dataset(spec, args.sample_index, args.baseline, args.output_feature)
        for spec in SPECS
    ]
    plot(results, args.out, normalize=not args.no_normalize)


if __name__ == "__main__":
    main()
