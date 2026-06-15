# Copyright 2025 David Boetius
"""Scaling comparison: exact enumeration (shapiq) vs. our branch-and-bound.

For each tabular dataset with input dimension ``n <= --max-n`` this compares the
resources needed to compute an interaction index (SII / STII):

  * **Exact enumeration** (shapiq ``ExactComputer``) is ``O(2^n)`` in both time
    and memory, so it is only feasible for small ``n`` and fails hard (timeout /
    out-of-memory) beyond a wall.
  * **Our BaB** streams the coalition lattice in fixed ``batch_size`` chunks
    (memory ~ ``batch_size``), returning sound anytime bounds at any ``n``; it
    converges to the exact values for small ``n`` and degrades gracefully to
    (loose) certified bounds for large ``n``.

Each (method, dataset) runs in an isolated subprocess so peak memory is measured
cleanly and exact's OOM/timeout does not abort the sweep. A few fixed target
coalitions per order keep BaB's per-target cost constant, isolating the
input-size (``n``) axis.

Usage:
    python -m experiments.tabular.scaling_comparison              # full sweep
    python -m experiments.tabular.scaling_comparison --worker bab --model ...  # one run
"""

import argparse
import glob
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCE_DIR = REPO_ROOT / "experiments" / "resources"
local_output_dir = Path(__file__).parent / "output"

# Vision / non-MLP prefixes to exclude when scanning for tabular models.
_NON_TABULAR = ("cnn", "mnist", "cifar", "gtsrb", "nih", "resnet")


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KiB -> MiB


def fixed_coalitions(order: int, n: int) -> list[list[tuple[int, ...]]]:
    """A few fixed target coalitions of size ``order`` (isolates the n axis)."""
    groups = [(0, 1), (2, 3), (4, 5)] if order == 2 else [(0, 1, 2), (3, 4, 5)]
    return [[(i,) for i in g] for g in groups if max(g) < n]


# --------------------------------------------------------------------------- #
# Worker: build the value function and run a single method.
# --------------------------------------------------------------------------- #
def build_value_function(
    model_path: str, dataset: str, input_idx: int, out_feature: int
):
    from shap_bounds import baseline_value

    from ..datasets import load_dataset
    from ..models import MLP

    model = jax.vmap(eqx.nn.inference_mode(MLP.load(model_path)), axis_name="batch")
    data, _ = load_dataset(dataset)
    x = jnp.asarray(data[input_idx])
    value_fn = baseline_value(model, x, jnp.zeros_like(x), out_feature)
    return value_fn, int(np.prod(x.shape))


def run_worker(args) -> None:
    value_fn, n = build_value_function(
        args.model, args.dataset, args.input, args.output_feature
    )
    coalitions = fixed_coalitions(args.order, n)
    out = {
        "dataset": args.dataset,
        "n": n,
        "method": args.worker,
        "index": args.index,
        "order": args.order,
    }
    try:
        if args.worker == "exact":
            from ..interactionlib import exact_interaction_values

            t0 = time.perf_counter()
            exact_interaction_values(value_fn, n, args.index, args.order, coalitions)
            out |= {
                "ok": True,
                "time": time.perf_counter() - t0,
                "peak_rss_mb": peak_rss_mb(),
            }
        else:
            from shap_bounds import multi_moebius_bab, multi_sii_bab, multi_stii_bab

            fn = {
                "moebius": multi_moebius_bab,
                "sii": multi_sii_bab,
                "stii": multi_stii_bab,
            }[args.index]
            gen = (
                fn(
                    value_fn,
                    jnp.ones(n),
                    args.order,
                    coalitions,
                    batch_size=args.batch_size,
                    log=False,
                )
                if args.index == "stii"
                else fn(
                    value_fn,
                    jnp.ones(n),
                    coalitions,
                    batch_size=args.batch_size,
                    log=False,
                )
            )
            t0 = time.perf_counter()
            last, iters = None, 0
            for box in gen:
                last, iters = box, iters + 1
                if time.perf_counter() - t0 > args.budget:
                    break
            lb, ub = np.asarray(last[0]), np.asarray(last[1])
            out |= {
                "ok": True,
                "time": time.perf_counter() - t0,
                "peak_rss_mb": peak_rss_mb(),
                "gap": float(np.max(ub - lb)),
                "converged": bool(np.allclose(lb, ub, atol=1e-4)),
                "iters": iters,
                "batch_size": args.batch_size,
            }
    except MemoryError:
        out |= {"ok": False, "reason": "MemoryError", "peak_rss_mb": peak_rss_mb()}
    print("RESULT", json.dumps(out))


# --------------------------------------------------------------------------- #
# Driver: discover datasets, spawn workers, collect results.
# --------------------------------------------------------------------------- #
def discover_models(max_n: int) -> list[tuple[str, str, int]]:
    """Return (dataset, model_path, n) for one tabular MLP per dataset, n <= max_n."""
    found: dict[str, tuple[str, int]] = {}
    for path in sorted(glob.glob(str(RESOURCE_DIR / "*-mlp-*.eqx"))):
        dataset = re.sub(r"-mlp-.*", "", os.path.basename(path))
        if dataset in found or any(k in dataset for k in _NON_TABULAR):
            continue
        from ..models import MLP

        leaves = [
            x
            for x in jax.tree_util.tree_leaves(MLP.load(path))
            if hasattr(x, "shape") and x.ndim == 2
        ]
        n = leaves[0].shape[1]
        if n <= max_n:
            found[dataset] = (path, n)
    return sorted(((d, p, n) for d, (p, n) in found.items()), key=lambda r: r[2])


def spawn_worker(
    method: str,
    dataset: str,
    model: str,
    index: str,
    order: int,
    batch_size: int,
    budget: float,
    timeout: float,
) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "experiments.tabular.scaling_comparison",
        "--worker",
        method,
        "--model",
        model,
        "--dataset",
        dataset,
        "--index",
        index,
        "--order",
        str(order),
        "--batch-size",
        str(batch_size),
        "--budget",
        str(budget),
    ]
    env = os.environ | {"PYTHONPATH": str(REPO_ROOT)}
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO_ROOT, env=env
        )
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                return json.loads(line[len("RESULT ") :])
        return {
            "dataset": dataset,
            "method": method,
            "index": index,
            "order": order,
            "ok": False,
            "reason": "no result (crash/OOM)",
        }
    except subprocess.TimeoutExpired:
        return {
            "dataset": dataset,
            "method": method,
            "index": index,
            "order": order,
            "ok": False,
            "reason": "timeout",
        }


def run_driver(args) -> None:
    import pandas as pd

    models = discover_models(args.max_n)
    orders = [int(o) for o in args.orders.split(",")]
    out_dir = local_output_dir / "scaling_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.out) if args.out else out_dir / "results.csv"

    print(
        f"Found {len(models)} tabular datasets with n <= {args.max_n}; "
        f"index={args.index}, orders={orders}, batch_size={args.batch_size}"
    )
    rows = []
    for dataset, model, n in models:
        for order in orders:
            for method in ("exact", "bab"):
                if method == "exact" and n > args.exact_max_n:
                    row = {
                        "dataset": dataset,
                        "n": n,
                        "method": "exact",
                        "index": args.index,
                        "order": order,
                        "ok": False,
                        "reason": "infeasible (2^n)",
                    }
                else:
                    timeout = (
                        args.exact_timeout if method == "exact" else args.bab_timeout
                    )
                    budget = 0.0 if method == "exact" else args.bab_budget
                    row = spawn_worker(
                        method,
                        dataset,
                        model,
                        args.index,
                        order,
                        args.batch_size,
                        budget,
                        timeout,
                    )
                    row.setdefault("n", n)
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_file, index=False)  # checkpoint each run
                print(
                    f"  {dataset:24s} n={n:3d} k={order} {method:5s} -> "
                    + (
                        f"ok time={row.get('time', 0):.1f}s mem={row.get('peak_rss_mb', 0):.0f}MB "
                        f"gap={row.get('gap', float('nan')):.2e} conv={row.get('converged', '-')}"
                        if row.get("ok")
                        else f"FAIL ({row.get('reason')})"
                    )
                )
    print(f"\nResults written to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["exact", "bab"], default=None)
    # worker args
    parser.add_argument("--model", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--input", type=int, default=0)
    parser.add_argument("--output-feature", type=int, default=0)
    parser.add_argument("--budget", type=float, default=45.0)
    # shared
    parser.add_argument("--index", type=str, default="sii")
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8192)
    # driver args
    parser.add_argument("--orders", type=str, default="2,3")
    parser.add_argument("--max-n", type=int, default=100)
    parser.add_argument("--exact-max-n", type=int, default=24)
    parser.add_argument("--exact-timeout", type=float, default=90.0)
    parser.add_argument("--bab-budget", type=float, default=45.0)
    parser.add_argument("--bab-timeout", type=float, default=120.0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
    else:
        run_driver(args)


if __name__ == "__main__":
    main()
