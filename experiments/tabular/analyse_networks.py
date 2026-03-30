# Copyright 2025 David Boetius
"""Analyse network and dataset statistics for tabular MLP models."""

import argparse
from pathlib import Path
from functools import partial
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from ..datasets import load_dataset
from ..models import MLP


# ---------------------------------------------------------------------------
# Dataset statistics
# Each function takes a numpy array of shape (n_samples, n_features) and
# returns a dict of {column_name: value}.  Add new functions and register
# them in DATASET_STAT_FNS to extend the analysis.
# ---------------------------------------------------------------------------


def _stat_std(data: np.ndarray) -> dict[str, float]:
    """Maximum standard deviation across features."""
    return {"dataset_std_max": float(np.std(data, axis=0).max())}


def _stat_skewness(data: np.ndarray) -> dict[str, float]:
    """Maximum absolute skewness across features."""
    return {
        "dataset_skewness_max_abs": float(np.abs(scipy_stats.skew(data, axis=0)).max())
    }


def _stat_kurtosis(data: np.ndarray) -> dict[str, float]:
    """Maximum excess kurtosis across features."""
    return {"dataset_kurtosis_max": float(scipy_stats.kurtosis(data, axis=0).max())}


def _stat_feature_correlation(data: np.ndarray) -> dict[str, float]:
    """Summary statistics of pairwise feature correlations (absolute values)."""
    if data.shape[1] < 2:
        return {
            "feature_corr_mean": 0.0,
            "feature_corr_max": 0.0,
            "feature_corr_std": 0.0,
        }
    corr = np.corrcoef(data, rowvar=False)
    # Extract upper triangle (excluding diagonal)
    triu_idx = np.triu_indices_from(corr, k=1)
    abs_corrs = np.abs(corr[triu_idx])
    return {
        "feature_corr_mean": float(abs_corrs.mean()),
        "feature_corr_max": float(abs_corrs.max()),
        "feature_corr_std": float(abs_corrs.std()),
    }


# Registry of dataset statistics: list of (label, fn(data) -> dict).
DATASET_STAT_FNS: list[tuple[str, Callable[[np.ndarray], dict]]] = [
    ("std", _stat_std),
    ("skewness", _stat_skewness),
    ("kurtosis", _stat_kurtosis),
    ("feature_correlation", _stat_feature_correlation),
]


# ---------------------------------------------------------------------------
# Network statistics
# Each function takes an MLP and a numpy data array and returns a dict.
# Add new functions and register them in NETWORK_STAT_FNS to extend.
# ---------------------------------------------------------------------------


def _stat_unstable_relus(model: MLP, data: np.ndarray) -> dict[str, int]:
    """Count unstable ReLU neurons across the network on the full dataset."""
    jax_data = jnp.array(data)
    return {"unstable_relus": model.count_unstable_relus(jax_data)}


def _stat_lipschitz(
    model: MLP, data: np.ndarray, n_lipschitz_samples: int | None = None
) -> dict[str, float]:
    """Estimate the Lipschitz constant via max ||f(x)-f(y)|| / ||x-y|| over sample pairs.

    Randomly selects *n_lipschitz_samples* pairs from *data* and computes the
    maximum ratio of output distance to input distance.  When
    *n_lipschitz_samples* is ``None``, all unique consecutive pairs are used.
    """
    n = len(data)
    if n_lipschitz_samples is None:
        # Use all consecutive pairs
        idx_a = np.arange(n - 1)
        idx_b = np.arange(1, n)
    else:
        rng = np.random.default_rng(42)
        idx_a = rng.integers(0, n, size=n_lipschitz_samples)
        idx_b = rng.integers(0, n, size=n_lipschitz_samples)
        # Avoid identical pairs
        same = idx_a == idx_b
        idx_b[same] = (idx_b[same] + 1) % n

    x = jnp.array(data[idx_a])
    y = jnp.array(data[idx_b])

    inference_model = eqx.nn.inference_mode(model)
    fx = jax.vmap(inference_model)(x)
    fy = jax.vmap(inference_model)(y)

    input_dists = jnp.linalg.norm(x - y, axis=-1)
    output_dists = jnp.linalg.norm(fx - fy, axis=-1)
    ratios = output_dists / input_dists

    return {"lipschitz_estimate": float(ratios.max())}


# ---------------------------------------------------------------------------
# Output statistics
# Each function takes an MLP, a numpy data array, and the output index, and
# returns a dict.  Add new functions and register them in OUTPUT_STAT_FNS.
# ---------------------------------------------------------------------------


def _model_output(model: MLP, data: np.ndarray, output: int) -> np.ndarray:
    """Run the model on *data* and return the selected output as a 1-D numpy array."""
    inference_model = eqx.nn.inference_mode(model)
    out = jax.vmap(inference_model)(jnp.array(data))
    return np.asarray(out[..., output])


def _stat_output_std(
    model: MLP, data: np.ndarray, output: int
) -> dict[str, float]:
    """Standard deviation of the model output."""
    y = _model_output(model, data, output)
    return {"output_std": float(np.std(y))}


def _stat_output_skewness(
    model: MLP, data: np.ndarray, output: int
) -> dict[str, float]:
    """Absolute skewness of the model output."""
    y = _model_output(model, data, output)
    return {"output_skewness_abs": float(np.abs(scipy_stats.skew(y)))}


def _stat_output_kurtosis(
    model: MLP, data: np.ndarray, output: int
) -> dict[str, float]:
    """Excess kurtosis of the model output."""
    y = _model_output(model, data, output)
    return {"output_kurtosis": float(scipy_stats.kurtosis(y))}


def _stat_output_r2(
    model: MLP, data: np.ndarray, output: int
) -> dict[str, float]:
    """R² from a linear regression of features to the model output."""
    from sklearn.linear_model import LinearRegression

    y = _model_output(model, data, output)
    reg = LinearRegression().fit(data, y)
    return {"output_r2": float(reg.score(data, y))}


# Registry of output statistics: list of (label, fn(model, data, output) -> dict).
OUTPUT_STAT_FNS: list[tuple[str, Callable[[MLP, np.ndarray, int], dict]]] = [
    ("output_std", _stat_output_std),
    ("output_skewness", _stat_output_skewness),
    ("output_kurtosis", _stat_output_kurtosis),
    ("output_r2", _stat_output_r2),
]


# Registry of network statistics: list of (label, fn(model, data) -> dict).
NETWORK_STAT_FNS: list[tuple[str, Callable[[MLP, np.ndarray], dict]]] = [
    ("unstable_relus", _stat_unstable_relus),
    ("lipschitz", _stat_lipschitz),
]


# ---------------------------------------------------------------------------
# Per-model analysis
# ---------------------------------------------------------------------------


def _infer_dataset(model_path: Path) -> str:
    """Infer the dataset name from the model filename (first component before '-')."""
    return model_path.stem.split("-")[0]


def _build_masked_data(
    data: np.ndarray,
    input_index: int,
    n_background: int = 100,
    n_masks: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Build masked background samples as in the marginal value function.

    Uses the sample at *input_index* as *x*, samples *n_background*
    background points, and samples *n_masks* binary masks from {0, 1}^n.
    Returns the n_masks * n_background masked samples:
        z = mask * x + (1 - mask) * background
    """
    rng = np.random.default_rng(seed)
    n, n_features = data.shape

    x = data[input_index]  # (n_features,)

    # Sample background data
    bg_idx = rng.integers(0, n, size=n_background)
    background = data[bg_idx]  # (n_background, n_features)

    # Sample binary masks from {0, 1}^n
    masks = rng.integers(0, 2, size=(n_masks, n_features)).astype(data.dtype)

    # Compute z = mask * x + (1 - mask) * background for all combinations
    # masks: (n_masks, 1, n_features), background: (1, n_background, n_features)
    z = (
        masks[:, None, :] * x[None, None, :]
        + (1 - masks[:, None, :]) * background[None, :, :]
    )  # (n_masks, n_background, n_features)
    return z.reshape(-1, n_features)


def analyse_model(
    model_path: Path,
    input_index: int | None = None,
    n_background: int = 100,
    n_masks: int = 100,
    output: int = 0,
) -> dict:
    dataset_name = _infer_dataset(model_path)
    print(f"Loading {model_path.name}  (dataset: {dataset_name})")

    model = MLP.load(str(model_path))
    data, _ = load_dataset(dataset_name)

    if input_index is not None:
        stat_data = _build_masked_data(
            data, input_index, n_background=n_background, n_masks=n_masks
        )
    else:
        stat_data = data

    row: dict = {
        "model": model_path.stem,
        "n_samples": len(stat_data),
        "n_features": stat_data.shape[1],
    }

    for label, fn in DATASET_STAT_FNS:
        try:
            row.update(fn(stat_data))
        except Exception as exc:
            print(f"  Warning: dataset stat '{label}' failed: {exc}")

    for label, fn in NETWORK_STAT_FNS:
        try:
            row.update(fn(model, stat_data))
        except Exception as exc:
            print(f"  Warning: network stat '{label}' failed: {exc}")

    for label, fn in OUTPUT_STAT_FNS:
        try:
            row.update(fn(model, stat_data, output))
        except Exception as exc:
            print(f"  Warning: output stat '{label}' failed: {exc}")

    return row


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(
    model_paths: list[Path],
    out_path: Path | None,
    n_lipschitz_samples: int | None = None,
    input_index: int | None = None,
    n_background: int = 100,
    n_masks: int = 100,
    output: int = 0,
) -> None:
    # Override the default number of Lipschitz samples via partial application.
    global NETWORK_STAT_FNS
    NETWORK_STAT_FNS = [
        (label, partial(fn, n_lipschitz_samples=n_lipschitz_samples))
        if label == "lipschitz"
        else (label, fn)
        for label, fn in NETWORK_STAT_FNS
    ]
    rows = [
        analyse_model(
            p,
            input_index=input_index,
            n_background=n_background,
            n_masks=n_masks,
            output=output,
        )
        for p in model_paths
    ]
    df = pd.DataFrame(rows)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", "{:.4g}".format)
    print("\n" + df.to_string(index=False))

    if out_path is not None:
        df.to_csv(out_path, index=False)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyse network and dataset statistics for tabular MLP models."
    )
    parser.add_argument(
        "model_paths",
        type=Path,
        nargs="+",
        help="Paths to MLP model files (.eqx).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save results as a CSV file.",
    )
    parser.add_argument(
        "--n-lipschitz-samples",
        type=int,
        default=None,
        help="Number of sample pairs for the Lipschitz estimate (default: all data).",
    )
    parser.add_argument(
        "--input",
        type=int,
        default=None,
        help="Index of the input sample in the dataset. When provided, statistics "
        "are computed on masked background samples (as in the marginal value "
        "function) instead of raw dataset samples.",
    )
    parser.add_argument(
        "--n-background",
        type=int,
        default=100,
        help="Number of background samples (only with --input, default: 100).",
    )
    parser.add_argument(
        "--n-masks",
        type=int,
        default=100,
        help="Number of binary masks to sample (only with --input, default: 100).",
    )
    parser.add_argument(
        "--output-feature",
        type=int,
        default=0,
        help="Index of the model output to compute output statistics for (default: 0).",
    )
    args = parser.parse_args()
    main(
        args.model_paths,
        args.out,
        args.n_lipschitz_samples,
        input_index=getattr(args, "input"),
        n_background=args.n_background,
        n_masks=args.n_masks,
        output=args.output_feature,
    )
