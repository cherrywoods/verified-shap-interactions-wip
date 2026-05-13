# Copyright 2025 David Boetius
"""Visualise how BaB bounds and estimator errors evolve over wall-clock time.

For a single network the script produces a single figure with:
  - BaB curve: max half-width (as % of output scale) versus BaB runtime.
  - Estimator curves: linf error versus the per-run wall-clock runtime,
    aggregated across seeds (mean line + shaded range).

Both axes share the same runtime x-axis so you can directly compare when
a given quality level is reached by each method.
"""

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib import pyplot as plt


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def _load_output_scale(run_dir: Path, network: str) -> float:
    info_path = run_dir / "BaB" / network / "info.yaml"
    if not info_path.exists():
        raise SystemExit(f"Missing BaB info.yaml at {info_path}")
    with info_path.open("r") as handle:
        info = yaml.safe_load(handle)
    model_output = (
        info.get("config", {}).get("further_stats", {}).get("model_output", None)
    )
    if model_output is None:
        raise SystemExit(f"Missing model_output in {info_path}")
    if isinstance(model_output, dict):
        values = list(model_output.values())
    elif isinstance(model_output, (list, tuple)):
        values = list(model_output)
    else:
        values = [model_output]
    values = [abs(float(v)) for v in values if v is not None]
    if not values:
        raise SystemExit(f"Empty model_output in {info_path}")
    return max(values)


def _load_bab_status(run_dir: Path, network: str) -> tuple[bool, float | None]:
    info_path = run_dir / "BaB" / network / "info.yaml"
    bounds_path = run_dir / "BaB" / network / "multi_shap_bab_bounds.feather"
    if not info_path.exists() or not bounds_path.exists():
        return False, None
    with info_path.open("r") as handle:
        info = yaml.safe_load(handle)
    max_iters_reached = info.get("overall", {}).get("max_iters", False)
    timeout_reached = info.get("overall", {}).get("timeout", False)
    is_exact = not max_iters_reached and not timeout_reached
    if not is_exact:
        return False, None
    bounds = pd.read_feather(bounds_path)
    if bounds.empty or "runtime" not in bounds.columns:
        return False, None
    return True, float(bounds["runtime"].iloc[-1])


def _load_bab_curve(run_dir: Path, network: str, output_scale: float) -> pd.DataFrame:
    """Return a DataFrame with columns [runtime, max_half_width_pct]."""
    bounds_path = run_dir / "BaB" / network / "multi_shap_bab_bounds.feather"
    if not bounds_path.exists():
        raise SystemExit(f"Missing BaB bounds at {bounds_path}")
    df = pd.read_feather(bounds_path)
    if df.empty:
        raise SystemExit(f"No BaB bounds found in {bounds_path}")
    if "runtime" not in df.columns:
        raise SystemExit(f"No runtime column in {bounds_path}")
    feature_keys = [
        k
        for k in df.columns.get_level_values(0).unique()
        if (k, "lb") in df.columns and (k, "ub") in df.columns
    ]
    if not feature_keys:
        raise SystemExit(f"No feature bound columns in {bounds_path}")
    lbs = np.array([df[(k, "lb")] for k in feature_keys]).T
    ubs = np.array([df[(k, "ub")] for k in feature_keys]).T
    half_widths = (ubs - lbs) / 2.0
    max_half_width = half_widths.max(axis=1)
    return pd.DataFrame(
        {
            "runtime": df["runtime"].to_numpy(),
            "max_half_width": max_half_width,
            "max_half_width_pct": (max_half_width / output_scale) * 100.0,
        }
    )


def _load_bab_final_bounds(
    run_dir: Path, network: str
) -> tuple[dict[object, tuple[float, float]], dict[object, float]]:
    bounds_path = run_dir / "BaB" / network / "multi_shap_bab_bounds.feather"
    if not bounds_path.exists():
        raise SystemExit(f"Missing BaB bounds at {bounds_path}")
    df = pd.read_feather(bounds_path)
    if df.empty:
        raise SystemExit(f"No BaB bounds found in {bounds_path}")
    last_row = df.iloc[-1]
    bounds: dict[object, tuple[float, float]] = {}
    true_values: dict[object, float] = {}
    for feature_key in df.columns.get_level_values(0).unique():
        if (feature_key, "lb") not in df.columns or (
            feature_key,
            "ub",
        ) not in df.columns:
            continue
        lb = float(last_row[(feature_key, "lb")])
        ub = float(last_row[(feature_key, "ub")])
        midpoint = (lb + ub) / 2.0
        true_value = midpoint if np.isclose(lb, ub, atol=1e-4, rtol=1e-4) else np.nan
        bounds[feature_key] = (lb, ub)
        true_values[feature_key] = true_value
        try:
            feature_idx = int(feature_key)
            bounds[feature_idx] = (lb, ub)
            true_values[feature_idx] = true_value
        except (TypeError, ValueError):
            continue
    return bounds, true_values


def _compute_linf_error(
    df: pd.DataFrame,
    true_values: dict[object, float],
    bounds: dict[object, tuple[float, float]],
) -> np.ndarray:
    feature_cols = [col for col in df.columns if col in bounds]
    if not feature_cols:
        raise SystemExit("No overlapping feature columns for error computation.")
    values = df[feature_cols].to_numpy()
    true_vals = np.array([true_values[col] for col in feature_cols])
    if np.isnan(true_vals).any():
        lower = np.array([bounds[col][0] for col in feature_cols])
        upper = np.array([bounds[col][1] for col in feature_cols])
        errors = np.where(
            values < lower,
            lower - values,
            np.where(values > upper, values - upper, 0.0),
        )
    else:
        errors = np.abs(values - true_vals)
    return errors.max(axis=1)


def _load_estimator_data(
    run_dir: Path,
    estimator: str,
    network: str,
    true_values: dict[object, float],
    bounds: dict[object, tuple[float, float]],
    output_scale: float,
) -> pd.DataFrame:
    """Return DataFrame with [num_samples, seed, runtime, error, error_pct]."""
    path = run_dir / estimator / network / "estimate_iter_stats.feather"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_feather(path)
    if df.empty or "iter_key_0" not in df.columns:
        return pd.DataFrame()
    errors = _compute_linf_error(df, true_values, bounds)
    result = pd.DataFrame(
        {
            "num_samples": df["iter_key_0"].astype(int),
            "seed": df["iter_key_1"].astype(str),
            "runtime": df["runtime"].astype(float),
            "error": errors,
            "error_pct": (errors / output_scale) * 100.0,
        }
    )
    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _plot_network_on_ax(
    ax: plt.Axes,
    bab_curve: pd.DataFrame,
    estimator_data: dict[str, pd.DataFrame],
    output_scale: float,
    is_exact: bool,
    exact_runtime: float | None,
    network: str,
    y_axis_scale: str,
    area_mode: str,
    area_alpha: float | None,
    ci_multiplier: float | None,
    normalize: bool = True,
) -> None:
    # Fixed categorical palette (RGB values divided by 255)
    _CAT = {
        "A": (27 / 255, 158 / 255, 119 / 255),  # BaB
        "B": (217 / 255, 95 / 255, 2 / 255),  # KernelSHAP
        "C": (117 / 255, 112 / 255, 179 / 255),  # LeverageSHAP
        "D": (231 / 255, 41 / 255, 138 / 255),  # LinearMSR
        "E": (102 / 255, 166 / 255, 30 / 255),  # TreeMSR
        "F": (230 / 255, 171 / 255, 2 / 255),
        "G": (166 / 255, 118 / 255, 29 / 255),
        "H": (102 / 255, 102 / 255, 102 / 255),
    }
    _EST_COLOR_MAP = {
        "KernelSHAP": _CAT["B"],
        "LeverageSHAP": _CAT["C"],
        "LinearMSR": _CAT["D"],
        "TreeMSR": _CAT["E"],
    }
    _EST_HATCH_MAP = {
        "KernelSHAP": "////",
        "LeverageSHAP": "oooo",
        "LinearMSR": "xxxx",
        "TreeMSR": "----",
    }
    _FALLBACK = [_CAT["F"], _CAT["G"], _CAT["H"]]
    bab_color = _CAT["A"]
    _fallback_iter = iter(_FALLBACK)
    est_colors = {
        est: _EST_COLOR_MAP[est] if est in _EST_COLOR_MAP else next(_fallback_iter)
        for est in sorted(estimator_data)
    }

    bab_y = (
        bab_curve["max_half_width_pct"] if normalize else bab_curve["max_half_width"]
    )
    error_col = "error_pct" if normalize else "error"
    y_label = (
        "Error / bound width  (% of output scale)"
        if normalize
        else "Error / bound width"
    )

    # --- BaB curve ---
    ax.fill_between(
        bab_curve["runtime"],
        0,
        bab_y,
        color=bab_color,
        alpha=0.5,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        bab_curve["runtime"],
        bab_y,
        color=bab_color,
        linewidth=2.0,
        zorder=3,
        label="VeriSHAP",
    )
    if is_exact and exact_runtime is not None:
        ax.axvline(
            exact_runtime,
            color=bab_color,
            linestyle=":",
            linewidth=1.5,
            label=f"VeriSHAP exact ({exact_runtime:.1f}s)",
        )

    # --- Estimator curves ---
    for estimator, data in sorted(estimator_data.items()):
        if data.empty:
            continue
        color = est_colors[estimator]
        grouped = data.groupby("num_samples")
        sum_runtime = grouped["runtime"].sum()
        mean_error = grouped[error_col].mean()
        std_error = grouped[error_col].std().fillna(0.0)
        min_error = grouped[error_col].min()
        max_error = grouped[error_col].max()

        x = sum_runtime.values
        y = mean_error.values

        ax.plot(
            x,
            y,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=5,
            zorder=2,
            label=f"{estimator} Mean Estimate",
        )

        if area_mode == "range":
            lower = min_error.values
            upper = max_error.values
            area_label = f"{estimator} range"
        elif area_mode == "ci" and ci_multiplier is not None:
            lower = np.clip(y - ci_multiplier * std_error.values, 0.0, None)
            upper = y + ci_multiplier * std_error.values
            area_label = f"{estimator} CI α={area_alpha:g}"
        else:
            lower = upper = None
            area_label = None

        if lower is not None and area_mode != "none":
            hatch = _EST_HATCH_MAP.get(estimator)
            ax.fill_between(
                x,
                lower,
                upper,
                facecolor=(*color, 0.15),
                edgecolor=(*color, 0.9),
                hatch=hatch,
                linewidth=1.0,
                zorder=1,
                label=area_label,
            )

    ax.set_xscale("log")
    if y_axis_scale == "log":
        ax.set_yscale("log")

    y_bottom = float(bab_y.min())
    ax.set_ylim(bottom=y_bottom)

    ax.set_xlabel("Runtime (s)", fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(network)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", fontsize=10)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _collect_networks(run_dir: Path, estimators: list[str]) -> list[str]:
    networks: set[str] = set()
    for estimator in estimators:
        estimator_root = run_dir / estimator
        if estimator_root.exists():
            networks.update(
                path.name for path in estimator_root.iterdir() if path.is_dir()
            )
    return sorted(networks)


def main(
    run_dir: Path,
    networks_arg: list[str],
    out_path: Path | None,
    sampling_estimators: list[str] | None,
    y_axis_scale: str,
    area_mode: str,
    area_alpha: float | None,
    ci_multiplier: float | None,
    dump_data: bool,
    normalize: bool = True,
) -> None:
    if sampling_estimators is None or any(
        e.lower() == "all" for e in sampling_estimators
    ):
        estimators = sorted(
            path.name
            for path in run_dir.iterdir()
            if path.is_dir() and path.name not in {"BaB", "warmup"}
        )
    else:
        estimators = sampling_estimators

    if not networks_arg or any(n.lower() == "all" for n in networks_arg):
        networks = _collect_networks(run_dir, estimators)
    else:
        networks = networks_arg

    if not networks:
        raise SystemExit(f"No networks found under {run_dir}")

    # Load data for each network
    network_data = []
    for network in networks:
        print(f"\n{'=' * 60}")
        print(f"Network: {network}")

        output_scale = _load_output_scale(run_dir, network)
        is_exact, exact_runtime = _load_bab_status(run_dir, network)
        bab_curve = _load_bab_curve(run_dir, network, output_scale)
        bounds, true_values = _load_bab_final_bounds(run_dir, network)

        print(f"Output scale:   {output_scale:.6g}")
        print(f"BaB status:     {'EXACT' if is_exact else 'NOT EXACT'}")
        print(f"BaB iterations: {len(bab_curve)}")
        print(
            f"BaB runtime:    {bab_curve['runtime'].iloc[-1]:.2f}s"
            + (f" (exact at {exact_runtime:.2f}s)" if is_exact else "")
        )
        print(
            f"Final max half-width: "
            f"{bab_curve['max_half_width'].iloc[-1]:.4e}  "
            f"({bab_curve['max_half_width_pct'].iloc[-1]:.4f}% of output)"
        )

        estimator_data: dict[str, pd.DataFrame] = {}
        for estimator in estimators:
            data = _load_estimator_data(
                run_dir, estimator, network, true_values, bounds, output_scale
            )
            if not data.empty:
                estimator_data[estimator] = data
                ns_vals = sorted(data["num_samples"].unique())
                print(f"  {estimator}:")
                for ns in ns_vals:
                    sub = data[data["num_samples"] == ns]
                    print(
                        f"    {ns:>8} samples | "
                        f"sum_runtime={sub['runtime'].sum():.2f}s  "
                        f"error_pct mean={sub['error_pct'].mean():.4f}%"
                    )

        if dump_data:
            bab_csv = run_dir / f"{network}_bab_curve.csv"
            bab_curve.to_csv(bab_csv, index=False)
            print(f"  Saved BaB curve to {bab_csv}")
            for estimator, data in estimator_data.items():
                est_csv = run_dir / f"{network}_{estimator}_time_error.csv"
                data.to_csv(est_csv, index=False)
                print(f"  Saved {estimator} data to {est_csv}")

            agg_frames: list[pd.DataFrame] = []
            for estimator, data in estimator_data.items():
                grouped = data.groupby("num_samples")
                agg = pd.DataFrame(
                    {
                        f"{estimator}_runtime": grouped["runtime"].sum(),
                        f"{estimator}_min_error": grouped["error"].min(),
                        f"{estimator}_max_error": grouped["error"].max(),
                        f"{estimator}_mean_error": grouped["error"].mean(),
                        f"{estimator}_min_error_pct": grouped["error_pct"].min(),
                        f"{estimator}_max_error_pct": grouped["error_pct"].max(),
                        f"{estimator}_mean_error_pct": grouped["error_pct"].mean(),
                    }
                )
                agg_frames.append(agg)
            if agg_frames:
                agg_df = pd.concat(agg_frames, axis=1).sort_index()
                agg_df.index.name = "num_samples"
                agg_csv = run_dir / f"{network}_aggregated.csv"
                agg_df.to_csv(agg_csv)
                print(f"  Saved aggregated estimator data to {agg_csv}")

            bab_summary = {
                "output_scale": output_scale,
                "is_exact": bool(is_exact),
                "exact_runtime": exact_runtime,
                "final_runtime": float(bab_curve["runtime"].iloc[-1]),
                "final_max_half_width": float(bab_curve["max_half_width"].iloc[-1]),
                "final_max_half_width_pct": float(
                    bab_curve["max_half_width_pct"].iloc[-1]
                ),
            }
            summary_csv = run_dir / f"{network}_bab_summary.csv"
            pd.Series(bab_summary).to_csv(summary_csv, header=False)
            print(f"  Saved BaB summary to {summary_csv}")

        network_data.append(
            (network, bab_curve, estimator_data, output_scale, is_exact, exact_runtime)
        )

    sns.set_theme(style="whitegrid")
    n = len(network_data)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), squeeze=False)
    axes = axes[0]

    for ax, (
        network,
        bab_curve,
        estimator_data,
        output_scale,
        is_exact,
        exact_runtime,
    ) in zip(axes, network_data):
        _plot_network_on_ax(
            ax,
            bab_curve,
            estimator_data,
            output_scale,
            is_exact,
            exact_runtime,
            network,
            y_axis_scale,
            area_mode,
            area_alpha,
            ci_multiplier,
            normalize=normalize,
        )

    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved plot to {out_path}")
    else:
        plt.show()


def _parse_area_argument(area_value: str) -> tuple[str, float | None, float | None]:
    value_lower = area_value.lower()
    if value_lower == "range":
        return "range", None, None
    if value_lower == "none":
        return "none", None, None
    try:
        alpha = float(area_value)
    except ValueError as exc:
        raise SystemExit(
            "--area must be 'range', 'none', or a float in (0, 1)."
        ) from exc
    if not 0.0 < alpha < 1.0:
        raise SystemExit("--area float must be in (0, 1).")
    multiplier = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    return "ci", alpha, multiplier


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Plot BaB bound tightening and estimator error convergence "
            "on a shared wall-clock time axis."
        )
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Experiment output directory (e.g. output/bab_vs_estimators/<run>).",
    )
    parser.add_argument(
        "--networks",
        type=str,
        nargs="+",
        default=["all"],
        help="Network names to include, or 'all' (default: all).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path (PNG/PDF/…). If omitted, shows an interactive window.",
    )
    parser.add_argument(
        "--sampling-estimator",
        type=str,
        nargs="+",
        default=["all"],
        help="Estimators to include, or 'all' (default: all).",
    )
    parser.add_argument(
        "--y-axis",
        type=str,
        default="log",
        choices=["lin", "log"],
        help="Y-axis scale: 'log' (default) or 'lin'.",
    )
    parser.add_argument(
        "--area",
        type=str,
        default="range",
        help=(
            "Shaded band: 'range' (min/max), alpha in (0,1) for Gaussian "
            "mean±z·std, or 'none'."
        ),
    )
    parser.add_argument(
        "--norm",
        type=str,
        default="on",
        choices=["on", "off"],
        help="Normalise errors by output scale (default: on).",
    )
    parser.add_argument(
        "--dump-data",
        action="store_true",
        help="Save per-network CSV files of the plotted data.",
    )
    args = parser.parse_args()
    area_mode, area_alpha, ci_multiplier = _parse_area_argument(args.area)
    main(
        args.run_dir,
        args.networks,
        args.out,
        args.sampling_estimator,
        args.y_axis,
        area_mode,
        area_alpha,
        ci_multiplier,
        args.dump_data,
        normalize=args.norm == "on",
    )
