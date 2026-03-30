# Copyright 2025 David Boetius
import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import yaml


def _get_runtime_at(condition: np.ndarray, iter_times: np.ndarray) -> float | None:
    idx = np.where(condition)[0]
    if len(idx) == 0:
        return None
    return iter_times[idx[0]]


def _extract_network_name(info_path: Path) -> str:
    parent = info_path.parent
    if parent.name.startswith("repeatition_"):
        parent = parent.parent
    return parent.name


def _load_bab_run(info_path: Path) -> dict | None:
    print("Loading", info_path)

    with info_path.open("r") as f:
        info = yaml.safe_load(f)
    num_features = len(info["config"]["multi_shap_bab"]["features"])
    num_effective_features = info["config"]["further_stats"].get(
        "num_non_baseline_features", None
    )
    model_output = info["config"]["further_stats"]["model_output"]
    max_iters_reached = info.get("overall", {}).get("max_iters", False)
    timeout_reached = info.get("overall", {}).get("timeout", False)
    overall_rt = info.get("overall", {}).get("runtime", None)

    network = _extract_network_name(info_path)
    bounds_path = info_path.parent / "multi_shap_bab_bounds.feather"
    if not bounds_path.exists():
        return {
            "network": network,
            "num_features": num_features,
            "num_effective_features": num_effective_features,
            "max_iters_reached": max_iters_reached,
            "timeout_reached": timeout_reached,
            "overall": overall_rt,
            "iterations": info.get("overall", {}).get("iterations", None),
        }
    bounds = pd.read_feather(bounds_path)

    iter_times = bounds["runtime"]
    lbs = np.array([bounds[(f"{i}", "lb")] for i in range(num_features)]).T
    ubs = np.array([bounds[(f"{i}", "ub")] for i in range(num_features)]).T

    ref_vals1 = np.abs(model_output)
    ranges_norm = ((ubs - lbs) / 2) / ref_vals1.reshape(-1, 1)
    max_norm_ranges = ranges_norm.max(axis=-1)
    max_norm1_ran_lt_10percent = _get_runtime_at(max_norm_ranges <= 0.1, iter_times)
    max_norm1_ran_lt_1percent = _get_runtime_at(max_norm_ranges <= 0.01, iter_times)
    max_norm1_ran_lt_1permille = _get_runtime_at(max_norm_ranges <= 0.001, iter_times)

    half_ranges = (ubs - lbs) / 2

    # Final margin: max half-range across features at the last iteration,
    # as a percentage of |model_output| and in absolute units
    final_max_margin_abs = float(half_ranges[-1].max())
    final_max_margin_pct = float(max_norm_ranges[-1] * 100)

    ref_vals2 = np.max(np.abs((lbs + ubs) / 2), axis=-1)
    ranges_norm = ((ubs - lbs) / 2) / ref_vals2.reshape(-1, 1)
    max_norm_ranges = ranges_norm.max(axis=-1)
    max_norm2_ran_lt_10percent = _get_runtime_at(max_norm_ranges <= 0.1, iter_times)
    max_norm2_ran_lt_1percent = _get_runtime_at(max_norm_ranges <= 0.01, iter_times)
    max_norm2_ran_lt_1permille = _get_runtime_at(max_norm_ranges <= 0.001, iter_times)

    # Exact bounds: runtime at which all features have half-range < threshold
    # (or lb > ub, i.e., bounds crossed due to numerical issues),
    # or the final runtime if the algorithm terminated cleanly
    all_exact = np.all(half_ranges < 2e-5, axis=-1)
    exact_bounds = _get_runtime_at(all_exact, iter_times)
    if exact_bounds is None and not max_iters_reached and not timeout_reached:
        exact_bounds = iter_times.iloc[-1]

    return {
        "network": network,
        "num_features": num_features,
        "num_effective_features": num_effective_features,
        "max_iters_reached": max_iters_reached,
        "timeout_reached": timeout_reached,
        "overall": overall_rt,
        "iterations": info.get("overall", {}).get("iterations", None),
        "exact_bounds": exact_bounds,
        "final_max_margin_abs": final_max_margin_abs,
        "final_max_margin_pct": final_max_margin_pct,
        "max_norm_to_out_ran_lt_10percent": max_norm1_ran_lt_10percent,
        "max_norm_to_out_ran_lt_1percent": max_norm1_ran_lt_1percent,
        "max_norm_to_out_ran_lt_1permille": max_norm1_ran_lt_1permille,
        "max_norm_to_maxmid_ran_lt_10percent": max_norm2_ran_lt_10percent,
        "max_norm_to_maxmid_ran_lt_1percent": max_norm2_ran_lt_1percent,
        "max_norm_to_maxmid_ran_lt_1permille": max_norm2_ran_lt_1permille,
    }


def _iter_runs(data_dir: Path, load_run) -> Iterable[dict]:
    for info_path in data_dir.rglob("info.yaml"):
        run = load_run(info_path)
        if run is not None:
            yield run


def _load_data_dir(data_dir: Path) -> pd.DataFrame:
    """Load runs from a data directory without aggregation (one row per run)."""
    runs_list = list(_iter_runs(data_dir / "BaB", _load_bab_run))
    if not runs_list:
        raise SystemExit(f"No runs found in {data_dir}")
    return pd.DataFrame(runs_list)


def _compute_runtime_statistics(
    concat: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compute all runtime statistics (aggregated once).

    Returns:
        Tuple of (stats dict, success_freq DataFrame)
    """
    numeric_concat = concat.apply(pd.to_numeric, errors="coerce")
    grouped_numeric = numeric_concat.groupby(concat["network"])

    median = grouped_numeric.median()
    q1 = grouped_numeric.quantile(0.25, interpolation="linear")
    q3 = grouped_numeric.quantile(0.75, interpolation="linear")
    iqr = q3 - q1
    mean = grouped_numeric.mean()
    std = grouped_numeric.std()
    min_val = grouped_numeric.min()
    max_val = grouped_numeric.max()

    count_non_null = grouped_numeric.count()
    count_total = grouped_numeric.size()
    success_freq = count_non_null.div(count_total, axis=0)

    stats = {
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "mean": mean,
        "std": std,
        "min": min_val,
        "max": max_val,
    }

    return stats, success_freq


def _save_runtimes_csv(
    stats: dict[str, pd.DataFrame], success_freq: pd.DataFrame, output_path: Path
) -> None:
    """Save all statistics to a single CSV file with multi-level columns."""
    combined_parts = []
    for stat_name, df in stats.items():
        df_copy = df.copy()
        df_copy.columns = pd.MultiIndex.from_product(
            [[stat_name], df_copy.columns], names=["statistic", "metric"]
        )
        combined_parts.append(df_copy)

    freq_copy = success_freq.copy()
    freq_copy.columns = pd.MultiIndex.from_product(
        [["success_freq"], freq_copy.columns], names=["statistic", "metric"]
    )
    combined_parts.append(freq_copy)

    combined = pd.concat(combined_parts, axis=1)
    combined.to_csv(output_path)
    print(f"\nSaved statistics to {output_path}")


def _print_stat_table(
    name: str, df: pd.DataFrame, display_cols: list[str], col_names: list[str]
) -> None:
    """Print a single statistic table."""
    available_cols = [col for col in display_cols if col in df.columns]
    if not available_cols:
        return

    short_df = df.loc[:, available_cols].copy()
    short_df.columns = col_names[: len(available_cols)]

    print()
    print(name)
    print("-" * 20)
    print(short_df)


def main(data_dirs: Sequence[Path]) -> None:
    data = [_load_data_dir(data_dir) for data_dir in data_dirs]
    concat = pd.concat(data, ignore_index=True)

    stats, success_freq = _compute_runtime_statistics(concat)

    output_path = data_dirs[0] / "runtimes.csv"
    _save_runtimes_csv(stats, success_freq, output_path)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.precision", 0)
    pd.set_option("display.width", 120)

    display_cols = [
        "num_features",
        "num_effective_features",
        "max_norm_to_out_ran_lt_10percent",
        "max_norm_to_out_ran_lt_1percent",
        "max_norm_to_out_ran_lt_1permille",
        "exact_bounds",
        "overall",
    ]
    col_names = [
        "#features",
        "#effective",
        "10%",
        "1%",
        "0.1%",
        "exact",
        "overall",
    ]

    stat_display_names = {
        "median": "Median",
        "q1": "Q1",
        "q3": "Q3",
        "iqr": "IQR (Q3 - Q1)",
        "mean": "Mean",
        "std": "Std Dev",
        "min": "Min",
        "max": "Max",
    }

    for stat_key, display_name in stat_display_names.items():
        _print_stat_table(display_name, stats[stat_key], display_cols, col_names)

    pd.set_option("display.precision", 2)
    _print_stat_table(
        "Success Frequency (proportion of runs achieving milestone)",
        success_freq,
        display_cols,
        col_names,
    )

    # Final margin table: max half-range / |model_output| at last iteration, in percent
    print()
    print("=" * 40)
    print("Final bound margin")
    print("=" * 40)
    margin_cols = ["final_max_margin_abs", "final_max_margin_pct"]
    margin_col_names = ["max margin (abs)", "max margin (%)"]
    for stat_key, display_name in stat_display_names.items():
        _print_stat_table(display_name, stats[stat_key], margin_cols, margin_col_names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyse extra_architectures experiment outputs."
    )
    parser.add_argument(
        "data_dirs",
        type=Path,
        nargs="+",
        help="Directories containing extra_architectures outputs.",
    )
    main(parser.parse_args().data_dirs)
