"""Analyse the correlation between initial bound margin and total number of branches.

Runs are aggregated per dataset before plotting.  If the directory containing
``info.yaml`` is named ``input_N`` or ``repetition_N`` the dataset key is the
parent directory; otherwise the run directory itself is the dataset.  Per
dataset the script reports:

- ``max_init_margin_norm``: median over all runs (half-width of initial SHAP
  bounds, optionally normalised by |model output|, taken as maximum over
  features).
- ``total_branches``: median over the *completed* runs in the dataset.

A dataset is placed in the "∞ / timeout" band only when **all** of its runs
are incomplete (timed-out or hit max-iters).  Datasets with at least one
completed run contribute their median branch count to the main scatter and to
the correlation statistics.

Usage
-----
python -m experiments.init_bounds_vs_num_branches <dir1> [<dir2> ...]

Each directory is searched recursively for ``info.yaml`` files that correspond to
BaB runs (i.e. ``multi_shap_bab_bounds.feather`` must also exist and
``multi_shap_bab.total_branches`` must be present in the YAML).
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
import yaml


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_run(
    info_path: Path, norm: bool = True, target: float | str = "exact"
) -> dict | None:
    """Load a single BaB run.  Returns None if the run is not suitable.

    Parameters
    ----------
    norm:
        Normalise the displayed margin by |model output|.
    target:
        ``"exact"`` – use the total branch count from the YAML (current
        behaviour).  A float – find the first bounds-file row where the
        maximum normalised half-width across features drops to ≤ *target*
        and return the cumulative pruned-branch count at that row.  If the
        threshold is never reached the run is marked incomplete.
    """
    bounds_path = info_path.parent / "multi_shap_bab_bounds.feather"
    if not bounds_path.exists():
        return None

    with info_path.open("r") as f:
        info = yaml.safe_load(f)

    # Must have aggregate stats (written at the end of the run)
    bab_stats = info.get("multi_shap_bab")
    if bab_stats is None:
        return None

    total_branches_yaml = bab_stats.get("total_branches")
    if total_branches_yaml is None:
        return None

    config = info.get("config", {})

    # model_output is needed when normalising the display axis *or* when
    # evaluating a percentage target (threshold is always relative to it).
    need_model_output = norm or (target != "exact")
    if need_model_output:
        further_stats = config.get("further_stats", {})
        model_output = further_stats.get("model_output")
        if model_output is None:
            return None
        ref_target = float(np.max(np.abs(np.atleast_1d(model_output))))
        if ref_target == 0:
            return None
    else:
        ref_target = 1.0

    # ref_display is used for the x-axis; ref_target for threshold checks.
    ref_display = ref_target if norm else 1.0

    features = config.get("multi_shap_bab", {}).get("features", [])
    num_features = len(features)
    if num_features == 0:
        return None

    # ---- load bounds file --------------------------------------------------
    bounds = pd.read_feather(bounds_path)
    if len(bounds) == 0:
        return None

    # x-axis: max half-width of *initial* bounds, optionally normalised.
    lbs_0 = np.array([bounds[(f"{i}", "lb")].iloc[0] for i in range(num_features)])
    ubs_0 = np.array([bounds[(f"{i}", "ub")].iloc[0] for i in range(num_features)])
    max_init_margin = float(np.max((ubs_0 - lbs_0) / 2.0 / ref_display))

    overall = info.get("overall", {}) or {}
    timeout = bool(overall.get("timeout", False))
    max_iters = bool(overall.get("max_iters", False))

    if target == "exact":
        total_branches = int(total_branches_yaml)
    else:
        # target is a float fraction of |model output|.
        # Find the first row where the max normalised half-width ≤ target.
        lbs_all = np.array([bounds[(f"{i}", "lb")].values for i in range(num_features)])
        ubs_all = np.array([bounds[(f"{i}", "ub")].values for i in range(num_features)])
        max_margin_all = ((ubs_all - lbs_all) / 2.0 / ref_target).max(axis=0)

        crossing = np.where(max_margin_all <= target)[0]
        if len(crossing) == 0:
            # Threshold never reached; record YAML total as lower bound.
            total_branches = int(total_branches_yaml)
            timeout = True
            max_iters = False
        else:
            k = int(crossing[0])
            iter_stats_path = info_path.parent / "multi_shap_bab_iter_stats.feather"
            if not iter_stats_path.exists():
                return None
            iter_stats = pd.read_feather(iter_stats_path)
            # Row 0 is the initial state logged before the branch-and-bound
            # loop starts – no branches have been pruned yet.  From row 1
            # onwards, num_pruned = num_fully_split + num_tight + num_invalid.
            num_pruned = (
                iter_stats["num_fully_split"].values
                + iter_stats["num_tight"].values
                + iter_stats["num_invalid_bounds"].values
            )
            num_pruned[0] = 0
            total_branches = int(np.cumsum(num_pruned)[k])
            timeout = False
            max_iters = False

    return {
        "run_dir": str(info_path.parent),
        "num_features": num_features,
        "total_branches": total_branches,
        "max_init_margin_norm": max_init_margin,
        "timeout": timeout,
        "max_iters": max_iters,
    }


def _collect_runs(
    search_dirs: Sequence[Path],
    verbose: bool = True,
    norm: bool = True,
    target: float | str = "exact",
) -> pd.DataFrame:
    rows = []
    for search_dir in search_dirs:
        for info_path in sorted(search_dir.rglob("info.yaml")):
            if verbose:
                print(f"  Loading {info_path}", file=sys.stderr)
            run = _load_run(info_path, norm=norm, target=target)
            if run is not None:
                rows.append(run)

    if not rows:
        raise SystemExit("No suitable BaB runs found in the given directories.")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dataset aggregation
# ---------------------------------------------------------------------------

# Directories whose names match this pattern are replicate slots; the dataset
# key is their parent directory.
_REPLICATE_RE = re.compile(r"^(?:input|repetition)_\d+$", re.IGNORECASE)


def _dataset_key(run_dir: str) -> str:
    """Return the dataset identifier for a run directory.

    If the leaf directory is named ``input_N`` or ``repetition_N`` the key is
    the parent path (stripping the replicate slot).  Otherwise the directory
    itself is the key.
    """
    p = Path(run_dir)
    if _REPLICATE_RE.match(p.name):
        return str(p.parent)
    return str(p)


def _aggregate_by_dataset(runs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run rows into one row per dataset.

    Grouping: runs whose directory is named ``input_N`` / ``repetition_N`` are
    grouped under their parent directory; all other runs form their own group.

    Per dataset:
    - ``max_init_margin_norm``: median over **all** runs in the group.
    - ``total_branches``: median over the *completed* runs.  If every run in
      the group is incomplete the value is the median of the recorded lower
      bounds (still a lower bound) and the dataset is marked incomplete.
    - ``timeout`` / ``max_iters``: True only when **all** runs carry that flag.
    - ``n_runs`` / ``n_completed``: bookkeeping columns.
    """
    df = runs.copy()
    df["dataset"] = df["run_dir"].map(_dataset_key)

    rows = []
    for dataset, grp in df.groupby("dataset", sort=False):
        incomplete = grp["timeout"] | grp["max_iters"]
        completed = grp[~incomplete]
        all_incomplete = incomplete.all()

        branches_median = (
            grp["total_branches"].median()
            if all_incomplete
            else completed["total_branches"].median()
        )

        rows.append(
            {
                "dataset": dataset,
                "num_features": int(grp["num_features"].median()),
                "total_branches": branches_median,
                "max_init_margin_norm": float(grp["max_init_margin_norm"].median()),
                "timeout": bool(all_incomplete and grp["timeout"].any()),
                "max_iters": bool(all_incomplete and grp["max_iters"].any()),
                "n_runs": len(grp),
                "n_completed": int((~incomplete).sum()),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _print_stats(df: pd.DataFrame, target: float | str = "exact") -> None:
    incomplete = df["timeout"] | df["max_iters"]
    done = df[~incomplete]

    x = done["max_init_margin_norm"].values
    y = done["total_branches"].values

    pearson_r, pearson_p = scipy.stats.pearsonr(x, y)
    spearman_rho, spearman_p = scipy.stats.spearmanr(x, y)

    # Linear fit on (x, y)
    slope, intercept, _, _, _ = scipy.stats.linregress(x, y)

    # Linear fit on log scale (more natural for branch counts)
    valid_log = (x > 0) & (y > 0)
    if valid_log.sum() >= 2:
        log_slope, log_intercept, log_r, _, _ = scipy.stats.linregress(
            np.log(x[valid_log]), np.log(y[valid_log])
        )
    else:
        log_slope = log_intercept = log_r = float("nan")

    y_label = _branches_label(target)
    incomplete_label = _incomplete_label(target)

    print(f"\n{'=' * 60}")
    print(f" Initial bound margin vs. {y_label} — statistics")
    print(f"{'=' * 60}")
    print(f"  Datasets                 : {len(df)}")
    if "n_runs" in df.columns:
        print(f"  Total runs               : {df['n_runs'].sum()}")
        print(f"  Total completed runs     : {df['n_completed'].sum()}")
    print(f"  {incomplete_label} datasets: {(df['timeout'] | df['max_iters']).sum()}")
    print(f"  Datasets used for stats  : {len(done)}")
    print(
        f"  Num-features range       : {df['num_features'].min()} – {df['num_features'].max()}"
    )
    print()
    print(f"  (stats computed on datasets where target was reached)")
    print(f"  Pearson  r               : {pearson_r:+.4f}   (p = {pearson_p:.2e})")
    print(f"  Spearman ρ               : {spearman_rho:+.4f}   (p = {spearman_p:.2e})")
    print()
    print("  Linear fit  (branches = slope * margin + intercept):")
    print(f"    slope                  : {slope:.4g}")
    print(f"    intercept              : {intercept:.4g}")
    print()
    print("  Log–log fit  (log branches = slope * log margin + intercept):")
    print(f"    slope                  : {log_slope:.4g}")
    print(f"    intercept              : {log_intercept:.4g}")
    print(f"    r (log–log)            : {log_r:+.4f}")
    print(f"{'=' * 60}\n")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _branches_label(target: float | str) -> str:
    """Human-readable y-axis label for the given target."""
    if target == "exact":
        return "total branches"
    pct = target * 100
    return f"branches to ≤{pct:g}% margin"


def _incomplete_label(target: float | str) -> str:
    """Short label for the ∞ band (incomplete / target-not-reached)."""
    if target == "exact":
        return "timeout / max-iters"
    pct = target * 100
    return f"threshold not reached (>{pct:g}%)"


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def _add_break_markers(ax_top, ax_bot, color="k", lw=1.5) -> None:
    """Draw diagonal break markers on the shared border of two stacked axes."""
    d = 0.012  # size of diagonal tick in axes-fraction units
    kwargs = dict(transform=ax_top.transAxes, color=color, linewidth=lw, clip_on=False)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    kwargs = dict(transform=ax_bot.transAxes, color=color, linewidth=lw, clip_on=False)
    ax_bot.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax_bot.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)


def _scatter_plot(
    df: pd.DataFrame,
    output_path: Path,
    norm: bool = True,
    target: float | str = "exact",
) -> None:
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    incomplete = (df["timeout"] | df["max_iters"]).values
    done = ~incomplete

    x_all = df["max_init_margin_norm"].values
    y_done = df.loc[done, "total_branches"].values
    x_done = x_all[done]
    x_inc = x_all[incomplete]

    # Fit lines on completed runs only
    slope, intercept, _, _, _ = scipy.stats.linregress(x_done, y_done)
    pearson_r = scipy.stats.pearsonr(x_done, y_done)[0]

    valid_log = (x_done > 0) & (y_done > 0)
    if valid_log.sum() >= 2:
        log_slope, log_intercept, log_r, _, _ = scipy.stats.linregress(
            np.log(x_done[valid_log]), np.log(y_done[valid_log])
        )
    else:
        log_slope = log_intercept = log_r = float("nan")

    # Colours: orange for incomplete, blue for completed
    c_done = "tab:blue"
    c_inc = "tab:orange"

    # Height ratios: small top band for "∞" rows, larger bottom for main data.
    # Replicate for two columns (linear + log-log).
    fig = plt.figure(figsize=(13, 6))
    gs = GridSpec(
        2,
        2,
        height_ratios=[1, 5],
        hspace=0.05,
        wspace=0.35,
        left=0.08,
        right=0.97,
        top=0.88,
        bottom=0.12,
    )
    ax_top_lin = fig.add_subplot(gs[0, 0])
    ax_bot_lin = fig.add_subplot(gs[1, 0], sharex=ax_top_lin)
    ax_top_log = fig.add_subplot(gs[0, 1])
    ax_bot_log = fig.add_subplot(gs[1, 1], sharex=ax_top_log)

    # ------------------------------------------------------------------
    # Helper: draw one column (linear or log-log)
    # ------------------------------------------------------------------
    def _draw_column(ax_top, ax_bot, log_scale: bool) -> None:
        # --- bottom (main) axes ---
        ax_bot.scatter(
            x_done,
            y_done,
            c=c_done,
            alpha=0.6,
            edgecolors="none",
            s=25,
            label="completed",
            zorder=3,
        )

        if log_scale:
            valid = (x_done > 0) & (y_done > 0)
            x_fit = np.geomspace(x_done[valid].min(), x_done[valid].max(), 200)
            y_fit = np.exp(log_intercept) * x_fit**log_slope
            ax_bot.plot(
                x_fit,
                y_fit,
                color="tab:red",
                linewidth=1.5,
                label=f"power fit  (r={log_r:+.3f})",
                zorder=4,
            )
            ax_bot.set_xscale("log")
            ax_bot.set_yscale("log")
            ax_bot.set_xlabel(
                "Max norm. initial bound margin  [log]"
                if norm
                else "Max initial bound margin  [log]"
            )
            ax_bot.set_ylabel(f"{_branches_label(target).capitalize()}  [log]")
            ax_bot.set_title("Log–log scale")
        else:
            x_fit = np.linspace(x_done.min(), x_done.max(), 200)
            y_fit = slope * x_fit + intercept
            ax_bot.plot(
                x_fit,
                y_fit,
                color="tab:red",
                linewidth=1.5,
                label=f"linear fit  (r={pearson_r:+.3f})",
                zorder=4,
            )
            ax_bot.set_xlabel(
                "Max normalised initial bound margin\n(half-width / |model output|)"
                if norm
                else "Max initial bound margin  (half-width)"
            )
            ax_bot.set_ylabel(_branches_label(target).capitalize())
            ax_bot.set_title("Linear scale")

        ax_bot.grid(True, alpha=0.3, which="both" if log_scale else "major")

        # --- top (timeout) axes ---
        # Plot all incomplete runs at y=0.5 (arbitrary, axis hidden)
        y_band = np.full(x_inc.shape, 0.5)
        ax_top.scatter(
            x_inc, y_band, c=c_inc, alpha=0.6, edgecolors="none", s=25, zorder=3
        )

        if log_scale:
            ax_top.set_xscale("log")

        ax_top.set_ylim(0, 1)
        ax_top.set_yticks([0.5])
        ax_top.set_yticklabels(["∞"], fontsize=10)
        ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax_top.spines["bottom"].set_linestyle("--")
        ax_top.spines["bottom"].set_linewidth(0.8)
        ax_top.grid(True, axis="x", alpha=0.3, which="both" if log_scale else "major")

        # Shade the timeout band lightly
        ax_top.set_facecolor("#fff7ec")

        # Shared x-limits from all data
        ax_bot.spines["top"].set_linestyle("--")
        ax_bot.spines["top"].set_linewidth(0.8)

        _add_break_markers(ax_top, ax_bot)

    _draw_column(ax_top_lin, ax_bot_lin, log_scale=False)
    _draw_column(ax_top_log, ax_bot_log, log_scale=True)

    # Sync x-limits so incomplete points appear above the right completed points
    for ax_top, ax_bot in [(ax_top_lin, ax_bot_lin), (ax_top_log, ax_bot_log)]:
        ax_bot.autoscale(axis="x")

    # Global legend
    legend_els = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=c_done,
            markersize=8,
            label="completed",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=c_inc,
            markersize=8,
            label=f"{_incomplete_label(target)}  (∞)",
        ),
        Line2D([0], [0], color="tab:red", linewidth=1.5, label="fit (completed only)"),
    ]
    fig.legend(
        handles=legend_els,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.97),
        fontsize=9,
        framealpha=0.9,
    )

    fig.suptitle(
        f"Initial bound margin vs. {_branches_label(target)}", y=1.02
    )
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved scatter plot to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(
    search_dirs: Sequence[Path],
    output: Path,
    quiet: bool,
    norm: bool,
    target: float | str,
) -> None:
    print(
        f"Searching {len(search_dirs)} director(y/ies) for BaB runs …", file=sys.stderr
    )
    df_runs = _collect_runs(search_dirs, verbose=not quiet, norm=norm, target=target)
    print(f"Found {len(df_runs)} suitable runs.", file=sys.stderr)

    df = _aggregate_by_dataset(df_runs)
    print(f"Aggregated into {len(df)} dataset(s).", file=sys.stderr)

    _print_stats(df, target=target)
    _scatter_plot(df, output, norm=norm, target=target)

    runs_csv = output.with_stem(output.stem + "_runs").with_suffix(".csv")
    df_runs.to_csv(runs_csv, index=False)
    print(f"Saved per-run data to {runs_csv}")

    csv_path = output.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved per-dataset data to {csv_path}")


def _parse_target(s: str) -> float | str:
    if s == "exact":
        return "exact"
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(
        f"target must be 'exact' or a percentage like '10%' or '1%', got {s!r}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Analyse correlation between initial bound margin and total branches "
            "across BaB runs found in one or more output directories."
        )
    )
    parser.add_argument(
        "search_dirs",
        type=Path,
        nargs="+",
        metavar="DIR",
        help="Directories to search recursively for BaB run outputs (info.yaml).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("init_bounds_vs_num_branches.png"),
        help="Path for the output scatter-plot image (default: %(default)s).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress per-file loading messages.",
    )
    parser.add_argument(
        "--norm",
        choices=["on", "off"],
        default="on",
        help="Normalise initial bound margin by |model output| (default: on).",
    )
    parser.add_argument(
        "--target",
        type=_parse_target,
        default="exact",
        metavar="THRESHOLD",
        help=(
            "Branch count target: 'exact' (default) uses the total branch count; "
            "a percentage like '10%%' or '1%%' counts branches until the maximum "
            "normalised bound half-width across features drops to that fraction of "
            "the model output.  Runs that never reach the threshold are shown in "
            "the ∞ band."
        ),
    )
    args = parser.parse_args()
    main(
        args.search_dirs,
        args.output,
        args.quiet,
        norm=args.norm == "on",
        target=args.target,
    )
