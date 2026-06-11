# Copyright 2025 David Boetius
"""Shared runners for the interaction-index reference and estimator experiments.

These mirror ``exact_shap.py`` and ``estimate.py`` for the interaction indices
(Möbius, SII, Shapley-Taylor), comparing the ``shapiq`` reference values and
sampling estimators against our certified branch-and-bound bounds.
"""

from collections import defaultdict
from pathlib import Path

import jax
from tqdm import tqdm

from shap_bounds.logger import ConsoleLogger, FileLogger, JoinLoggers
from shap_bounds.timer import Timer

from .argument_parser import CmdArgs
from .runstats import machine_and_code_details


class _TimeoutError(Exception):
    pass


def run_exact_interactions(args: CmdArgs, local_output_dir: Path) -> None:
    """Compute exact interaction indices (the reference) for the target coalitions."""
    exact = args.exact_interaction()
    loggers = [] if args.silent else [ConsoleLogger()]
    timer = Timer()

    with FileLogger(args.out_dir(local_output_dir)) as file_logger:
        logger = JoinLoggers(*loggers, file_logger)
        logger.log_config("run_details", machine_and_code_details())
        logger.log_config("cmd_args", args.all_arguments)

        with timer["exact"] as timer_context:
            values = exact()

        logger.log_stats(
            "overall",
            {
                "runtime": timer_context.runtime,
                "index": args.interaction_index,
                "values": values,
            },
        )


def run_estimate_interactions(args: CmdArgs, local_output_dir: Path) -> None:
    """Estimate interaction indices over a range of budgets and seeds (shapiq)."""
    num_samples = args.num_samples
    estimator = args.interaction_estimator()
    seeds = [args.seed] if args.random_seeds is None else args.random_seeds

    loggers = [] if args.silent else [ConsoleLogger()]
    timer = Timer()

    with FileLogger(args.out_dir(local_output_dir)) as file_logger:
        logger = JoinLoggers(*loggers, file_logger)
        logger.log_config("run_details", machine_and_code_details())
        logger.log_config("cmd_args", args.all_arguments)
        logger.log_config("further_stats", args.further_run_stats)

        runtimes = defaultdict(list)
        try:
            progress = tqdm(total=sum(n * len(seeds) for n in num_samples))
            for n in num_samples:
                for seed in seeds:
                    with timer["estimate"] as timer_context:
                        values = estimator(num_samples=n, seed=seed)
                    runtime = timer_context.runtime
                    if args.timeout is not None and runtime > args.timeout:
                        raise _TimeoutError()

                    logger.log_iter_stats(
                        "estimate", (n, seed), {"runtime": runtime}, **values
                    )
                    runtimes[n].append(runtime)
                    progress.update(n)
        except jax.errors.JaxRuntimeError:  # catch out of memory errors
            print("Out of memory error. Stopping experiment.")
        except _TimeoutError:
            print(f"Timeout reached for {n} samples. Stopping experiment.")
        finally:
            logger.log_stats("overall", {"runtimes": runtimes})
