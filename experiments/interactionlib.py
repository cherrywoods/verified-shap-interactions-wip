# Copyright 2025 David Boetius
"""Bridge to the ``shapiq`` library for exact and estimated interaction indices.

These provide reference (exact) interaction values and sampling-based estimator
baselines to compare against our certified branch-and-bound bounds, mirroring
:mod:`experiments.shaplib` for SHAP values.
"""

from collections.abc import Callable, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
import shapiq

#: Map our index names to the ``shapiq`` index identifiers.
INDEX_NAMES = {
    "moebius": "Moebius",
    "sii": "SII",
    "stii": "STII",
    "k-sii": "k-SII",
    "fsii": "FSII",
}

Coalition = Sequence[tuple[int, ...]]


def shapiq_index(index: str) -> str:
    try:
        return INDEX_NAMES[index.lower()]
    except KeyError:
        raise ValueError(f"Unknown interaction index: {index}") from None


def make_game(value_function: Callable) -> Callable[[np.ndarray], np.ndarray]:
    """Adapt a coalition value function to the ``shapiq`` game interface.

    ``shapiq`` calls the game with a binary coalition matrix ``[batch, n]`` and
    expects the corresponding values ``[batch]``.
    """

    def game(coalitions: np.ndarray) -> np.ndarray:
        # shapiq may pass a single coalition as a 1-D array; normalise to a batch.
        coalitions = np.atleast_2d(np.asarray(coalitions))
        values = value_function(jnp.asarray(coalitions, dtype=float))
        return np.atleast_1d(np.asarray(values, dtype=float))

    return game


def _players(coalition: Coalition) -> tuple[int, ...]:
    return tuple(sorted(index[0] for index in coalition))


def _select(
    interaction_values: Any, coalitions: Sequence[Coalition]
) -> dict[str, float]:
    """Pick out the values of the requested target coalitions, keyed by label."""
    selected = {}
    for coalition in coalitions:
        players = _players(coalition)
        selected["-".join(map(str, players))] = float(interaction_values[players])
    return selected


def exact_interaction_values(
    value_function: Callable,
    num_players: int,
    index: str,
    order: int,
    coalitions: Sequence[Coalition],
) -> dict[str, float]:
    """Exact interaction index of each target coalition (via ``shapiq``)."""
    computer = shapiq.ExactComputer(make_game(value_function), n_players=num_players)
    interaction_values = computer(index=shapiq_index(index), order=order)
    return _select(interaction_values, coalitions)


def build_approximator(
    name: str, num_players: int, order: int, index: str, seed: int
) -> "shapiq.approximator.Approximator":
    """Build a ``shapiq`` approximator for the given index."""
    key = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    common = dict(
        n=num_players, max_order=order, index=shapiq_index(index), random_state=seed
    )
    match key:
        case "shapiq":
            return shapiq.SHAPIQ(**common)
        case "svarmiq":
            return shapiq.SVARMIQ(**common)
        case "kernelshapiq":
            return shapiq.KernelSHAPIQ(**common)
        case "inconsistentkernelshapiq":
            return shapiq.InconsistentKernelSHAPIQ(**common)
        case "permutationsampling" | "permutation":
            match index.lower():
                case "sii":
                    cls = shapiq.PermutationSamplingSII
                case "stii":
                    cls = shapiq.PermutationSamplingSTII
                case _:
                    raise ValueError(
                        f"Permutation sampling is not available for index {index}."
                    )
            return cls(n=num_players, max_order=order, random_state=seed)
        case _:
            raise ValueError(f"Unknown interaction estimator: {name}")


def estimate_interaction_values(
    value_function: Callable,
    num_players: int,
    index: str,
    order: int,
    coalitions: Sequence[Coalition],
    *,
    approximator: str,
    budget: int,
    seed: int,
) -> dict[str, float]:
    """Estimate the interaction index of each target coalition (via ``shapiq``)."""
    approx = build_approximator(approximator, num_players, order, index, seed)
    interaction_values = approx.approximate(
        budget=budget, game=make_game(value_function)
    )
    return _select(interaction_values, coalitions)
