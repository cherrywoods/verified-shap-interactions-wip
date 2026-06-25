# Copyright 2025 David Boetius
"""Certified bounds on the top-order Faithful Shapley Interaction Index (Faith-Shap).

The Faith-Shap index of order ``k`` (Tsai, Yeh & Ravikumar, 2023) is the order-``k``
interaction model that best (Shapley-kernel-weighted) least-squares fits the value
function subject to efficiency.  **This module implements only the top-order
interactions** ``|S| = k``, which -- unlike the lower orders -- fit the shared
driver exactly, like SII / STII.  For ``k = 1`` it is the Shapley value.

(The lower orders ``|S| < k`` are not yet supported: their per-coalition weight
mixes orders and does not factor into a single nonnegative outside weight; see the
project notes.)

Reweighting
-----------
The top-order Faith-Shap value is a weighted sum of discrete derivatives over the
features outside ``S`` (Tsai et al., Eqn 17):

    FSII(S) = c(k) * sum over T subseteq N\\S of  kappa(|T|) * delta_S v(T),  |S| = k,

with ``c(k) = (2k - 1)! / ((k - 1)!)^2`` and ``kappa(s) = (k+s-1)! (n-s-1)! / (n+k-1)!``.
The derivative ``delta_S`` gives the shared Möbius sign over ``S``'s features (the
``p``/``q`` counts of :mod:`~shap_bounds.interaction_bab`), and ``kappa`` is a
nonnegative kernel over the outside features.  Summed over a box that includes
``i_o`` and leaves ``f_o`` outside features free, the kernel has the closed form
(a Beta integral) -- the box's *outside weight*:

    G = c(k) * sum over B subseteq F_O of kappa(i_o + |B|)
      = c(k) * i_o! * (n - i_o - f_o - 1)! / (n + k - f_o - 1)!.

The box's contribution to ``FSII(S)`` is then ``G * (p * L - q * U)`` (lower) and
``G * (p * U - q * L)`` (upper), bounding ``v`` over the box by ``[L, U]``.
"""

import math
from collections.abc import Sequence
from math import prod

import jax.numpy as jnp
from jax.scipy.special import gammaln
from jaxtyping import Array, Real

from .coalition_branching import ComputeBounds, SplitStrategy, ValueFn
from .interaction_bab import (
    Coalition,
    SelectStrategy,
    coalitions_of_order,
    interaction_bab,
    outside_counts,
)
from .logger import Logger


def fsii_weight(order: int):
    """Top-order Faith-Shap outside weight for a fixed interaction order ``k``.

    ``G = c(k) * i_o! (n-i_o-f_o-1)! / (n+k-f_o-1)!`` with ``c(k) = (2k-1)!/((k-1)!)^2``
    and ``i_o``/``f_o`` the included/free outside features.  Computed via log-gammas
    for numerical stability.  All targets must have size ``k`` (the top order).
    """
    log_c = math.lgamma(2 * order) - 2 * math.lgamma(order)  # log c(k)

    def weight(coalitions, targets_flat: Real[Array, " k f"]) -> Real[Array, " k b"]:
        num_features = targets_flat.shape[-1]
        i_o, f_o = outside_counts(coalitions, targets_flat)  # [k, b]
        log_weight = (
            log_c
            + gammaln(order + i_o)  # (k + i_o - 1)!
            + gammaln(num_features - i_o - f_o)  # (n - i_o - f_o - 1)!
            - gammaln(num_features + order - f_o)  # (n + k - f_o - 1)!
        )
        return jnp.exp(log_weight)

    return weight


def multi_fsii_bab(
    value_fn: ValueFn,
    base_mask: Real[Array, " *shape"],
    order: int,
    coalitions: Sequence[Coalition] | None = None,
    compute_bounds: ComputeBounds = "crown_ibp",
    fast_compute_bounds: ComputeBounds = "ibp",
    select_strategy: SelectStrategy = "max-diam",
    split_strategy: SplitStrategy = "smears",
    batch_size: int = 1024,
    jit: bool = True,
    log: Logger | bool = True,
):
    """Compute and iteratively refine bounds on top-order Faith-Shap indices.

    Args:
        value_fn: The value function evaluating a batch of coalitions.  Each
            coalition is a boolean mask of the input features; the output is the
            value of that coalition.
        base_mask: A mask with the correct shape (its values are ignored).
        order: The interaction order ``k`` of the index.  All target coalitions
            must have size exactly ``order`` (only the top order is supported).
        coalitions: The target coalitions whose interaction index to bound, each
            given as a set of feature indices.  Defaults to every coalition of
            size ``order``; for ``order = 1`` the singletons are the Shapley values.

    See :func:`~shap_bounds.interaction_bab.interaction_bab` for the remaining
    arguments.

    Yields:
        A :class:`~fmx.Box` bounding the top-order Faith-Shap index of each target
        coalition, refined after every iteration.
    """
    num_features = prod(base_mask.shape)
    if not 1 <= order <= num_features:
        raise ValueError(f"order must be in 1..{num_features}, got {order}.")

    if coalitions is None:
        coalitions = coalitions_of_order(base_mask, order)
    else:
        coalitions = [tuple(coalition) for coalition in coalitions]
        if any(len(coalition) != order for coalition in coalitions):
            raise ValueError(
                f"top-order Faith-Shap (order {order}) only supports coalitions of "
                f"size {order}; the lower orders are not implemented."
            )

    return interaction_bab(
        value_fn,
        base_mask,
        coalitions,
        fsii_weight(order),
        method_name="multi_fsii_bab",
        symbol="I_FS",
        compute_bounds=compute_bounds,
        fast_compute_bounds=fast_compute_bounds,
        select_strategy=select_strategy,
        split_strategy=split_strategy,
        batch_size=batch_size,
        jit=jit,
        log=log,
    )
