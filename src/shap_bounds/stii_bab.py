# Copyright 2025 David Boetius
"""Certified bounds on the Shapley-Taylor Interaction Index of coalitions.

The Shapley-Taylor Interaction Index of order ``k`` (Sundararajan, Dhamdhere &
Agarwal, 2020) assigns a value to every coalition ``T`` with ``1 <= |T| <= k``:

* for ``|T| < k`` it is the Möbius dividend (the discrete ``T``-derivative at the
  empty set):

      STII(T) = delta_T v(empty) = m(T);

* for ``|T| = k`` (the top order) it averages the discrete derivative over all
  subsets of the other features:

      STII(T) = (k / n) * sum over S subseteq N\\T of
                    binom(n - 1, |S|)^{-1} * delta_T v(S),

  with ``delta_T v(S) = sum over W subseteq T of (-1)^{|T| - |W|} v(S u W)``.

For ``k = 1`` this is exactly the Shapley value.  This module bounds ``STII(T)``
for a selection of target coalitions via
:func:`~shap_bounds.interaction_bab.interaction_bab`.

Reweighting
-----------
As for the other indices (see :mod:`~shap_bounds.interaction_bab`), the weight of
a coalition ``C`` factors into the Möbius sign over the features *of* ``T`` (the
shared counts ``p``/``q``) times an *outside weight* over the features *not in*
``T``.  The outside weight depends on the target's size:

* ``|T| < k``: the Möbius indicator that no feature outside ``T`` is included;
* ``|T| = k``: the top-order kernel ``(k / n) * binom(n - 1, |C \\ T|)^{-1}``,
  summed over the free outside sub-coalitions, which has the closed form

      G = k * i_o! * (n - 1 - i_o - f_o)! / (n - f_o)!,

  where ``i_o``/``f_o`` are the included/free features outside ``T``.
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
    OutsideWeight,
    SelectStrategy,
    coalitions_up_to_order,
    interaction_bab,
    outside_counts,
)
from .logger import Logger


def stii_weight(order: int) -> OutsideWeight:
    """The Shapley-Taylor outside weight for a fixed interaction order.

    Targets below the top order reduce to the Möbius indicator (no feature
    outside ``T`` included); top-order targets carry the averaged Shapley-Taylor
    kernel ``G = order * i_o! (n-1-i_o-f_o)! / (n-f_o)!``, computed via log-gammas
    for numerical stability.
    """
    log_order = math.log(order)

    def weight(coalitions, targets_flat: Real[Array, " k f"]) -> Real[Array, " k b"]:
        num_features = targets_flat.shape[-1]
        i_o, f_o = outside_counts(coalitions, targets_flat)  # [k, b]

        top = jnp.exp(
            log_order
            + gammaln(i_o + 1.0)
            + gammaln(num_features - i_o - f_o)  # (n - 1 - i_o - f_o)!
            - gammaln(num_features - f_o + 1.0)  # (n - f_o)!
        )
        # Below the top order the index is the Möbius dividend.
        contributes = (i_o == 0.0).astype(targets_flat.dtype)
        is_top_order = (targets_flat.sum(axis=-1) == order)[:, None]
        return jnp.where(is_top_order, top, contributes)

    return weight


def multi_stii_bab(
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
    """Compute and iteratively refine bounds on Shapley-Taylor Interaction Indices.

    Args:
        value_fn: The value function evaluating a batch of coalitions.  Each
            coalition is a boolean mask of the input features; the output is the
            value of that coalition.
        base_mask: A mask with the correct shape (its values are ignored).
        order: The interaction order ``k`` of the index.  Target coalitions must
            have size at most ``order``.
        coalitions: The target coalitions whose interaction index to bound, each
            given as a set of feature indices.  Defaults to every coalition of
            size ``1..order``; the singletons of an order-1 index are the Shapley
            values.

    See :func:`~shap_bounds.interaction_bab.interaction_bab` for the remaining
    arguments.

    Yields:
        A :class:`~fmx.Box` bounding the Shapley-Taylor Interaction Index of each
        target coalition, refined after every iteration.
    """
    num_features = prod(base_mask.shape)
    if not 1 <= order <= num_features:
        raise ValueError(f"order must be in 1..{num_features}, got {order}.")

    if coalitions is None:
        coalitions = coalitions_up_to_order(base_mask, order)
    else:
        coalitions = [tuple(coalition) for coalition in coalitions]
        largest = max((len(coalition) for coalition in coalitions), default=0)
        if largest > order:
            raise ValueError(
                f"Shapley-Taylor index of order {order} is undefined for "
                f"coalitions larger than {order} (got size {largest})."
            )

    return interaction_bab(
        value_fn,
        base_mask,
        coalitions,
        stii_weight(order),
        method_name="multi_stii_bab",
        symbol="I_ST",
        compute_bounds=compute_bounds,
        fast_compute_bounds=fast_compute_bounds,
        select_strategy=select_strategy,
        split_strategy=split_strategy,
        batch_size=batch_size,
        jit=jit,
        log=log,
    )
