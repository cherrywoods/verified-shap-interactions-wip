# Copyright 2025 David Boetius
"""Certified bounds on the Shapley Interaction Index of coalitions.

The Shapley Interaction Index (Grabisch & Roubens, 1999) of a coalition ``T`` is

    SII(T) = sum over S subseteq N\\T of  gamma(|S|) * delta_T v(S),

where ``delta_T v(S) = sum over W subseteq T of (-1)^{|T| - |W|} * v(S u W)`` is
the discrete ``T``-derivative of ``v`` at ``S`` and

    gamma(s) = (m - s)! * s! / (m + 1)!,   m = |N| - |T|,

is the Shapley kernel weight over the ``m`` features outside ``T``.  For
``|T| = 1`` it recovers the Shapley value.  This module bounds ``SII(T)`` for a
selection of target coalitions via
:func:`~shap_bounds.interaction_bab.interaction_bab`.

Reweighting
-----------
Writing each coalition as ``C = (C \\ T) u (C n T)`` turns the index into a
weighted sum over *all* coalitions,

    SII(T) = sum over C of  gamma(|C \\ T|) * (-1)^{|T| - |C n T|} * v(C).

This is the Möbius transform's sign over the features *of* ``T`` (the shared
counts ``p``/``q`` of :mod:`~shap_bounds.interaction_bab`), multiplied by the
Shapley kernel ``gamma`` over the features *outside* ``T``.  For a box that
includes ``i_o`` and leaves ``f_o`` of the outside features free, summing the
kernel over the free outside sub-coalitions gives a closed form -- the box's
*outside weight*:

    G = sum over B subseteq F_O of gamma(i_o + |B|)
      = i_o! * (m - i_o - f_o)! / (m - f_o + 1)!.

The box's contribution to ``SII(T)`` is then ``G * (p * L - q * U)`` (lower) and
``G * (p * U - q * L)`` (upper), bounding ``v`` over the box by ``[L, U]``.  The
Möbius transform is the special case where ``G`` collapses to the indicator that
no outside feature is included.
"""

from collections.abc import Sequence

import jax.numpy as jnp
from jax.scipy.special import gammaln
from jaxtyping import Array, Real

from .coalition_branching import ComputeBounds, SplitStrategy, ValueFn
from .interaction_bab import Coalition, SelectStrategy, interaction_bab
from .logger import Logger


def sii_weight(coalitions, targets_flat: Real[Array, " k f"]) -> Real[Array, " k b"]:
    """The Shapley kernel weight of a box's features outside the target ``T``.

    Sums the Shapley kernel over every sub-coalition of the free outside features:
    ``G = i_o! * (m - i_o - f_o)! / (m - f_o + 1)!`` with ``m = n - |T|``,
    ``i_o``/``f_o`` the included/free outside features.  Computed via log-gammas
    for numerical stability.
    """
    lb, ub = coalitions
    num_features = targets_flat.shape[-1]
    included = lb.reshape(lb.shape[0], num_features)  # [b, f]
    free = (ub - lb).reshape(lb.shape[0], num_features)  # [b, f]
    outside = 1.0 - targets_flat  # [k, f]

    m = (num_features - targets_flat.sum(axis=-1))[:, None]  # n - |T|, [k, 1]
    i_o = outside @ included.T  # included outside features, [k, b]
    f_o = outside @ free.T  # free outside features, [k, b]

    log_weight = (
        gammaln(i_o + 1.0) + gammaln(m - i_o - f_o + 1.0) - gammaln(m - f_o + 2.0)
    )
    return jnp.exp(log_weight)


def multi_sii_bab(
    value_fn: ValueFn,
    base_mask: Real[Array, " *shape"],
    coalitions: Sequence[Coalition] | None = None,
    compute_bounds: ComputeBounds = "crown_ibp",
    fast_compute_bounds: ComputeBounds = "ibp",
    select_strategy: SelectStrategy = "max-diam",
    split_strategy: SplitStrategy = "smears",
    batch_size: int = 1024,
    jit: bool = True,
    log: Logger | bool = True,
):
    """Compute and iteratively refine bounds on Shapley Interaction Indices.

    Args:
        value_fn: The value function evaluating a batch of coalitions.  Each
            coalition is a boolean mask of the input features; the output is the
            value of that coalition.
        base_mask: A mask with the correct shape (its values are ignored).
        coalitions: The target coalitions whose interaction index to bound, each
            given as a set of feature indices.  Defaults to every non-empty
            coalition (``2 ** n - 1`` targets, so only practical for a small
            number of features ``n``); the singletons are the Shapley values.

    See :func:`~shap_bounds.interaction_bab.interaction_bab` for the remaining
    arguments.

    Yields:
        A :class:`~fmx.Box` bounding the Shapley Interaction Index of each target
        coalition, refined after every iteration.
    """
    return interaction_bab(
        value_fn,
        base_mask,
        coalitions,
        sii_weight,
        method_name="multi_sii_bab",
        symbol="I",
        compute_bounds=compute_bounds,
        fast_compute_bounds=fast_compute_bounds,
        select_strategy=select_strategy,
        split_strategy=split_strategy,
        batch_size=batch_size,
        jit=jit,
        log=log,
    )
