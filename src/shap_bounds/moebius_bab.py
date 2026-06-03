# Copyright 2025 David Boetius
"""Certified bounds on the Möbius transform of coalitions.

The Möbius transform (or Harsanyi dividend) of a coalition ``T`` is

    m(T) = sum over S subseteq T of (-1)^{|T \\ S|} * v(S),

where ``v`` is the value function.  It is the basic building block of the Shapley
interaction indices.  This module bounds ``m(T)`` for a selection of target
coalitions via :func:`~shap_bounds.interaction_bab.interaction_bab`.

As a weighted sum over all coalitions, the Möbius transform is

    m(T) = sum over C of [C subseteq T] * (-1)^{|T| - |C|} * v(C),

i.e. only coalitions ``C subseteq T`` contribute.  In the interaction-index
factorisation (see :mod:`~shap_bounds.interaction_bab`), the sign and counts
``p``/``q`` over the free features of ``T`` are the shared part, and the *outside
weight* of a box is simply the indicator that no feature outside ``T`` is
included -- the only configuration in which a coalition ``C subseteq T`` survives.

The bounds tighten as the features of ``T`` get resolved: while any feature of
``T`` is free the box only contributes the slack ``2^{|F| - 1} * (L - U) <= 0``
to the lower bound (and its mirror to the upper bound); once all of ``T`` is
fixed the box pins down a single coalition and contributes its value bounds with
the correct sign.
"""

from collections.abc import Sequence

from jaxtyping import Array, Real

from .coalition_branching import ComputeBounds, SplitStrategy, ValueFn
from .interaction_bab import Coalition, SelectStrategy, interaction_bab
from .logger import Logger


def moebius_weight(
    coalitions, targets_flat: Real[Array, " k f"]
) -> Real[Array, " k b"]:
    """A box contributes a Möbius term iff no feature outside ``T`` is included."""
    lb, _ = coalitions
    included = lb.reshape(lb.shape[0], targets_flat.shape[-1])  # [b, f]
    outside_included = (1.0 - targets_flat) @ included.T  # [k, b]
    return (outside_included == 0.0).astype(lb.dtype)


def multi_moebius_bab(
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
    """Compute and iteratively refine bounds on Möbius transforms.

    Args:
        value_fn: The value function evaluating a batch of coalitions.  Each
            coalition is a boolean mask of the input features; the output is the
            value of that coalition.
        base_mask: A mask with the correct shape (its values are ignored).
        coalitions: The target coalitions whose Möbius transform to bound, each
            given as a set of feature indices.  Defaults to every non-empty
            coalition, i.e. the full Möbius transform (``2 ** n - 1`` targets, so
            only practical for a small number of features ``n``).

    See :func:`~shap_bounds.interaction_bab.interaction_bab` for the remaining
    arguments.

    Yields:
        A :class:`~fmx.Box` bounding the Möbius transform of each target
        coalition, refined after every iteration.
    """
    return interaction_bab(
        value_fn,
        base_mask,
        coalitions,
        moebius_weight,
        method_name="multi_moebius_bab",
        symbol="m",
        compute_bounds=compute_bounds,
        fast_compute_bounds=fast_compute_bounds,
        select_strategy=select_strategy,
        split_strategy=split_strategy,
        batch_size=batch_size,
        jit=jit,
        log=log,
    )
