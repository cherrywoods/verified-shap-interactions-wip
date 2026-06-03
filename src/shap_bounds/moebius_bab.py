# Copyright 2025 David Boetius
"""Certified bounds on the Möbius transform of coalitions.

The Möbius transform (or Harsanyi dividend) of a coalition ``T`` is

    m(T) = sum over S subseteq T of (-1)^{|T \\ S|} * v(S),

where ``v`` is the value function.  It is the basic building block of the Shapley
interaction indices.  This module bounds ``m(T)`` for a selection of target
coalitions by branch-and-bound over the coalition lattice, reusing the splitting
machinery of :mod:`coalition_branching`.

Reweighting
-----------
Branch-and-bound partitions the lattice into boxes.  We bound each target's
Möbius transform by summing, over all boxes, the contribution of the coalitions
``S subseteq T`` that fall inside the box.

A box contributes to ``m(T)`` only if it *can* contain a coalition ``S subseteq T``,
i.e. no feature outside ``T`` is included in the box.  Write ``I`` for the
features of ``T`` the box includes and ``F`` for the features of ``T`` it leaves
free.  The relevant coalitions are then ``S = I union A`` for ``A subseteq F``,
with Möbius weight ``(-1)^{|T| - |I| - |A|}``.  There are ``N = 2^{|F|}`` of
them, of which ``p`` carry a ``+`` sign and ``q`` a ``-`` sign, where

    p + q = N,    p - q = (-1)^{|T| - |I|}  if |F| = 0,  else  0.

Bounding every ``v(S)`` by the box's value bounds ``[L, U]`` gives the box's
contribution to ``m(T)``:

    lower bound:  p * L - q * U,
    upper bound:  p * U - q * L.

Summed over all boxes, these are certified bounds on ``m(T)``.  They tighten as
the features of ``T`` get resolved: while any feature of ``T`` is free the box
contributes only the slack ``2^{|F| - 1} * (L - U) <= 0`` to the lower bound (and
the mirror image to the upper bound); once all of ``T`` is fixed the box pins
down a single coalition and contributes its value bounds with the correct sign.
"""

import itertools as it
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import prod
from time import perf_counter
from typing import Literal
from warnings import warn

import jax
import jax.numpy as jnp
import numpy as np
from fmx import Box
from jaxtyping import Array, Bool, Real

from .branch_queue import BranchQueue
from .branch_stack import BranchStack
from .coalition_branching import (
    ComputeBounds,
    SplitScorer,
    SplitStrategy,
    ValueFn,
    split_coalitions,
    value_bounder,
)
from .logger import ConsoleLogger, Logger
from .priority_branch_store import PriorityBranchStore

SelectStrategy = Literal["max-diam", "min-diam", "fifo", "lifo"]

Coalition = Iterable[tuple[int, ...]]


@jax.tree_util.register_dataclass
@dataclass(eq=False, frozen=True)
class BranchData:
    """A batch of branches: a set of coalitions with bounds on its value."""

    coalitions: Box[Real[Array, " b *shape"]]  # boolean masks stored as float
    value_lb: Real[Array, " b"]
    value_ub: Real[Array, " b"]
    pruned: Bool[Array, " b"]


def coalitions_to_masks(
    coalitions: Sequence[Coalition], base_mask: Real[Array, " *shape"]
) -> Real[Array, " k *shape"]:
    """Convert each target coalition (a set of feature indices) into a mask."""
    masks = np.zeros((len(coalitions),) + base_mask.shape, dtype=float)
    for mask, coalition in zip(masks, coalitions, strict=True):
        for index in coalition:
            mask[index] = 1.0
    return jnp.asarray(masks)


def _prune_counts(
    fully_split: Bool[Array, " b"],
    tight_bounds: Bool[Array, " b"],
    invalid_bounds: Bool[Array, " b"],
) -> dict[str, int]:
    """Count, by category, the branches pruned in one step (for logging)."""
    return {
        "fully_split": fully_split.sum().item(),
        "tight_bounds": (tight_bounds & ~fully_split).sum().item(),
        "invalid_bounds": invalid_bounds.sum().item(),
        "pruned": (fully_split | tight_bounds | invalid_bounds).sum().item(),
    }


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

    This performs branch-and-bound over coalitions of input features (see
    :mod:`coalition_branching` for the coalition representation) and reweights
    the resulting branches into bounds on the Möbius transform of each target
    coalition (see the module docstring for the reweighting).

    Args:
        value_fn: The value function evaluating a batch of coalitions.  Each
            coalition is a boolean mask of the input features; the output is the
            value of that coalition.
        base_mask: A mask with the correct shape (its values are ignored).
        coalitions: The target coalitions whose Möbius transform to bound, each
            given as a set of feature indices.  Defaults to every non-empty
            coalition, i.e. the full Möbius transform (this is ``2 ** n - 1``
            targets, so only practical for a small number of features ``n``).
        compute_bounds: The bound-propagation method for the branch value bounds.
        fast_compute_bounds: A faster method used by some splitting heuristics.
        select_strategy: How to pick the next branch to split.
            - ``max-diam``/``min-diam``: largest/smallest contribution width.
            - ``fifo``/``lifo``: breadth-first/depth-first.
        split_strategy: How to pick the feature to split (see :class:`SplitScorer`).
        batch_size: The number of branches processed together.
        jit: Whether to just-in-time compile the branch-and-bound step.
        log: A :class:`Logger`, or ``True`` for a :class:`ConsoleLogger`, or
            ``False`` to disable logging.

    Yields:
        A :class:`Box` bounding the Möbius transform of each target coalition,
        refined after every iteration.
    """
    if coalitions is None:  # default to every non-empty coalition
        indices = jnp.indices(base_mask.shape).reshape(base_mask.ndim, -1).T
        features = [tuple(index) for index in indices.tolist()]
        coalitions = [
            combination
            for size in range(1, len(features) + 1)
            for combination in it.combinations(features, size)
        ]

    num_features = prod(base_mask.shape)
    feature_axes = tuple(range(1, base_mask.ndim + 1))
    targets = coalitions_to_masks(coalitions, base_mask)
    targets_flat = targets.reshape(len(coalitions), num_features)  # [k, f]

    batch_size = min(batch_size, 2**num_features)
    if log is True:
        log = ConsoleLogger()
    if log is not False:
        log.log_config(
            "multi_moebius_bab",
            coalitions=coalitions,
            compute_bounds=compute_bounds,
            fast_compute_bounds=fast_compute_bounds,
            select_strategy=select_strategy,
            split_strategy=split_strategy,
            batch_size=batch_size,
            jit=jit,
        )
    start_time = perf_counter()

    bound_value = value_bounder(value_fn, compute_bounds)
    score_split = SplitScorer(
        value_fn, split_strategy, compute_bounds, fast_compute_bounds
    )

    def target_weights(
        coalitions: Box,
    ) -> tuple[Bool[Array, " k b"], Real[Array, " k b"], Real[Array, " k b"]]:
        """Per (target, box): does it contribute, how many relevant coalitions
        ``num_relevant`` does it hold, and what is their signed count
        ``net_sign = p - q``."""
        lb, ub = coalitions
        num_boxes = lb.shape[0]
        included = lb.reshape(num_boxes, num_features)[None]  # [1, b, f]
        free = (ub - lb).reshape(num_boxes, num_features)[None]
        target = targets_flat[:, None, :]  # [k, 1, f]

        # A box contributes iff no feature outside the target is included.
        contributes = jnp.sum((1.0 - target) * included, axis=-1) == 0.0
        num_free = jnp.sum(target * free, axis=-1)  # |F|
        num_excluded = jnp.sum(target * (1.0 - included), axis=-1)  # |T| - |I|
        num_relevant = jnp.exp2(num_free)  # 2^{|F|}
        sign = 1.0 - 2.0 * (num_excluded % 2.0)  # (-1)^{|T| - |I|}
        net_sign = jnp.where(num_free == 0.0, sign, 0.0)
        return contributes, num_relevant, net_sign

    def moebius_bounds(
        coalitions: Box,
        value_lb: Real[Array, " b"],
        value_ub: Real[Array, " b"],
        pruned: Bool[Array, " b"],
    ) -> Box:
        contributes, num_relevant, net_sign = target_weights(coalitions)
        # number of +/- signed relevant coalitions
        p, q = (num_relevant + net_sign) / 2.0, (num_relevant - net_sign) / 2.0
        keep = contributes & (pruned[None, :] == 0)
        lower = jnp.where(keep, p * value_lb - q * value_ub, 0.0).sum(axis=-1)
        upper = jnp.where(keep, p * value_ub - q * value_lb, 0.0).sum(axis=-1)
        return Box(lower, upper)

    def selection_priority(branches: BranchData) -> Real[Array, " b"] | None:
        """The priority deciding the order in which branches are split."""
        match select_strategy:
            case "max-diam" | "min-diam":
                contributes, num_relevant, _ = target_weights(branches.coalitions)
                width = branches.value_ub - branches.value_lb
                diameters = jnp.sum(
                    jnp.where(contributes, num_relevant * width, 0.0), axis=0
                )
                scores = diameters if select_strategy == "max-diam" else -diameters
                return jnp.where(branches.pruned, -jnp.inf, scores)
            case "fifo" | "lifo":
                return None
            case _:
                raise ValueError(f"Invalid select strategy: {select_strategy}")

    def to_prune(
        coalitions: Box, value_lb: Real[Array, " b"], value_ub: Real[Array, " b"]
    ) -> tuple[Bool[Array, " b"], ...]:
        """Which branches to prune, and why (for logging)."""
        lb, ub = coalitions
        fully_split = (lb == ub).all(axis=feature_axes)  # a single coalition
        tight_bounds = jnp.isclose(value_ub, value_lb)
        invalid_bounds = ~tight_bounds & (value_ub < value_lb)  # floating-point slip
        prune = fully_split | tight_bounds | invalid_bounds
        return prune, fully_split, tight_bounds, invalid_bounds

    def bab_step(batch: BranchData):
        """Split a batch and report the change to the global Möbius bounds."""
        old_bounds = moebius_bounds(
            batch.coalitions, batch.value_lb, batch.value_ub, batch.pruned
        )
        children = split_coalitions(batch.coalitions, score_split(batch.coalitions))
        child_lb, child_ub = bound_value(children).concrete
        # Children inherit their parent's pruning status for the bounds update.
        parent_pruned = jnp.concatenate([batch.pruned, batch.pruned])
        new_bounds = moebius_bounds(children, child_lb, child_ub, parent_pruned)

        prune, *prune_info = to_prune(children, child_lb, child_ub)
        new_branches = BranchData(children, child_lb, child_ub, prune)
        return (
            new_branches,
            selection_priority(new_branches),
            old_bounds,
            new_bounds,
            prune_info,
        )

    def drop_pruned(branches: BranchData) -> BranchData:
        return jax.tree.map(lambda a: a[~branches.pruned], branches)

    if jit:
        bab_step = jax.jit(bab_step)

    # Root branch: the box of all coalitions.
    root = Box(
        jnp.zeros((1,) + base_mask.shape, dtype=base_mask.dtype),
        jnp.ones((1,) + base_mask.shape, dtype=base_mask.dtype),
    )

    # Prefill a full batch by splitting greedily from the root, deferring the
    # (expensive) value bounding until the batch is complete.
    root_scores = score_split(root)
    boxes = root
    while boxes.shape[0] < batch_size:
        boxes = split_coalitions(boxes, root_scores)
    value_lb, value_ub = bound_value(boxes).concrete
    prune, *prune_info = to_prune(boxes, value_lb, value_ub)
    # The batch is at most as large as the lattice, so no branch is split
    # invalidly yet and every branch counts towards the bounds.
    not_pruned = jnp.zeros(boxes.shape[0], dtype=bool)
    bounds = moebius_bounds(boxes, value_lb, value_ub, not_pruned)
    prefilled = BranchData(boxes, value_lb, value_ub, prune)

    total = _prune_counts(*prune_info)
    if log is not False:
        log.log_iter_stats(
            "multi_moebius_bab",
            0,
            num_branches=boxes.shape[0],
            num_fully_split=total["fully_split"],
            num_tight=total["tight_bounds"],
            num_invalid_bounds=total["invalid_bounds"],
        )
        log.log_bounds(
            "multi_moebius_bab",
            0,
            bounds,
            name="m",
            runtime=perf_counter() - start_time,
        )

    yield Box(bounds[0].squeeze(), bounds[1].squeeze())

    match select_strategy:
        case "fifo":
            branches = BranchQueue(drop_pruned(prefilled), batch_size)
        case "lifo":
            branches = BranchStack(drop_pruned(prefilled), batch_size)
        case _:
            branches = PriorityBranchStore(
                selection_priority(prefilled), prefilled, batch_size
            )
            branches.drop(max_priority=-float("inf"))

    lower, upper = bounds
    for i in it.count(1):
        if len(branches) == 0 or jnp.allclose(lower, upper):
            break

        batch = branches.pop()
        new_branches, priority, old_bounds, new_bounds, prune_info = bab_step(batch)

        # Replace the popped branches' contribution by their children's.
        lower = lower - old_bounds[0] + new_bounds[0]
        upper = upper - old_bounds[1] + new_bounds[1]
        yield Box(lower.squeeze(), upper.squeeze())

        if isinstance(branches, PriorityBranchStore):
            branches.insert(priority, new_branches)
            branches.drop(max_priority=-float("inf"))
        else:
            # Pruned branches keep their contribution in the global bounds above.
            branches.insert(drop_pruned(new_branches))

        counts = _prune_counts(*prune_info)
        if counts["invalid_bounds"] > 0 and total["invalid_bounds"] == 0:
            warn(
                "Encountered invalid value bounds. Number of branches with "
                f"invalid bounds: {counts['invalid_bounds']}",
                stacklevel=1,
            )
        for key in total:
            total[key] += counts[key]

        if log is not False:
            log.log_iter_stats(
                "multi_moebius_bab",
                i,
                num_branches=len(branches),
                num_fully_split=counts["fully_split"],
                num_tight=counts["tight_bounds"],
                num_invalid_bounds=counts["invalid_bounds"],
            )
            log.log_bounds(
                "multi_moebius_bab",
                i,
                Box(lower, upper),
                name="m",
                runtime=perf_counter() - start_time,
            )
            log.log_stats(
                "multi_moebius_bab",
                {"iterations": i},
                temporary=True,
                total_branches=total["tight_bounds"] + total["fully_split"],
                total_tight_bounds=total["tight_bounds"],
                total_fully_split=total["fully_split"],
                total_invalid_bounds=total["invalid_bounds"],
            )

    if log is not False:
        log.log_stats(
            "multi_moebius_bab",
            {"iterations": i},
            total_branches=total["pruned"],
            total_tight_bounds=total["tight_bounds"],
            total_fully_split=total["fully_split"],
            total_invalid_bounds=total["invalid_bounds"],
        )
