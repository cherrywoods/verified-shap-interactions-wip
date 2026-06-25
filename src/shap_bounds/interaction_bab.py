# Copyright 2025 David Boetius
"""Branch-and-bound for interaction indices over the coalition lattice.

Several interaction indices of a coalition ``T`` share the same shape: a weighted
sum over *all* coalitions,

    index(T) = sum over C of weight(C, T) * v(C),

which branch-and-bound bounds by partitioning the coalition lattice (see
:mod:`coalition_branching`) and summing each box's contribution.  Within a box,
the weight of a coalition factors into

  * a sign over the features *of* ``T`` that the box leaves free -- captured by
    the ``+``/``-`` counts ``p`` and ``q`` of :func:`sign_counts`, shared by every
    index here; and
  * an *outside weight* over the features *not in* ``T`` -- which is what
    distinguishes the indices (an indicator for the Möbius transform, a Shapley
    kernel weight for the Shapley interaction index).

Bounding ``v`` over a box by ``[L, U]`` gives that box's contribution to the
index:

    lower:  outside_weight * (p * L - q * U),
    upper:  outside_weight * (p * U - q * L).

:func:`interaction_bab` is the shared driver; each index supplies its own
``outside_weight``.
"""

import itertools as it
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import prod
from time import perf_counter
from typing import Literal
from warnings import warn

import jax
import jax.numpy as jnp
import numpy as np
from fmx import Box
from fmx.verify.bab.branch_queue import BranchQueue
from fmx.verify.bab.branch_stack import BranchStack
from fmx.verify.bab.priority_branch_queue import PriorityBranchStore
from jaxtyping import Array, Bool, Real

from .coalition_branching import (
    ComputeBounds,
    SplitScorer,
    SplitStrategy,
    ValueFn,
    split_coalitions,
    value_bounder,
)
from .logger import ConsoleLogger, Logger

SelectStrategy = Literal["max-diam", "min-diam", "fifo", "lifo"]

#: A target coalition, given as the set of feature indices it contains.
Coalition = Iterable[tuple[int, ...]]

#: The per-(target, box) weight of the features *outside* the target coalition.
OutsideWeight = Callable[[Box, Real[Array, " k f"]], Real[Array, " k b"]]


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


def coalitions_up_to_order(
    base_mask: Real[Array, " *shape"], order: int
) -> list[Coalition]:
    """Every coalition of the input features with size in ``1..order``."""
    indices = jnp.indices(base_mask.shape).reshape(base_mask.ndim, -1).T
    features = [tuple(index) for index in indices.tolist()]
    return [
        combination
        for size in range(1, order + 1)
        for combination in it.combinations(features, size)
    ]


def coalitions_of_order(
    base_mask: Real[Array, " *shape"], order: int
) -> list[Coalition]:
    """Every coalition of the input features with size exactly ``order``."""
    indices = jnp.indices(base_mask.shape).reshape(base_mask.ndim, -1).T
    features = [tuple(index) for index in indices.tolist()]
    return list(it.combinations(features, order))


def all_non_empty_coalitions(base_mask: Real[Array, " *shape"]) -> list[Coalition]:
    """Every non-empty coalition of the input features."""
    return coalitions_up_to_order(base_mask, prod(base_mask.shape))


def sign_counts(
    coalitions: Box, targets_flat: Real[Array, " k f"]
) -> tuple[Real[Array, " k b"], Real[Array, " k b"]]:
    """The sign structure over the target features a box leaves free.

    For each (target ``T``, box), let ``F`` be the features of ``T`` the box
    leaves free.  The relevant sub-coalitions ``A subseteq F`` carry Möbius signs
    ``(-1)^{|T| - |I| - |A|}`` (with ``I`` the included features of ``T``).  This
    returns ``num_relevant = 2^{|F|} = p + q`` and ``net_sign = p - q``, where
    ``p``/``q`` count the ``+``/``-`` signed sub-coalitions.
    """
    lb, ub = coalitions
    num_boxes, num_features = lb.shape[0], targets_flat.shape[-1]
    included = lb.reshape(num_boxes, num_features)  # [b, f]
    free = (ub - lb).reshape(num_boxes, num_features)  # [b, f]

    # Contract over features as matmuls (targets [k, f] against boxes [b, f]).
    num_free = targets_flat @ free.T  # |F|, [k, b]
    num_excluded = targets_flat @ (1.0 - included).T  # |T| - |I|, [k, b]
    num_relevant = jnp.exp2(num_free)  # 2^{|F|}
    sign = 1.0 - 2.0 * (num_excluded % 2.0)  # (-1)^{|T| - |I|}
    net_sign = jnp.where(num_free == 0.0, sign, 0.0)
    return num_relevant, net_sign


def outside_counts(
    coalitions: Box, targets_flat: Real[Array, " k f"]
) -> tuple[Real[Array, " k b"], Real[Array, " k b"]]:
    """Per (target, box): the number of *included* and *free* features outside ``T``.

    These drive the outside weights of the interaction indices (see the index
    modules).  Returned as matmuls of the outside-feature mask against the boxes.
    """
    lb, ub = coalitions
    num_features = targets_flat.shape[-1]
    included = lb.reshape(lb.shape[0], num_features)  # [b, f]
    free = (ub - lb).reshape(lb.shape[0], num_features)  # [b, f]
    outside = 1.0 - targets_flat  # [k, f]
    return outside @ included.T, outside @ free.T  # i_o, f_o, each [k, b]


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


def interaction_bab(
    value_fn: ValueFn,
    base_mask: Real[Array, " *shape"],
    coalitions: Sequence[Coalition] | None,
    outside_weight: OutsideWeight,
    *,
    method_name: str,
    symbol: str,
    compute_bounds: ComputeBounds = "crown_ibp",
    fast_compute_bounds: ComputeBounds = "ibp",
    select_strategy: SelectStrategy = "max-diam",
    split_strategy: SplitStrategy = "smears",
    batch_size: int = 1024,
    jit: bool = True,
    log: Logger | bool = True,
):
    """Branch-and-bound driver for an interaction index.

    Branches over the coalition lattice and reweights each branch into bounds on
    ``index(T)`` for every target coalition ``T``, where ``index`` is determined
    by ``outside_weight`` (see the module docstring).

    Args:
        value_fn: The value function evaluating a batch of coalitions.  Each
            coalition is a boolean mask of the input features; the output is the
            value of that coalition.
        base_mask: A mask with the correct shape (its values are ignored).
        coalitions: The target coalitions, each given as a set of feature
            indices.  ``None`` defaults to every non-empty coalition (``2 ** n -
            1`` targets, practical only for a small number of features ``n``).
        outside_weight: The per-(target, box) weight of the features outside the
            target; this is what selects the interaction index.
        method_name: Name of the calling index, used for logging.
        symbol: Symbol of the index, used for logging the bounds.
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
        A :class:`Box` bounding the index of each target coalition, refined after
        every iteration.
    """
    if coalitions is None:
        coalitions = all_non_empty_coalitions(base_mask)

    num_features = prod(base_mask.shape)
    feature_axes = tuple(range(1, base_mask.ndim + 1))
    targets = coalitions_to_masks(coalitions, base_mask)
    targets_flat = targets.reshape(len(coalitions), num_features)  # [k, f]

    batch_size = min(batch_size, 2**num_features)
    if log is True:
        log = ConsoleLogger()
    if log is not False:
        log.log_config(
            method_name,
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

    def index_bounds(
        coalitions: Box,
        value_lb: Real[Array, " b"],
        value_ub: Real[Array, " b"],
        pruned: Bool[Array, " b"],
    ) -> Box:
        num_relevant, net_sign = sign_counts(coalitions, targets_flat)
        # number of +/- signed relevant sub-coalitions of the target
        p, q = (num_relevant + net_sign) / 2.0, (num_relevant - net_sign) / 2.0
        weight = outside_weight(coalitions, targets_flat)
        active = pruned[None, :] == 0
        lower = jnp.where(active, weight * (p * value_lb - q * value_ub), 0.0)
        upper = jnp.where(active, weight * (p * value_ub - q * value_lb), 0.0)
        return Box(lower.sum(axis=-1), upper.sum(axis=-1))

    def selection_priority(branches: BranchData) -> Real[Array, " b"]:
        """The priority deciding the order in which branches are split.

        Pruned branches get priority ``-inf``: the stores drop them on insert
        (queue/stack) or via :meth:`drop_pruned` (priority store).
        """
        match select_strategy:
            case "max-diam" | "min-diam":
                num_relevant, _ = sign_counts(branches.coalitions, targets_flat)
                weight = outside_weight(branches.coalitions, targets_flat)
                width = branches.value_ub - branches.value_lb
                diameters = jnp.sum(weight * num_relevant * width, axis=0)
                scores = diameters if select_strategy == "max-diam" else -diameters
            case "fifo" | "lifo":
                # The queue/stack ignore priority for ordering but honour the
                # -inf convention to prune; any finite score works otherwise.
                scores = jnp.zeros(branches.value_lb.shape[0])
            case _:
                raise ValueError(f"Invalid select strategy: {select_strategy}")
        return jnp.where(branches.pruned, -jnp.inf, scores)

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
        """Split a batch and report the change to the global index bounds."""
        old_bounds = index_bounds(
            batch.coalitions, batch.value_lb, batch.value_ub, batch.pruned
        )
        children = split_coalitions(batch.coalitions, score_split(batch.coalitions))
        child_lb, child_ub = bound_value(children).concrete
        # Children inherit their parent's pruning status for the bounds update.
        parent_pruned = jnp.concatenate([batch.pruned, batch.pruned])
        new_bounds = index_bounds(children, child_lb, child_ub, parent_pruned)

        prune, *prune_info = to_prune(children, child_lb, child_ub)
        new_branches = BranchData(children, child_lb, child_ub, prune)
        return (
            new_branches,
            selection_priority(new_branches),
            old_bounds,
            new_bounds,
            prune_info,
        )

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
    bounds = index_bounds(boxes, value_lb, value_ub, not_pruned)
    prefilled = BranchData(boxes, value_lb, value_ub, prune)

    total = _prune_counts(*prune_info)
    if log is not False:
        log.log_iter_stats(
            method_name,
            0,
            num_branches=boxes.shape[0],
            num_fully_split=total["fully_split"],
            num_tight=total["tight_bounds"],
            num_invalid_bounds=total["invalid_bounds"],
        )
        log.log_bounds(
            method_name, 0, bounds, name=symbol, runtime=perf_counter() - start_time
        )

    yield Box(bounds[0].squeeze(), bounds[1].squeeze())

    store_classes = {"fifo": BranchQueue, "lifo": BranchStack}
    store_cls = store_classes.get(select_strategy, PriorityBranchStore)
    branches = store_cls(selection_priority(prefilled), prefilled, batch_size)
    branches.drop_pruned()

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

        # Pruned branches keep their contribution in the global bounds above;
        # the store drops them (priority -inf) so they are not refined further.
        branches.insert(priority, new_branches)
        branches.drop_pruned()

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
                method_name,
                i,
                num_branches=len(branches),
                num_fully_split=counts["fully_split"],
                num_tight=counts["tight_bounds"],
                num_invalid_bounds=counts["invalid_bounds"],
            )
            log.log_bounds(
                method_name,
                i,
                Box(lower, upper),
                name=symbol,
                runtime=perf_counter() - start_time,
            )
            log.log_stats(
                method_name,
                {"iterations": i},
                temporary=True,
                total_branches=total["tight_bounds"] + total["fully_split"],
                total_tight_bounds=total["tight_bounds"],
                total_fully_split=total["fully_split"],
                total_invalid_bounds=total["invalid_bounds"],
            )

    if log is not False:
        log.log_stats(
            method_name,
            {"iterations": i},
            total_branches=total["pruned"],
            total_tight_bounds=total["tight_bounds"],
            total_fully_split=total["fully_split"],
            total_invalid_bounds=total["invalid_bounds"],
        )
