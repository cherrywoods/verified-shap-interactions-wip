# Copyright 2025 David Boetius
"""Shared branch-and-bound primitives over the coalition lattice.

A *coalition* is a subset of the input features, represented as a boolean mask.
A *set of coalitions* is represented as a box ``Box[lb, ub]`` over such masks:

* feature ``j`` is **excluded** from every coalition where ``lb[j] == ub[j] == 0``,
* feature ``j`` is **included** in every coalition where ``lb[j] == ub[j] == 1``,
* feature ``j`` is **free** (included in some, excluded in others) where
  ``lb[j] == 0`` and ``ub[j] == 1``.

Branch-and-bound explores this lattice by repeatedly *splitting* a box on one of
its free features, partitioning it into the coalitions that exclude the feature
and those that include it.  This module provides the machinery shared by the
different bounding algorithms: resolving a bound-propagation method, bounding the
value function, scoring features to decide where to split, and splitting itself.
"""

from typing import Callable, Literal

import jax
import jax.numpy as jnp
from fmx import Box, alpha_crown, crown, crown_ibp, ibp
from jaxtyping import Array, Int, Real

ComputeBounds = Callable | Literal["crown_ibp", "ibp", "crown", "alpha-crown"]

SplitStrategy = Literal[
    "longest-edge",
    "smears",
    "lirpa-weights",
    "strong-branching-better",
    "strong-branching-worse",
    "smart-branching-ibp-better",
    "smart-branching-ibp-worse",
]

ValueFn = Callable[[Real[Array, " b *shape"]], Real[Array, " b"]]


def resolve_compute_bounds(compute_bounds: ComputeBounds) -> Callable:
    """Resolve a bound-propagation method given by name or as a callable."""
    if not isinstance(compute_bounds, str):
        return compute_bounds
    methods = {
        "crown_ibp": crown_ibp,
        "ibp": ibp,
        "crown": crown,
        "alpha-crown": alpha_crown,
    }
    try:
        return methods[compute_bounds]
    except KeyError:
        raise ValueError(f"Unknown compute bounds method: {compute_bounds}") from None


def _single_coalition(
    value_fn: ValueFn,
) -> Callable[[Real[Array, " *shape"]], Real[Array, ""]]:
    """Adapt ``value_fn`` to evaluate a single (unbatched) coalition."""

    def value(coalition: Real[Array, " *shape"]) -> Real[Array, ""]:
        return value_fn(jnp.expand_dims(coalition, 0)).squeeze(0)

    return value


def value_bounder(
    value_fn: ValueFn, compute_bounds: ComputeBounds
) -> Callable[[Box], Box]:
    """Vectorised bound propagation of ``value_fn`` over a batch of coalitions."""
    compute_bounds = resolve_compute_bounds(compute_bounds)
    return jax.vmap(compute_bounds(_single_coalition(value_fn)))


def smears(
    value_fn: ValueFn, compute_bounds: ComputeBounds = ibp
) -> Callable[[Box], Box]:
    """Bound the per-feature gradient magnitude (the "smear") of ``value_fn``."""
    compute_bounds = resolve_compute_bounds(compute_bounds)
    return jax.vmap(compute_bounds(jax.grad(_single_coalition(value_fn))))


def split_coalitions(coalitions: Box, split_scores: Real[Array, " b f"]) -> Box:
    """Split each box on its highest-scoring free feature.

    Each box is partitioned into the coalitions that *exclude* and those that
    *include* the chosen feature.  The children are returned as a single batch
    with all exclude-children first and all include-children second, so that
    children ``i`` and ``i + b`` are the two halves of input box ``i``.

    Args:
        coalitions: A batch of ``b`` coalition boxes.
        split_scores: A score per (box, flattened feature).  The free feature
            with the highest score is split; scores of already-fixed features
            are ignored.

    Returns:
        The ``2 * b`` child boxes.
    """
    lb, ub = coalitions
    num_boxes = lb.shape[0]
    flat_lb = lb.reshape(num_boxes, -1)
    flat_ub = ub.reshape(num_boxes, -1)

    splittable = flat_lb != flat_ub  # only free features can be split
    split_axis = jnp.argmax(jnp.where(splittable, split_scores, -jnp.inf), axis=-1)

    boxes = jnp.arange(num_boxes)
    exclude_ub = flat_ub.at[boxes, split_axis].set(0.0).reshape(ub.shape)
    include_lb = flat_lb.at[boxes, split_axis].set(1.0).reshape(lb.shape)
    return Box(
        jnp.concatenate([lb, include_lb]),
        jnp.concatenate([exclude_ub, ub]),
    )


class SplitScorer:
    """Scores features to decide where to split a coalition box.

    A higher score means splitting on that feature is expected to be more useful,
    according to ``split_strategy``.  :func:`split_coalitions` then splits each
    box on its highest-scoring free feature.

    Strategies:
        - ``longest-edge``: prefer free features (the only ones with a non-zero
          edge length).
        - ``smears``: prefer features with the largest value-function gradient.
        - ``lirpa-weights``: prefer features with the largest linear bound weight.
        - ``strong-branching-*``: bound both children of every candidate split
          and prefer the split with the smallest (``-better``) or largest
          (``-worse``) resulting value diameter.
        - ``smart-branching-ibp-*``: like strong branching but with a faster,
          looser bounding method for the trial splits.
    """

    def __init__(
        self,
        value_fn: ValueFn,
        split_strategy: SplitStrategy = "smears",
        compute_bounds: ComputeBounds = crown_ibp,
        fast_compute_bounds: ComputeBounds = ibp,
    ):
        self.split_strategy = split_strategy
        self._bound_value = value_bounder(value_fn, compute_bounds)
        self._fast_bound_value = value_bounder(value_fn, fast_compute_bounds)
        self._smears = smears(value_fn)

    def __call__(self, coalitions: Box) -> Real[Array, " b f"]:
        match self.split_strategy:
            case "longest-edge":
                return self._edge_lengths(coalitions)
            case "smears":
                return self._smear_magnitudes(coalitions)
            case "lirpa-weights":
                return self._lirpa_weight_magnitudes(coalitions)
            case s if s.startswith(("strong-branching", "smart-branching-ibp")):
                return self._branching_diameters(coalitions)
            case _:
                raise ValueError(f"Invalid split strategy: {self.split_strategy}")

    @staticmethod
    def _flatten(array: Real[Array, " b *shape"]) -> Real[Array, " b f"]:
        return array.reshape(array.shape[0], -1)

    def _edge_lengths(self, coalitions: Box) -> Real[Array, " b f"]:
        lb, ub = coalitions
        return self._flatten(jnp.abs(ub - lb))

    def _smear_magnitudes(self, coalitions: Box) -> Real[Array, " b f"]:
        grad_lb, grad_ub = self._smears(coalitions).concrete
        return self._flatten(jnp.maximum(jnp.abs(grad_lb), jnp.abs(grad_ub)))

    def _lirpa_weight_magnitudes(self, coalitions: Box) -> Real[Array, " b f"]:
        bounds = self._bound_value(coalitions)
        lb_weights, ub_weights = bounds.lb_weights[0], bounds.ub_weights[0]
        return self._flatten(jnp.maximum(jnp.abs(lb_weights), jnp.abs(ub_weights)))

    def _branching_diameters(self, coalitions: Box) -> Real[Array, " b f"]:
        num_boxes = coalitions.shape[0]
        num_features = self._flatten(coalitions[0]).shape[-1]
        strong = self.split_strategy.startswith("strong-branching")
        bound_value = self._bound_value if strong else self._fast_bound_value
        better = self.split_strategy.endswith("-better")

        def trial_split(carry, feature: Int[Array, ""]):
            force = jnp.zeros((num_boxes, num_features)).at[:, feature].set(1.0)
            children = split_coalitions(coalitions, force)
            child_lb, child_ub = bound_value(children).concrete
            diameter = (child_ub - child_lb).reshape(2, num_boxes)
            # "-better" minimises the diameter (hoping for pruning),
            # "-worse" maximises it (hoping for tighter bounds).
            score = diameter.min(axis=0) if better else diameter.max(axis=0)
            return carry, score

        _, diameters = jax.lax.scan(trial_split, None, jnp.arange(num_features))
        # ``scan`` stacks the per-feature scores as [f, b]; a smaller diameter is
        # better, so negate to turn the diameters into "higher is better" scores.
        return -jnp.moveaxis(diameters, 0, -1)
