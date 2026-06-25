"""Shared helpers for the interaction-index branch-and-bound tests."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np


def relu_mlp(seed: int, num_features: int, hidden: int = 4):
    """A small, deterministic, non-linear value function bounded by fmx."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    weight1 = jax.random.normal(k1, (hidden, num_features))
    weight2 = jax.random.normal(k2, (1, hidden))

    def value_fn(coalitions):
        flat = coalitions.reshape(coalitions.shape[0], -1)
        return (jax.nn.relu(flat @ weight1.T) @ weight2.T).squeeze(-1)

    return value_fn


def all_non_empty(num_features: int):
    """Every non-empty coalition over ``num_features`` one-dimensional features."""
    features = [(i,) for i in range(num_features)]
    return [
        combination
        for size in range(1, num_features + 1)
        for combination in itertools.combinations(features, size)
    ]


def collect(bounds_generator):
    """Run a bounds generator to convergence; return the last and all bounds."""
    bounds = list(bounds_generator)
    return bounds[-1], bounds


def _value_at(value_fn, base_shape, cells) -> float:
    mask = np.zeros(base_shape)
    for cell in cells:
        mask[cell] = 1.0
    return float(value_fn(jnp.asarray(mask)[None])[0])


def exact_moebius(value_fn, base_shape, coalition) -> float:
    """Brute-force Möbius transform m(T) = sum_{S<=T} (-1)^{|T\\S|} v(S)."""
    cells = list(coalition)
    total = 0.0
    for size in range(len(cells) + 1):
        for subset in itertools.combinations(cells, size):
            value = _value_at(value_fn, base_shape, subset)
            total += (-1) ** (len(cells) - size) * value
    return total


def exact_shapley(value_fn, base_shape, feature) -> float:
    """Brute-force Shapley value of a single feature (an index tuple)."""
    feature = tuple(feature)
    all_cells = [tuple(idx) for idx in np.ndindex(*base_shape)]
    others = [cell for cell in all_cells if cell != feature]
    n = len(all_cells)
    total = 0.0
    for size in range(len(others) + 1):
        weight = math.factorial(size) * math.factorial(n - 1 - size) / math.factorial(n)
        for subset in itertools.combinations(others, size):
            with_feature = _value_at(value_fn, base_shape, [*subset, feature])
            without_feature = _value_at(value_fn, base_shape, subset)
            total += weight * (with_feature - without_feature)
    return total


def exact_sii(value_fn, base_shape, coalition) -> float:
    """Brute-force Shapley Interaction Index of a coalition."""
    target = list(coalition)
    target_set = set(target)
    others = [cell for cell in np.ndindex(*base_shape) if cell not in target_set]

    m = len(others)
    total = 0.0
    for size in range(m + 1):
        kernel = math.factorial(m - size) * math.factorial(size) / math.factorial(m + 1)
        for outside in itertools.combinations(others, size):
            derivative = 0.0
            for w in range(len(target) + 1):
                for inside in itertools.combinations(target, w):
                    value = _value_at(value_fn, base_shape, [*outside, *inside])
                    derivative += (-1) ** (len(target) - w) * value
            total += kernel * derivative
    return total


def exact_fsii(value_fn, base_shape, order, coalition) -> float:
    """Brute-force top-order Faith-Shap index of a coalition (size must be order)."""
    target = list(coalition)
    assert len(target) == order, "top-order Faith-Shap requires |coalition| == order"
    target_set = set(target)
    all_cells = [tuple(idx) for idx in np.ndindex(*base_shape)]
    others = [cell for cell in all_cells if cell not in target_set]
    n = len(all_cells)
    c = math.factorial(2 * order - 1) / math.factorial(order - 1) ** 2
    total = 0.0
    for size in range(len(others) + 1):
        kernel = (
            math.factorial(order + size - 1)
            * math.factorial(n - size - 1)
            / math.factorial(n + order - 1)
        )
        for outside in itertools.combinations(others, size):
            derivative = 0.0
            for w in range(len(target) + 1):
                for inside in itertools.combinations(target, w):
                    value = _value_at(value_fn, base_shape, [*outside, *inside])
                    derivative += (-1) ** (len(target) - w) * value
            total += c * kernel * derivative
    return total


def exact_stii(value_fn, base_shape, order, coalition) -> float:
    """Brute-force Shapley-Taylor Interaction Index of a coalition."""
    target = list(coalition)
    if len(target) < order:  # below the top order it is the Möbius dividend
        return exact_moebius(value_fn, base_shape, coalition)

    target_set = set(target)
    all_cells = [tuple(idx) for idx in np.ndindex(*base_shape)]
    others = [cell for cell in all_cells if cell not in target_set]
    n = len(all_cells)
    total = 0.0
    for size in range(len(others) + 1):
        kernel = (order / n) / math.comb(n - 1, size)
        for outside in itertools.combinations(others, size):
            derivative = 0.0
            for w in range(len(target) + 1):
                for inside in itertools.combinations(target, w):
                    value = _value_at(value_fn, base_shape, [*outside, *inside])
                    derivative += (-1) ** (len(target) - w) * value
            total += kernel * derivative
    return total
