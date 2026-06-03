import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from shap_bounds import multi_moebius_bab
from shap_bounds.moebius_bab import coalitions_to_masks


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
    features = [(i,) for i in range(num_features)]
    return [
        combination
        for size in range(1, num_features + 1)
        for combination in itertools.combinations(features, size)
    ]


def exact_moebius(value_fn, base_shape, coalition) -> float:
    """Brute-force Möbius transform m(T) = sum_{S<=T} (-1)^{|T\\S|} v(S)."""
    cells = list(coalition)
    total = 0.0
    for size in range(len(cells) + 1):
        for subset in itertools.combinations(cells, size):
            mask = np.zeros(base_shape)
            for cell in subset:
                mask[cell] = 1.0
            value = float(value_fn(jnp.asarray(mask)[None])[0])
            total += (-1) ** (len(cells) - size) * value
    return total


def run_to_end(value_fn, base_mask, coalitions, **kwargs):
    """Run the generator to convergence, returning the last and all bounds."""
    bounds = list(
        multi_moebius_bab(value_fn, base_mask, coalitions, log=False, **kwargs)
    )
    return bounds[-1], bounds


# ``fifo`` is omitted: the shared BranchQueue is broken in the existing codebase
# (its insert() confuses leaf count with branch count) and multi_shap_bab fails
# the same way -- out of scope for this module.
@pytest.mark.parametrize("split_strategy", ["smears", "longest-edge", "lirpa-weights"])
@pytest.mark.parametrize("select_strategy", ["max-diam", "min-diam", "lifo"])
def test_converges_to_exact_moebius(split_strategy, select_strategy):
    num_features = 3
    value_fn = relu_mlp(seed=0, num_features=num_features)
    coalitions = all_non_empty(num_features)

    last, _ = run_to_end(
        value_fn,
        jnp.zeros(num_features),
        coalitions,
        split_strategy=split_strategy,
        select_strategy=select_strategy,
        batch_size=4,
    )
    lb, ub = last
    exact = jnp.array([exact_moebius(value_fn, (num_features,), c) for c in coalitions])
    assert jnp.allclose(lb, ub, atol=1e-3)
    assert jnp.allclose((lb + ub) / 2, exact, atol=1e-3)


def test_bounds_bracket_exact_at_every_iteration():
    num_features = 3
    value_fn = relu_mlp(seed=1, num_features=num_features)
    coalitions = all_non_empty(num_features)
    exact = jnp.array([exact_moebius(value_fn, (num_features,), c) for c in coalitions])

    _, all_bounds = run_to_end(
        value_fn, jnp.zeros(num_features), coalitions, batch_size=4
    )
    for lb, ub in all_bounds:
        assert jnp.all(lb <= exact + 1e-4)
        assert jnp.all(ub >= exact - 1e-4)


def test_linear_model_has_vanishing_higher_order_dividends():
    num_features = 4
    weights = jax.random.normal(jax.random.PRNGKey(2), (num_features,))

    def value_fn(coalitions):
        return coalitions @ weights

    coalitions = all_non_empty(num_features)
    # ``smears`` is skipped here: a constant gradient is a degenerate fmx case.
    last, _ = run_to_end(
        value_fn,
        jnp.zeros(num_features),
        coalitions,
        split_strategy="longest-edge",
        batch_size=8,
    )
    lb, ub = last
    for i, coalition in enumerate(coalitions):
        if len(coalition) == 1:  # m({j}) = v({j}) - v(empty) = w_j
            assert lb[i] == pytest.approx(float(weights[coalition[0][0]]), abs=1e-3)
        else:  # an additive model has no higher-order interactions
            assert lb[i] == pytest.approx(0.0, abs=1e-3)
            assert ub[i] == pytest.approx(0.0, abs=1e-3)


def test_default_targets_are_all_non_empty_coalitions():
    num_features = 3
    value_fn = relu_mlp(seed=4, num_features=num_features)
    last, _ = run_to_end(value_fn, jnp.zeros(num_features), None, batch_size=4)
    lb, _ = last
    assert lb.shape == (2**num_features - 1,)


def test_matches_exact_on_two_dimensional_features():
    base_shape = (2, 2)
    value_fn = relu_mlp(seed=5, num_features=4, hidden=3)
    coalitions = [[(0, 0), (1, 1)], [(0, 1)], [(0, 0), (0, 1), (1, 0)]]

    last, _ = run_to_end(value_fn, jnp.zeros(base_shape), coalitions, batch_size=8)
    lb, ub = last
    exact = jnp.array([exact_moebius(value_fn, base_shape, c) for c in coalitions])
    assert jnp.allclose((lb + ub) / 2, exact, atol=1e-3)


def test_jit_and_eager_agree():
    num_features = 3
    value_fn = relu_mlp(seed=6, num_features=num_features)
    coalitions = all_non_empty(num_features)
    jitted, _ = run_to_end(
        value_fn, jnp.zeros(num_features), coalitions, batch_size=4, jit=True
    )
    eager, _ = run_to_end(
        value_fn, jnp.zeros(num_features), coalitions, batch_size=4, jit=False
    )
    assert jnp.allclose(jitted[0], eager[0], atol=1e-4)
    assert jnp.allclose(jitted[1], eager[1], atol=1e-4)


def test_coalitions_to_masks():
    masks = coalitions_to_masks([[(0,), (2,)], [(1,)]], jnp.zeros(4))
    assert masks.shape == (2, 4)
    assert jnp.allclose(masks[0], jnp.array([1.0, 0.0, 1.0, 0.0]))
    assert jnp.allclose(masks[1], jnp.array([0.0, 1.0, 0.0, 0.0]))
