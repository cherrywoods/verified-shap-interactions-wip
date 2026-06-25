import jax.numpy as jnp
import pytest

from shap_bounds import multi_fsii_bab, multi_shap_bab

from .interaction_helpers import collect, exact_fsii, relu_mlp


def run_to_end(value_fn, base_mask, order, coalitions, **kwargs):
    """Run multi_fsii_bab to convergence, returning the last and all bounds."""
    return collect(
        multi_fsii_bab(value_fn, base_mask, order, coalitions, log=False, **kwargs)
    )


@pytest.mark.parametrize("split_strategy", ["smears", "longest-edge", "lirpa-weights"])
@pytest.mark.parametrize("select_strategy", ["max-diam", "min-diam", "fifo", "lifo"])
def test_converges_to_exact_fsii(split_strategy, select_strategy):
    num_features, order = 4, 2
    value_fn = relu_mlp(seed=0, num_features=num_features)
    coalitions = [(0, 1), (1, 3), (0, 3)]
    coalitions = [[(i,) for i in t] for t in coalitions]

    last, _ = run_to_end(
        value_fn,
        jnp.zeros(num_features),
        order,
        coalitions,
        split_strategy=split_strategy,
        select_strategy=select_strategy,
        batch_size=8,
    )
    lb, ub = last
    exact = jnp.array(
        [exact_fsii(value_fn, (num_features,), order, c) for c in coalitions]
    )
    assert jnp.allclose(lb, ub, atol=1e-3)
    assert jnp.allclose((lb + ub) / 2, exact, atol=1e-3)


def test_bounds_bracket_exact_at_every_iteration():
    num_features, order = 4, 3
    value_fn = relu_mlp(seed=1, num_features=num_features)
    coalitions = [[(0,), (1,), (2,)], [(1,), (2,), (3,)]]
    exact = jnp.array(
        [exact_fsii(value_fn, (num_features,), order, c) for c in coalitions]
    )

    _, all_bounds = run_to_end(
        value_fn, jnp.zeros(num_features), order, coalitions, batch_size=8
    )
    for lb, ub in all_bounds:
        assert jnp.all(lb <= exact + 1e-4)
        assert jnp.all(ub >= exact - 1e-4)


def test_order_one_equals_shapley_value():
    num_features = 4
    value_fn = relu_mlp(seed=2, num_features=num_features)
    singletons = [[(i,)] for i in range(num_features)]

    fsii, _ = run_to_end(value_fn, jnp.zeros(num_features), 1, singletons, batch_size=8)
    shapley = collect(multi_shap_bab(value_fn, jnp.zeros(num_features), log=False))[0]
    assert jnp.allclose((fsii[0] + fsii[1]) / 2, shapley[0], atol=1e-3)


def test_matches_shapiq_exact_fsii():
    pytest.importorskip("shapiq")

    from experiments.interactionlib import exact_interaction_values

    num_features, order = 5, 2
    value_fn = relu_mlp(seed=3, num_features=num_features)
    coalitions = [[(0,), (1,)], [(2,), (4,)], [(1,), (3,)]]

    last, _ = run_to_end(
        value_fn, jnp.zeros(num_features), order, coalitions, batch_size=8
    )
    mid = (last[0] + last[1]) / 2
    shapiq_vals = exact_interaction_values(
        value_fn, num_features, "fsii", order, coalitions
    )
    shapiq_arr = jnp.array(
        [shapiq_vals["-".join(str(i) for (i,) in c)] for c in coalitions]
    )
    assert jnp.allclose(mid, shapiq_arr, atol=1e-3)


def test_default_targets_are_coalitions_of_order():
    num_features, order = 4, 2
    value_fn = relu_mlp(seed=4, num_features=num_features)
    last, _ = run_to_end(value_fn, jnp.zeros(num_features), order, None, batch_size=8)
    lb, _ = last
    assert lb.shape == (num_features * (num_features - 1) // 2,)


def test_rejects_coalitions_not_of_order():
    value_fn = relu_mlp(seed=5, num_features=4)
    with pytest.raises(ValueError, match="only supports coalitions of size"):
        next(multi_fsii_bab(value_fn, jnp.zeros(4), 2, [[(0,)]], log=False))
