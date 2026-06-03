import jax.numpy as jnp
import pytest

from shap_bounds import multi_shap_bab, shap_bab

from .interaction_helpers import collect, exact_shapley, relu_mlp


@pytest.mark.parametrize("split_strategy", ["smears", "longest-edge"])
@pytest.mark.parametrize("select_strategy", ["max-diam", "min-diam", "fifo", "lifo"])
def test_multi_shap_bab_matches_exact(split_strategy, select_strategy):
    num_features = 3
    value_fn = relu_mlp(seed=0, num_features=num_features)

    last, _ = collect(
        multi_shap_bab(
            value_fn,
            jnp.zeros(num_features),
            split_strategy=split_strategy,
            select_strategy=select_strategy,
            batch_size=4,
            log=False,
        )
    )
    lb, ub = last
    exact = jnp.array(
        [exact_shapley(value_fn, (num_features,), (i,)) for i in range(num_features)]
    )
    assert jnp.allclose(lb, ub, atol=1e-3)
    assert jnp.allclose((lb + ub) / 2, exact, atol=1e-3)


@pytest.mark.parametrize("select_strategy", ["max-diam", "min-diam", "fifo", "lifo"])
def test_shap_bab_single_feature_matches_exact(select_strategy):
    num_features = 3
    value_fn = relu_mlp(seed=1, num_features=num_features)

    last, _ = collect(
        shap_bab(
            value_fn,
            jnp.zeros(num_features),
            (0,),
            split_strategy="longest-edge",
            select_strategy=select_strategy,
            batch_size=4,
            log=False,
        )
    )
    lb, ub = last
    exact = exact_shapley(value_fn, (num_features,), (0,))
    assert jnp.allclose(lb, ub, atol=1e-3)
    assert (lb + ub) / 2 == pytest.approx(exact, abs=1e-3)
