# Copyright 2025 David Boetius
# Half-split variance analysis: trains two models on halves of the training set
# and reports RMSE between their test set predictions.
import argparse
import io
import itertools as it
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import ruamel.yaml as yaml
from sklearn.model_selection import train_test_split

from ..models import MLP
from ..tabular.utils import load_dataset


def read_model_header(file: str | Path) -> dict:
    """Read the YAML header from a .eqx model file."""
    with open(file, "rb") as f:
        yaml_lines = []
        while True:
            line = f.readline().decode("utf-8")
            if line.startswith("---"):
                break
            yaml_lines.append(line)
        return yaml.YAML().load(io.StringIO("\n".join(yaml_lines)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Half-split variance analysis: trains two models on halves of "
        "the training set and reports RMSE between their test set predictions."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference model file (.eqx) whose architecture and training "
        "hyperparameters are used.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name. If not specified, read from reference model header.",
    )
    parser.add_argument(
        "-r",
        "--regression",
        action="store_true",
        help="Whether the dataset is a regression task.",
    )
    parser.add_argument(
        "-b",
        "--binary-classification",
        action="store_true",
        help="Whether the dataset is a binary classification task.",
    )
    parser.add_argument(
        "--multi-classification",
        action="store_true",
        help="Whether the dataset is a multi-class classification task.",
    )
    parser.add_argument(
        "--output",
        type=int,
        default=0,
        help="Output dimension to report results for (default: 0).",
    )
    parser.add_argument("--seed", type=int, default=2810)
    parser.add_argument("--print-every", type=int, default=100)
    args = parser.parse_args()

    # =========================================================================
    # Read reference model header for hyperparameters
    # =========================================================================

    header = read_model_header(args.reference)
    hidden_dim = header["hidden_dim"]
    hidden_layers = header["hidden_layers"]
    activation_fn = header.get("activation_function", "relu")
    residual_connection = header.get("residual_connection", False)
    if isinstance(residual_connection, str):
        residual_connection = residual_connection == "True"
    batch_size = header["batch_size"]
    learning_rate = header["learning_rate"]
    epochs = header["epochs"]

    dataset = args.dataset if args.dataset is not None else header.get("dataset")
    if dataset is None:
        parser.error(
            "Dataset not specified and not found in reference model header. "
            "Use --dataset."
        )

    seed = args.seed
    print_every = args.print_every

    print("=" * 80)
    print(f"Reference model: {args.reference}")
    print(f"  hidden_dim={hidden_dim}, hidden_layers={hidden_layers}, "
          f"activation={activation_fn}, residual={residual_connection}")
    print(f"  batch_size={batch_size}, lr={learning_rate}, epochs={epochs}")
    print(f"Dataset: {dataset}, seed={seed}")

    # =========================================================================
    # Determine task type
    # =========================================================================

    is_regression = args.regression
    is_binary_class = args.binary_classification
    is_classification_specified = args.multi_classification
    is_classification = (
        not is_regression and not is_binary_class
    ) or is_classification_specified

    # =========================================================================
    # Data Loading — same split as tabular.py
    # =========================================================================

    print("=" * 80)
    print(f"Loading {dataset} dataset...")
    data, targets = load_dataset(dataset)

    if is_classification and not is_classification_specified:
        if targets.dtype == np.bool_:
            is_binary_class = True
            is_classification = False
        elif targets.dtype in (np.float32, np.float64):
            is_regression = True
            is_classification = False

    # Compute normalization stats from full data (as tabular.py does before split)
    data_mean = data.mean(axis=0)
    data_std = data.std(axis=0)
    data_std = np.where(data_std == 0.0, 1.0, data_std)
    targets_mean = targets.mean(axis=0)
    targets_std = targets.std(axis=0)

    input_dim = data.shape[-1]
    if is_classification:
        if targets.dtype not in (np.int32, np.int64, np.bool_):
            targets = targets.argmax(axis=-1)
        targets = targets.astype(np.int32)
        output_dim = len(np.unique(targets))
    elif is_binary_class:
        output_dim = 1
        targets = targets.reshape(-1, output_dim)
    else:
        output_dim = targets.shape[-1] if len(targets.shape) > 1 else 1
        targets = targets.reshape(-1, output_dim)

    # Same train/test split as tabular.py
    np.random.seed(seed + 1)
    train_data, test_data, train_targets, test_targets = train_test_split(
        data, targets, test_size=0.2, random_state=seed + 2
    )

    print(f"Train size: {len(train_data)}, Test size: {len(test_data)}")
    print(f"Task: {'classification' if is_classification else 'binary' if is_binary_class else 'regression'}")

    # =========================================================================
    # Split training set in half
    # =========================================================================

    np.random.seed(seed)
    n_train = len(train_data)
    perm = np.random.permutation(n_train)
    mid = n_train // 2
    idx_a = perm[:mid]
    idx_b = perm[mid:]

    train_data_a, train_targets_a = train_data[idx_a], train_targets[idx_a]
    train_data_b, train_targets_b = train_data[idx_b], train_targets[idx_b]

    print(f"Half A: {len(train_data_a)}, Half B: {len(train_data_b)}")

    # =========================================================================
    # Training and evaluation helpers
    # =========================================================================

    @dataclass
    class Dataset:
        data: np.ndarray
        targets: np.ndarray

        def __len__(self):
            return len(self.data)

    testset = Dataset(test_data, test_targets)

    from optax.losses import sigmoid_binary_cross_entropy as binary_cross_entropy
    from optax.losses import softmax_cross_entropy_with_integer_labels as cross_entropy

    @eqx.filter_jit
    def compute_loss(model, x, y):
        pred_y = jax.vmap(model, axis_name="batch")(x)
        if is_classification:
            return cross_entropy(pred_y, y).mean()
        elif is_binary_class:
            return binary_cross_entropy(pred_y, y).mean()
        else:
            return ((pred_y - y) ** 2).mean()

    @eqx.filter_jit
    def get_predictions(model, x):
        return jax.vmap(model, axis_name="batch")(x)

    def train(model, trainset, optim, epochs, print_every):
        opt_state = optim.init(eqx.filter(model, eqx.is_array))

        @eqx.filter_jit
        def train_step(model, opt_state, x, y):
            loss_value, grads = eqx.filter_value_and_grad(compute_loss)(model, x, y)
            updates, opt_state = optim.update(
                grads, opt_state, eqx.filter(model, eqx.is_array)
            )
            model = eqx.apply_updates(model, updates)
            return model, opt_state, loss_value

        x, y = trainset.data, trainset.targets
        epoch_len = max(len(trainset) // batch_size, 1)

        for epoch in range(epochs):
            perm = np.random.permutation(len(trainset))
            for i, train_idx in enumerate(it.batched(perm, batch_size)):
                train_idx = np.array(train_idx)
                model, opt_state, train_loss = train_step(
                    model, opt_state, x[train_idx], y[train_idx]
                )

                if (i % print_every) == 0 or (i == epoch_len - 1):
                    progress = (i + 1) / epoch_len
                    inference_model = eqx.nn.inference_mode(model)
                    test_loss = compute_loss(inference_model, testset.data, testset.targets)
                    print(
                        f"  [{epoch+1}/{epochs} {progress:4.0%}] "
                        f"train loss: {train_loss.item():.6f}, "
                        f"test loss: {test_loss.item():.6f}"
                    )
        return model

    # =========================================================================
    # Train model A on first half
    # =========================================================================

    print("=" * 80)
    print("Training model A on first half...")
    trainset_a = Dataset(train_data_a, train_targets_a)

    key = jax.random.PRNGKey(seed)
    key, subkey_a = jax.random.split(key)
    np.random.seed(seed)
    model_a = MLP(
        input_dim=input_dim,
        output_dim=output_dim,
        key=subkey_a,
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        input_norm_stats=(data_mean, data_std),
        output_norm_stats=(targets_mean, targets_std) if is_regression else None,
        activation_function=activation_fn,
        residual_connection=residual_connection,
    )
    optim_a = optax.adamw(learning_rate)
    model_a = train(model_a, trainset_a, optim_a, epochs, print_every)

    # =========================================================================
    # Train model B on second half
    # =========================================================================

    print("=" * 80)
    print("Training model B on second half...")
    trainset_b = Dataset(train_data_b, train_targets_b)

    key, subkey_b = jax.random.split(key)
    np.random.seed(seed + 1)
    model_b = MLP(
        input_dim=input_dim,
        output_dim=output_dim,
        key=subkey_b,
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        input_norm_stats=(data_mean, data_std),
        output_norm_stats=(targets_mean, targets_std) if is_regression else None,
        activation_function=activation_fn,
        residual_connection=residual_connection,
    )
    optim_b = optax.adamw(learning_rate)
    model_b = train(model_b, trainset_b, optim_b, epochs, print_every)

    # =========================================================================
    # Compare predictions on test set
    # =========================================================================

    print("=" * 80)
    print("Comparing test set predictions...")

    inf_model_a = eqx.nn.inference_mode(model_a)
    inf_model_b = eqx.nn.inference_mode(model_b)

    preds_a = np.array(get_predictions(inf_model_a, test_data))
    preds_b = np.array(get_predictions(inf_model_b, test_data))

    output_idx = args.output
    preds_a_out = preds_a[:, output_idx]
    preds_b_out = preds_b[:, output_idx]
    mean_output = np.mean(np.abs((preds_a_out + preds_b_out) / 2))

    diff = preds_a_out - preds_b_out
    rmse_overall = np.sqrt(np.mean(diff ** 2))
    max_abs_diff = np.max(np.abs(diff))
    mean_abs_diff = np.mean(np.abs(diff))

    print()
    print("=" * 80)
    print(f"Prediction difference results (model A vs model B on test set, output {output_idx})")
    print("=" * 80)
    print(f"Mean |output| on test set:        {mean_output:.6f}")
    print(f"RMSE between predictions:         {rmse_overall:.6f}  ({rmse_overall / mean_output:.6f} normalized)")
    print(f"Mean absolute difference:         {mean_abs_diff:.6f}  ({mean_abs_diff / mean_output:.6f} normalized)")
    print(f"Max absolute difference:          {max_abs_diff:.6f}  ({max_abs_diff / mean_output:.6f} normalized)")

    # Also report individual test accuracy / RMSE for context
    print()
    if is_classification:
        acc_a = float(np.mean(np.argmax(preds_a, axis=1) == test_targets))
        acc_b = float(np.mean(np.argmax(preds_b, axis=1) == test_targets))
        print(f"Model A test accuracy: {acc_a:.4%}")
        print(f"Model B test accuracy: {acc_b:.4%}")
    elif is_binary_class:
        acc_a = float(np.mean((preds_a >= 0.0) == test_targets))
        acc_b = float(np.mean((preds_b >= 0.0) == test_targets))
        print(f"Model A test accuracy: {acc_a:.4%}")
        print(f"Model B test accuracy: {acc_b:.4%}")
    else:
        preds_a_out = preds_a[:, output_idx]
        preds_b_out = preds_b[:, output_idx]
        targets_out = test_targets[:, output_idx] if test_targets.ndim > 1 else test_targets
        rmse_a = float(np.sqrt(np.mean((preds_a_out - targets_out) ** 2)))
        rmse_b = float(np.sqrt(np.mean((preds_b_out - targets_out) ** 2)))
        r2_a = float(1 - np.mean((preds_a_out - targets_out) ** 2) / np.var(targets_out))
        r2_b = float(1 - np.mean((preds_b_out - targets_out) ** 2) / np.var(targets_out))
        print(f"Model A test RMSE: {rmse_a:.6f}, R²={r2_a:.6f}")
        print(f"Model B test RMSE: {rmse_b:.6f}, R²={r2_b:.6f}")
