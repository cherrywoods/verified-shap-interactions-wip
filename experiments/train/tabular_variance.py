# Copyright 2025 David Boetius
# K-fold cross-validation variance analysis for tabular models.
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
from jaxtyping import Array, Bool, Float, Int, PyTree
from optax.losses import sigmoid_binary_cross_entropy as binary_cross_entropy
from optax.losses import softmax_cross_entropy_with_integer_labels as cross_entropy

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
        description="K-fold cross-validation variance analysis for tabular MLP models."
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
    parser.add_argument("-k", "--folds", type=int, default=5, help="Number of folds.")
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

    k = args.folds
    seed = args.seed
    print_every = args.print_every

    print("=" * 80)
    print(f"Reference model: {args.reference}")
    print(f"  hidden_dim={hidden_dim}, hidden_layers={hidden_layers}, "
          f"activation={activation_fn}, residual={residual_connection}")
    print(f"  batch_size={batch_size}, lr={learning_rate}, epochs={epochs}")
    print(f"Dataset: {dataset}, K={k}, seed={seed}")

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
    # Data Loading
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

    input_dim = data.shape[-1]
    print(f"Data shape: {data.shape}, targets shape: {targets.shape}")
    print(f"Task: {'classification' if is_classification else 'binary' if is_binary_class else 'regression'}")

    # =========================================================================
    # K-fold split
    # =========================================================================

    np.random.seed(seed)
    n = len(data)
    perm = np.random.permutation(n)
    fold_indices = np.array_split(perm, k)

    # =========================================================================
    # Training and evaluation helpers
    # =========================================================================

    @eqx.filter_jit
    def eval_classification(model, x, y):
        pred_y = jax.vmap(model, axis_name="batch")(x)
        pred_y = jnp.argmax(pred_y, axis=1)
        return jnp.mean(y == pred_y)

    @eqx.filter_jit
    def eval_binary_classification(model, x, y):
        pred_y = jax.vmap(model, axis_name="batch")(x)
        pred_y = pred_y >= 0.0
        return jnp.mean(y == pred_y)

    def eval_regression(model, x, y):
        pred_y = jax.vmap(model, axis_name="batch")(x)
        mse = jnp.mean((pred_y - y) ** 2)
        rmse = jnp.sqrt(mse)
        r2 = 1 - mse / jnp.var(y)
        mean_output = jnp.mean(jnp.abs(pred_y))
        return rmse, r2, mean_output

    @eqx.filter_jit
    def compute_loss(model, x, y):
        pred_y = jax.vmap(model, axis_name="batch")(x)
        if is_classification:
            return cross_entropy(pred_y, y).mean()
        elif is_binary_class:
            return binary_cross_entropy(pred_y, y).mean()
        else:
            return ((pred_y - y) ** 2).mean()

    @dataclass
    class Dataset:
        data: np.ndarray
        targets: np.ndarray

        def __len__(self):
            return len(self.data)

    def evaluate(model, dataset):
        inference_model = eqx.nn.inference_mode(model)
        x, y = dataset.data, dataset.targets
        loss_val = compute_loss(inference_model, x, y)
        if is_classification:
            acc_val = eval_classification(inference_model, x, y)
            return loss_val, acc_val
        elif is_binary_class:
            acc_val = eval_binary_classification(inference_model, x, y)
            return loss_val, acc_val
        else:
            rmse_val, r2_val, mean_output_val = eval_regression(inference_model, x, y)
            return loss_val, rmse_val, r2_val, mean_output_val

    def train(model, trainset, testset, optim, epochs, print_every):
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
        epoch_len = len(trainset) // batch_size

        for epoch in range(epochs):
            perm = np.random.permutation(len(trainset))
            for i, train_idx in enumerate(it.batched(perm, batch_size)):
                train_idx = np.array(train_idx)
                model, opt_state, train_loss = train_step(
                    model, opt_state, x[train_idx], y[train_idx]
                )

                if (i % print_every) == 0 or (i == epoch_len - 1):
                    progress = (i + 1) / epoch_len
                    if is_classification or is_binary_class:
                        trl, tra = evaluate(model, trainset)[:2]
                        tel, tea = evaluate(model, testset)[:2]
                        print(
                            f"  [{epoch+1}/{epochs} {progress:4.0%}] "
                            f"train loss: {trl.item():.6f}, "
                            f"test loss: {tel.item():.6f}, "
                            f"train acc: {tra.item():.2%}, "
                            f"test acc: {tea.item():.2%}"
                        )
                    else:
                        trl, trm, trr, trmo = evaluate(model, trainset)
                        tel, tem, ter, temo = evaluate(model, testset)
                        print(
                            f"  [{epoch+1}/{epochs} {progress:4.0%}] "
                            f"train loss: {trl.item():.6f}, "
                            f"test loss: {tel.item():.6f}, "
                            f"train RMSE: {trm.item():.6f}, "
                            f"test RMSE: {tem.item():.6f}"
                        )
        return model

    # =========================================================================
    # K-fold cross-validation
    # =========================================================================

    print("=" * 80)
    print(f"Starting {k}-fold cross-validation...")

    train_accuracies = []
    test_accuracies = []
    train_losses = []
    test_losses = []
    # For regression
    train_rmses = []
    test_rmses = []
    train_r2s = []
    test_r2s = []
    train_mean_outputs = []
    test_mean_outputs = []

    key = jax.random.PRNGKey(seed)

    for fold in range(k):
        print("=" * 80)
        print(f"Fold {fold + 1}/{k}")

        # Split data
        test_idx = fold_indices[fold]
        train_idx = np.concatenate([fold_indices[j] for j in range(k) if j != fold])

        train_data = data[train_idx]
        train_targets = targets[train_idx]
        test_data = data[test_idx]
        test_targets = targets[test_idx]

        # Compute normalization stats from training data only
        data_mean = train_data.mean(axis=0)
        data_std = train_data.std(axis=0)
        data_std = np.where(data_std == 0.0, 1.0, data_std)
        targets_mean = train_targets.mean(axis=0)
        targets_std = train_targets.std(axis=0)

        trainset = Dataset(train_data, train_targets)
        testset = Dataset(test_data, test_targets)

        print(f"  Train: {len(trainset)}, Test: {len(testset)}")

        # Create model with fresh random weights
        key, subkey = jax.random.split(key)
        np.random.seed(seed + fold)
        model = MLP(
            input_dim=input_dim,
            output_dim=output_dim,
            key=subkey,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            input_norm_stats=(data_mean, data_std),
            output_norm_stats=(targets_mean, targets_std) if is_regression else None,
            activation_function=activation_fn,
            residual_connection=residual_connection,
        )

        # Train
        optim = optax.adamw(learning_rate)
        model = train(model, trainset, testset, optim, epochs, print_every)

        # Final evaluation
        if is_classification or is_binary_class:
            trl, tra = evaluate(model, trainset)[:2]
            tel, tea = evaluate(model, testset)[:2]
            train_accuracies.append(tra.item())
            test_accuracies.append(tea.item())
            train_losses.append(trl.item())
            test_losses.append(tel.item())
            print(f"  Fold {fold+1} result: "
                  f"train acc={tra.item():.4%}, test acc={tea.item():.4%}")
        else:
            trl, trm, trr, trmo = evaluate(model, trainset)
            tel, tem, ter, temo = evaluate(model, testset)
            train_rmses.append(trm.item())
            test_rmses.append(tem.item())
            train_r2s.append(trr.item())
            test_r2s.append(ter.item())
            train_losses.append(trl.item())
            test_losses.append(tel.item())
            train_mean_outputs.append(trmo.item())
            test_mean_outputs.append(temo.item())
            print(f"  Fold {fold+1} result: "
                  f"train RMSE={trm.item():.6f} ({trm.item() / trmo.item():.6f} norm), "
                  f"test RMSE={tem.item():.6f} ({tem.item() / temo.item():.6f} norm), "
                  f"train R²={trr.item():.6f}, test R²={ter.item():.6f}")

    # =========================================================================
    # Summary
    # =========================================================================

    print()
    print("=" * 80)
    print(f"Cross-validation results ({k} folds)")
    print("=" * 80)

    if is_classification or is_binary_class:
        train_acc_arr = np.array(train_accuracies)
        test_acc_arr = np.array(test_accuracies)
        train_loss_arr = np.array(train_losses)
        test_loss_arr = np.array(test_losses)

        print(f"Train accuracy: {train_acc_arr.mean():.4%} "
              f"± {train_acc_arr.std():.4%} "
              f"(var={train_acc_arr.var():.6e})")
        print(f"Test  accuracy: {test_acc_arr.mean():.4%} "
              f"± {test_acc_arr.std():.4%} "
              f"(var={test_acc_arr.var():.6e})")
        print(f"Train loss:     {train_loss_arr.mean():.6f} "
              f"± {train_loss_arr.std():.6f}")
        print(f"Test  loss:     {test_loss_arr.mean():.6f} "
              f"± {test_loss_arr.std():.6f}")
        print()
        print("Per-fold accuracies:")
        for i, (tra, tea) in enumerate(zip(train_accuracies, test_accuracies)):
            print(f"  Fold {i+1}: train={tra:.4%}, test={tea:.4%}")
    else:
        train_rmse_arr = np.array(train_rmses)
        test_rmse_arr = np.array(test_rmses)
        train_r2_arr = np.array(train_r2s)
        test_r2_arr = np.array(test_r2s)
        train_loss_arr = np.array(train_losses)
        test_loss_arr = np.array(test_losses)
        train_norm_rmse_arr = train_rmse_arr / np.array(train_mean_outputs)
        test_norm_rmse_arr = test_rmse_arr / np.array(test_mean_outputs)

        print(f"Train RMSE: {train_rmse_arr.mean():.6f} "
              f"± {train_rmse_arr.std():.6f} "
              f"(var={train_rmse_arr.var():.6e})")
        print(f"Test  RMSE: {test_rmse_arr.mean():.6f} "
              f"± {test_rmse_arr.std():.6f} "
              f"(var={test_rmse_arr.var():.6e})")
        print(f"Train RMSE (norm): {train_norm_rmse_arr.mean():.6f} "
              f"± {train_norm_rmse_arr.std():.6f}")
        print(f"Test  RMSE (norm): {test_norm_rmse_arr.mean():.6f} "
              f"± {test_norm_rmse_arr.std():.6f}")
        print(f"Train R²:   {train_r2_arr.mean():.6f} "
              f"± {train_r2_arr.std():.6f} "
              f"(var={train_r2_arr.var():.6e})")
        print(f"Test  R²:   {test_r2_arr.mean():.6f} "
              f"± {test_r2_arr.std():.6f} "
              f"(var={test_r2_arr.var():.6e})")
        print(f"Train loss: {train_loss_arr.mean():.6f} "
              f"± {train_loss_arr.std():.6f}")
        print(f"Test  loss: {test_loss_arr.mean():.6f} "
              f"± {test_loss_arr.std():.6f}")
        print()
        print("Per-fold metrics:")
        for i, (trm, tem, trr, ter) in enumerate(
            zip(train_rmses, test_rmses, train_r2s, test_r2s)
        ):
            print(f"  Fold {i+1}: train RMSE={trm:.6f}, test RMSE={tem:.6f}, "
                  f"train R²={trr:.6f}, test R²={ter:.6f}")
