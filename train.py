import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import fit_preprocessor, transform_features


def _fit_ridge(design_matrix, target, alpha):
    """Fit Ridge coefficients by least squares with an unpenalized intercept."""
    penalty = np.eye(design_matrix.shape[1], dtype=float) * np.sqrt(alpha)
    # The first design column is the intercept, so leave it unpenalized.
    penalty[0, 0] = 0.0
    augmented_matrix = np.vstack((design_matrix, penalty))
    augmented_target = np.concatenate(
        (target, np.zeros(design_matrix.shape[1], dtype=float))
    )
    coefficients, _, _, _ = np.linalg.lstsq(
        augmented_matrix, augmented_target, rcond=None
    )
    return coefficients


def main():
    """Validate training data, score a holdout split, and save a fitted model."""
    parser = argparse.ArgumentParser(
        description="Train a house-price model using NumPy and Pandas."
    )
    parser.add_argument("--data", required=True, help="Path to the input CSV file.")
    parser.add_argument("--target", required=True, help="Name of the numeric price column.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=10.0,
        help="Non-negative Ridge L2 regularization strength (default: 10.0).",
    )
    parser.add_argument(
        "--output",
        default="models/house_price_model.npz",
        help="Path where the NumPy model parameters will be saved.",
    )
    args = parser.parse_args()

    # Reject invalid regularization strengths before loading or processing data.
    if not np.isfinite(args.alpha) or args.alpha < 0:
        parser.error("--alpha must be a finite, non-negative number.")

    # Load the labeled CSV, separate its target, and discard the non-predictive ID.
    data_path = Path(args.data)
    if not data_path.is_file():
        parser.error("CSV file not found: {}".format(data_path))

    data = pd.read_csv(data_path)
    if args.target not in data.columns:
        parser.error(
            "Target column {!r} not found. CSV columns: {}".format(
                args.target, ", ".join(map(str, data.columns))
            )
        )

    target = pd.to_numeric(data.pop(args.target), errors="coerce")
    if "Id" in data.columns:
        data = data.drop(columns=["Id"])

    target_values = target.to_numpy(dtype=float)
    valid_target = np.isfinite(target_values)
    features = data.loc[valid_target].reset_index(drop=True)
    target_values = target_values[valid_target]
    if features.empty or features.shape[1] == 0:
        parser.error("The CSV must contain feature columns and numeric target values.")
    if len(target_values) < 2:
        parser.error("At least two rows with numeric target values are required.")
    if np.any(target_values < 0):
        parser.error("Target prices must be non-negative to apply the log1p transform.")

    # Keep a deterministic holdout split so repeated training runs are comparable.
    rng = np.random.default_rng(42)
    row_indices = rng.permutation(len(target_values))
    test_count = min(
        len(target_values) - 1, max(1, int(np.ceil(0.2 * len(target_values))))
    )
    test_indices = row_indices[:test_count]
    train_indices = row_indices[test_count:]

    train_features = features.iloc[train_indices]
    test_features = features.iloc[test_indices]
    y_train = target_values[train_indices]
    y_test = target_values[test_indices]

    # Learn preprocessing only from training rows to avoid leaking test information.
    preprocessor = fit_preprocessor(train_features)
    x_train = transform_features(train_features, preprocessor)
    x_test = transform_features(test_features, preprocessor)

    log_y_train = np.log1p(y_train)
    coefficients = _fit_ridge(x_train, log_y_train, args.alpha)
    log_predictions = x_test @ coefficients
    predictions = np.expm1(log_predictions)
    errors = y_test - predictions
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))
    total_sum_squares = np.sum((y_test - np.mean(y_test)) ** 2)
    residual_sum_squares = np.sum(errors**2)
    if total_sum_squares == 0:
        r_squared = 1.0 if residual_sum_squares == 0 else 0.0
    else:
        r_squared = 1.0 - residual_sum_squares / total_sum_squares

    print("Mean absolute error: {:.2f}".format(mae))
    print("Root mean squared error: {:.2f}".format(rmse))
    print("R-squared: {:.3f}".format(r_squared))

    # Refit on every labeled row so the saved model uses all available training data.
    preprocessor = fit_preprocessor(features)
    full_design_matrix = transform_features(features, preprocessor)
    coefficients = _fit_ridge(
        full_design_matrix, np.log1p(target_values), args.alpha
    )

    # Save coefficients and preprocessing metadata together for later predictions.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output_file:
        np.savez_compressed(
            output_file,
            coefficients=coefficients,
            design_columns=np.asarray(preprocessor["design_columns"], dtype=str),
            target=np.asarray(args.target),
            feature_columns=np.asarray(preprocessor["feature_columns"], dtype=str),
            numeric_columns=np.asarray(preprocessor["numeric_columns"], dtype=str),
            numeric_medians=np.asarray(preprocessor["numeric_medians"], dtype=float),
            numeric_means=np.asarray(preprocessor["numeric_means"], dtype=float),
            numeric_scales=np.asarray(preprocessor["numeric_scales"], dtype=float),
            categorical_columns=np.asarray(preprocessor["categorical_columns"], dtype=str),
            category_levels=np.asarray(json.dumps(preprocessor["category_levels"])),
            alpha=np.asarray(args.alpha),
            target_transform=np.asarray("log1p"),
        )
    print("Saved NumPy model parameters to {}".format(output_path))


if __name__ == "__main__":
    main()
