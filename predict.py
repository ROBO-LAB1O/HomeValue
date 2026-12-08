import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import load_saved_model, transform_features


def _load_model(model_path, parser):
    """Load coefficients and preprocessing metadata, reporting invalid models clearly."""
    try:
        model = load_saved_model(model_path)
    except (OSError, ValueError) as error:
        parser.error("Could not read model file: {}".format(error))

    return model["coefficients"], model["target"], model["preprocessor"]


def main():
    """Predict prices for a CSV and save the original rows with estimates added."""
    parser = argparse.ArgumentParser(
        description="Predict house prices from a new CSV using a saved NumPy model."
    )
    parser.add_argument("--data", required=True, help="Path to the new input CSV file.")
    parser.add_argument(
        "--model",
        default="models/house_price_model.npz",
        help="Saved model created by train.py.",
    )
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Path for the CSV containing the input data and predictions.",
    )
    args = parser.parse_args()

    # Validate file paths and avoid overwriting the input or saved model.
    data_path = Path(args.data)
    if not data_path.is_file():
        parser.error("Input CSV file not found: {}".format(data_path))

    model_path = Path(args.model)
    output_path = Path(args.output)
    if output_path.resolve() == data_path.resolve():
        parser.error("Output path must not overwrite the input CSV.")
    if output_path.resolve() == model_path.resolve():
        parser.error("Output path must not overwrite the saved model.")

    # Read the new data and load the matching saved model.
    try:
        data = pd.read_csv(data_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        parser.error("Could not read input CSV: {}".format(error))
    if data.empty:
        parser.error("Input CSV has no rows to predict.")

    coefficients, target, preprocessor = _load_model(model_path, parser)

    # Match the model's required columns while keeping original data for output.
    features = data.drop(columns=[target, "Id"], errors="ignore")
    missing_columns = [
        column
        for column in preprocessor["feature_columns"]
        if column not in features.columns
    ]
    if missing_columns:
        parser.error(
            "Input CSV is missing required feature columns: {}".format(
                ", ".join(missing_columns)
            )
        )

    extra_columns = [
        column
        for column in features.columns
        if column not in preprocessor["feature_columns"]
    ]
    if extra_columns:
        print(
            "Ignoring columns not used by the model: {}".format(
                ", ".join(map(str, extra_columns))
            )
        )

    # Transform features with training-time statistics and convert log prices back.
    try:
        design_matrix = transform_features(features, preprocessor)
    except (TypeError, ValueError) as error:
        parser.error("Could not preprocess input data: {}".format(error))
    if design_matrix.shape[1] != len(coefficients):
        parser.error("Input features do not match the saved model's design.")

    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.expm1(design_matrix @ coefficients)
    if not np.isfinite(predictions).all():
        parser.error(
            "Predictions contain non-finite values; check whether input values are "
            "within a reasonable range."
        )

    prediction_column = "Predicted_{}".format(target)
    if prediction_column in data.columns:
        parser.error(
            "Input CSV already contains the output column {!r}.".format(
                prediction_column
            )
        )

    output = data.copy()
    output[prediction_column] = predictions

    # If real prices are included, report metrics to check prediction accuracy.
    if target in data.columns:
        actual = pd.to_numeric(data[target], errors="coerce").to_numpy(dtype=float)
        valid_actual = np.isfinite(actual)
        if valid_actual.any():
            errors = actual[valid_actual] - predictions[valid_actual]
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors**2))
            total_sum_squares = np.sum(
                (actual[valid_actual] - np.mean(actual[valid_actual])) ** 2
            )
            residual_sum_squares = np.sum(errors**2)
            if total_sum_squares == 0:
                r_squared = 1.0 if residual_sum_squares == 0 else 0.0
            else:
                r_squared = 1.0 - residual_sum_squares / total_sum_squares
            print("Mean absolute error: {:.2f}".format(mae))
            print("Root mean squared error: {:.2f}".format(rmse))
            print("R-squared: {:.3f}".format(r_squared))

    # Save the uploaded rows with a new predicted-price column.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.to_csv(output_path, index=False)
    except OSError as error:
        parser.error("Could not write predictions: {}".format(error))
    print("Predicted {} rows; saved to {}".format(len(output), output_path))


if __name__ == "__main__":
    main()
