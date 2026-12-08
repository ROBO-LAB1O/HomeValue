import json
from pathlib import Path

import numpy as np
import pandas as pd


# Keep the model contract here so both the website and CSV predictor load models identically.
MODEL_FIELDS = {
    "coefficients",
    "design_columns",
    "target",
    "feature_columns",
    "numeric_columns",
    "numeric_medians",
    "numeric_means",
    "numeric_scales",
    "categorical_columns",
    "category_levels",
    "target_transform",
}


def _numeric_values(series):
    """Convert a feature to numbers and treat invalid or infinite values as missing."""
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan)


def _category_values(series):
    """Convert categories to text and give missing entries a consistent label."""
    return series.astype("string").fillna("(missing)").astype(str)


def fit_preprocessor(train_features):
    """Learn feature types, fill values, scales, and categories from training rows."""
    numeric_columns = train_features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in train_features.columns if column not in numeric_columns
    ]

    # Save numeric imputation and scaling values for use on validation and new rows.
    numeric_medians = []
    numeric_means = []
    numeric_scales = []
    for column in numeric_columns:
        values = _numeric_values(train_features[column])
        median = float(values.median()) if values.notna().any() else 0.0
        values = values.fillna(median).to_numpy(dtype=float)

        mean = float(np.mean(values))
        scale = float(np.std(values))
        if not np.isfinite(mean) or not np.isfinite(scale):
            raise ValueError(
                "Numeric feature {!r} has values too large to scale.".format(column)
            )
        if scale == 0:
            scale = 1.0

        numeric_medians.append(median)
        numeric_means.append(mean)
        numeric_scales.append(scale)

    # Learn categorical levels once so future data uses the identical encoding.
    category_levels = {
        column: sorted(_category_values(train_features[column]).unique().tolist())
        for column in categorical_columns
    }

    design_columns = ["intercept"]
    design_columns.extend("numeric:{}".format(column) for column in numeric_columns)
    for column in categorical_columns:
        design_columns.extend(
            "category:{}={}".format(column, level)
            for level in category_levels[column][1:]
        )

    return {
        "feature_columns": train_features.columns.tolist(),
        "numeric_columns": numeric_columns,
        "numeric_medians": numeric_medians,
        "numeric_means": numeric_means,
        "numeric_scales": numeric_scales,
        "categorical_columns": categorical_columns,
        "category_levels": category_levels,
        "design_columns": design_columns,
    }


def transform_features(features, preprocessor):
    """Build the model's design matrix using previously learned preprocessing data."""
    missing_columns = [
        column
        for column in preprocessor["feature_columns"]
        if column not in features.columns
    ]
    if missing_columns:
        raise ValueError(
            "Input is missing required feature columns: {}".format(
                ", ".join(missing_columns)
            )
        )

    # Add the intercept and apply training medians and scales to numeric features.
    parts = [np.ones(len(features), dtype=float)]
    for column, median, mean, scale in zip(
        preprocessor["numeric_columns"],
        preprocessor["numeric_medians"],
        preprocessor["numeric_means"],
        preprocessor["numeric_scales"],
    ):
        values = _numeric_values(features[column]).fillna(median).to_numpy(dtype=float)
        parts.append((values - mean) / scale)

    # Apply training category levels; unknown categories use the reference level.
    for column in preprocessor["categorical_columns"]:
        values = _category_values(features[column])
        for level in preprocessor["category_levels"][column][1:]:
            parts.append((values == level).to_numpy(dtype=float))

    return np.column_stack(parts)


def load_saved_model(model_path):
    """Load and validate coefficients and preprocessing metadata from a NumPy archive."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError("Model file not found: {}".format(model_path))

    try:
        with np.load(model_path, allow_pickle=False) as saved:
            missing_fields = MODEL_FIELDS.difference(saved.files)
            if missing_fields:
                raise ValueError(
                    "Model file is missing required fields: {}".format(
                        ", ".join(sorted(missing_fields))
                    )
                )
            preprocessor = {
                "feature_columns": saved["feature_columns"].tolist(),
                "numeric_columns": saved["numeric_columns"].tolist(),
                "numeric_medians": saved["numeric_medians"].tolist(),
                "numeric_means": saved["numeric_means"].tolist(),
                "numeric_scales": saved["numeric_scales"].tolist(),
                "categorical_columns": saved["categorical_columns"].tolist(),
                "category_levels": json.loads(str(saved["category_levels"])),
                "design_columns": saved["design_columns"].tolist(),
            }
            coefficients = saved["coefficients"].copy()
            target = str(saved["target"])
            target_transform = str(saved["target_transform"])
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("Could not read model file: {}".format(error)) from error

    if target_transform != "log1p":
        raise ValueError("Unsupported model target transform: {}".format(target_transform))
    if coefficients.ndim != 1 or len(coefficients) != len(preprocessor["design_columns"]):
        raise ValueError("Model coefficients do not match its saved design columns.")
    if not np.isfinite(coefficients).all():
        raise ValueError("Model contains non-finite coefficients.")
    if len(preprocessor["numeric_columns"]) != len(preprocessor["numeric_medians"]):
        raise ValueError("Model numeric feature metadata has inconsistent lengths.")
    if len(preprocessor["numeric_columns"]) != len(preprocessor["numeric_means"]):
        raise ValueError("Model numeric scaling metadata has inconsistent lengths.")
    if len(preprocessor["numeric_columns"]) != len(preprocessor["numeric_scales"]):
        raise ValueError("Model numeric scaling metadata has inconsistent lengths.")
    if set(preprocessor["numeric_columns"]) & set(preprocessor["categorical_columns"]):
        raise ValueError("Model lists a feature as both numeric and categorical.")
    if set(preprocessor["feature_columns"]) != (
        set(preprocessor["numeric_columns"]) | set(preprocessor["categorical_columns"])
    ):
        raise ValueError("Model feature columns do not match its preprocessing metadata.")
    if not all(
        column in preprocessor["category_levels"]
        and preprocessor["category_levels"][column]
        for column in preprocessor["categorical_columns"]
    ):
        raise ValueError("Model categorical levels are incomplete.")

    return {
        "coefficients": coefficients,
        "target": target,
        "target_transform": target_transform,
        "preprocessor": preprocessor,
    }


def predict_property(details, model):
    """Build one model-compatible row and return its price prediction."""
    preprocessor = model["preprocessor"]
    numeric_defaults = dict(
        zip(preprocessor["numeric_columns"], preprocessor["numeric_medians"])
    )
    features = {}

    for column in preprocessor["feature_columns"]:
        if column in details:
            features[column] = details[column]
        elif column in numeric_defaults:
            features[column] = numeric_defaults[column]
        else:
            features[column] = preprocessor["category_levels"][column][0]

    property_row = pd.DataFrame(
        [features], columns=preprocessor["feature_columns"]
    )
    design_matrix = transform_features(property_row, preprocessor)
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = float(np.expm1(design_matrix @ model["coefficients"])[0])
    if not np.isfinite(prediction):
        raise ValueError("Prediction was not finite; check the submitted values.")
    return prediction
