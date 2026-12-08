from contextlib import asynccontextmanager
from math import isfinite
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from model_utils import load_saved_model, predict_property
from server import build_form_fields


MODEL_PATH = Path(__file__).resolve().parent / "models" / "house_price_model.npz"
PUBLIC_DIRECTORY = Path(__file__).resolve().parent / "public"
CORE_REQUIRED_FIELDS = {
    "Neighborhood",
    "LotArea",
    "GrLivArea",
    "OverallQual",
    "YearBuilt",
}


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the saved model once when a Vercel function instance starts."""
    try:
        model = load_saved_model(MODEL_PATH)
        fields = build_form_fields(model)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            "HomeValue could not load its deployed model: {}".format(error)
        ) from error

    application.state.model_bundle = model
    application.state.form_fields = fields
    yield


# Vercel discovers this FastAPI app and invokes it as a Python function.
app = FastAPI(title="HomeValue", lifespan=lifespan)


def _validate_details(details: Any, fields: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate form input against the feature and category schema from the model."""
    if not isinstance(details, dict):
        raise HTTPException(
            status_code=400, detail="Property details must be a JSON object."
        )

    fields_by_key = {field["key"]: field for field in fields}
    unknown_fields = sorted(set(details) - set(fields_by_key))
    if unknown_fields:
        raise HTTPException(
            status_code=400,
            detail="Unsupported property fields: {}".format(", ".join(unknown_fields)),
        )

    cleaned_details = {}
    for key, value in details.items():
        if value is None or value == "":
            continue
        field = fields_by_key[key]
        if field["type"] == "number":
            if isinstance(value, bool):
                raise HTTPException(
                    status_code=400,
                    detail="{} must be a number.".format(field["label"]),
                )
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    status_code=400,
                    detail="{} must be a number.".format(field["label"]),
                ) from error
            if not isfinite(number):
                raise HTTPException(
                    status_code=400,
                    detail="{} must be finite.".format(field["label"]),
                )
            if field["min"] is not None and number < field["min"]:
                raise HTTPException(
                    status_code=400,
                    detail="{} must be at least {}.".format(
                        field["label"], field["min"]
                    ),
                )
            if field["max"] is not None and number > field["max"]:
                raise HTTPException(
                    status_code=400,
                    detail="{} must be no more than {}.".format(
                        field["label"], field["max"]
                    ),
                )
            if field["integer"] and not number.is_integer():
                raise HTTPException(
                    status_code=400,
                    detail="{} must be a whole number.".format(field["label"]),
                )
            cleaned_details[key] = int(number) if number.is_integer() else number
        else:
            allowed_values = {option["value"] for option in field["options"]}
            if not isinstance(value, str) or value not in allowed_values:
                raise HTTPException(
                    status_code=400,
                    detail="Choose a listed option for {}.".format(field["label"]),
                )
            cleaned_details[key] = value

    missing_required = sorted(CORE_REQUIRED_FIELDS - set(cleaned_details))
    if missing_required:
        labels = [fields_by_key[key]["label"] for key in missing_required]
        raise HTTPException(
            status_code=400,
            detail="Please fill in these required details: {}.".format(
                ", ".join(labels)
            ),
        )
    return cleaned_details


def _check_same_origin(request: Request) -> None:
    """Reject browser form submissions initiated by a different website origin."""
    origin = request.headers.get("origin")
    if origin is None:
        return
    origin_host = urlsplit(origin).netloc
    allowed_hosts = {
        request.headers.get("host", ""),
        request.headers.get("x-forwarded-host", ""),
    }
    if origin_host not in allowed_hosts:
        raise HTTPException(
            status_code=403,
            detail="Requests must come from the HomeValue website.",
        )


@app.get("/api/schema")
async def get_schema(request: Request):
    """Return user-facing fields built from the deployed model's saved features."""
    model = request.app.state.model_bundle
    return {
        "brand": "HomeValue",
        "target": model["target"],
        "currency": "USD",
        "region": "Ames, Iowa",
        "fields": request.app.state.form_fields,
    }


@app.post("/api/estimate")
async def estimate_property(request: Request, payload: dict[str, Any]):
    """Validate one property's JSON and return its estimate without retraining."""
    _check_same_origin(request)
    details = payload.get("details", payload)
    cleaned_details = _validate_details(details, request.app.state.form_fields)
    try:
        prediction = predict_property(cleaned_details, request.app.state.model_bundle)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "prediction": prediction,
        "target": request.app.state.model_bundle["target"],
        "currency": "USD",
        "region": "Ames, Iowa",
        "submitted": {
            field["key"]: cleaned_details[field["key"]]
            for field in request.app.state.form_fields
            if field["key"] in cleaned_details
        },
        "used_training_defaults": [
            field["key"]
            for field in request.app.state.form_fields
            if field["key"] not in cleaned_details
        ],
    }


app.mount(
    "/",
    StaticFiles(directory=str(PUBLIC_DIRECTORY), html=True),
    name="public",
)
