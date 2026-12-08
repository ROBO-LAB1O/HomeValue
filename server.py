import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from model_utils import load_saved_model, predict_property


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "public"
MODEL_PATH = ROOT / "models" / "house_price_model.npz"
MAX_JSON_BYTES = 64 * 1024
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
REQUIRED_FIELDS = {
    "Neighborhood",
    "LotArea",
    "GrLivArea",
    "OverallQual",
    "YearBuilt",
}

# Labels and guidance translate this dataset's feature names into plain language.
FIELD_LABELS = {
    "MSSubClass": "Building class",
    "MSZoning": "Zoning category",
    "LotFrontage": "Street frontage",
    "LotArea": "Lot area",
    "Street": "Road access",
    "Alley": "Alley access",
    "LotShape": "Lot shape",
    "LandContour": "Land contour",
    "Utilities": "Utilities available",
    "LotConfig": "Lot configuration",
    "LandSlope": "Land slope",
    "Neighborhood": "Neighborhood",
    "Condition1": "Nearby conditions",
    "Condition2": "Other nearby conditions",
    "BldgType": "Home type",
    "HouseStyle": "Home layout",
    "OverallQual": "Overall quality",
    "OverallCond": "Overall condition",
    "YearBuilt": "Year built",
    "YearRemodAdd": "Year last remodeled",
    "RoofStyle": "Roof style",
    "RoofMatl": "Roof material",
    "Exterior1st": "Primary exterior material",
    "Exterior2nd": "Additional exterior material",
    "MasVnrType": "Masonry veneer type",
    "MasVnrArea": "Masonry veneer area",
    "ExterQual": "Exterior quality",
    "ExterCond": "Exterior condition",
    "Foundation": "Foundation type",
    "BsmtQual": "Basement height quality",
    "BsmtCond": "Basement condition",
    "BsmtExposure": "Basement exposure",
    "BsmtFinType1": "Primary finished basement area",
    "BsmtFinSF1": "Primary finished basement area size",
    "BsmtFinType2": "Additional finished basement area",
    "BsmtFinSF2": "Additional finished basement area size",
    "BsmtUnfSF": "Unfinished basement area",
    "TotalBsmtSF": "Total basement area",
    "Heating": "Heating type",
    "HeatingQC": "Heating quality",
    "CentralAir": "Central air conditioning",
    "Electrical": "Electrical system",
    "1stFlrSF": "First-floor area",
    "2ndFlrSF": "Second-floor area",
    "LowQualFinSF": "Lower-quality finished area",
    "GrLivArea": "Above-ground living area",
    "BsmtFullBath": "Basement full bathrooms",
    "BsmtHalfBath": "Basement half bathrooms",
    "FullBath": "Full bathrooms above ground",
    "HalfBath": "Half bathrooms above ground",
    "BedroomAbvGr": "Bedrooms above ground",
    "KitchenAbvGr": "Kitchens above ground",
    "KitchenQual": "Kitchen quality",
    "TotRmsAbvGrd": "Rooms above ground",
    "Functional": "Home functionality",
    "Fireplaces": "Fireplaces",
    "FireplaceQu": "Fireplace quality",
    "GarageType": "Garage type",
    "GarageYrBlt": "Garage year built",
    "GarageFinish": "Garage interior finish",
    "GarageCars": "Garage car capacity",
    "GarageArea": "Garage area",
    "GarageQual": "Garage quality",
    "GarageCond": "Garage condition",
    "PavedDrive": "Paved driveway",
    "WoodDeckSF": "Wood deck area",
    "OpenPorchSF": "Open porch area",
    "EnclosedPorch": "Enclosed porch area",
    "3SsnPorch": "Three-season porch area",
    "ScreenPorch": "Screened porch area",
    "PoolArea": "Pool area",
    "PoolQC": "Pool quality",
    "Fence": "Fence quality",
    "MiscFeature": "Other property feature",
    "MiscVal": "Other feature value",
    "MoSold": "Sale month",
    "YrSold": "Sale year",
    "SaleType": "Sale type",
    "SaleCondition": "Sale condition",
}
FIELD_HELP = {
    "Neighborhood": "Choose the location category supported by the training data (Ames, Iowa).",
    "LotArea": "Land area, in square feet.",
    "GrLivArea": "Above-ground living space, in square feet.",
    "OverallQual": "Overall materials and finish rating, from 1 (lowest) to 10 (highest).",
    "YearBuilt": "Original construction year.",
    "OverallCond": "Overall condition rating, from 1 (lowest) to 9 (highest).",
    "YearRemodAdd": "Year of the most recent remodeling.",
    "BedroomAbvGr": "Bedrooms above ground; basement bedrooms are separate.",
    "FullBath": "Full bathrooms above ground; basement bathrooms are separate.",
    "HalfBath": "Half bathrooms above ground; basement bathrooms are separate.",
    "TotalBsmtSF": "Total basement area, in square feet.",
    "GarageCars": "Garage capacity, measured in cars.",
    "GarageArea": "Garage area, in square feet.",
    "HouseStyle": "Number of stories and general floor layout.",
    "KitchenQual": "Kitchen finish quality.",
}
FIELD_UNITS = {
    "LotArea": "sq ft",
    "LotFrontage": "ft",
    "MasVnrArea": "sq ft",
    "BsmtFinSF1": "sq ft",
    "BsmtFinSF2": "sq ft",
    "BsmtUnfSF": "sq ft",
    "TotalBsmtSF": "sq ft",
    "1stFlrSF": "sq ft",
    "2ndFlrSF": "sq ft",
    "LowQualFinSF": "sq ft",
    "GrLivArea": "sq ft",
    "GarageArea": "sq ft",
    "WoodDeckSF": "sq ft",
    "OpenPorchSF": "sq ft",
    "EnclosedPorch": "sq ft",
    "3SsnPorch": "sq ft",
    "ScreenPorch": "sq ft",
    "PoolArea": "sq ft",
}
PRIMARY_FIELDS = [
    "Neighborhood",
    "LotArea",
    "GrLivArea",
    "OverallQual",
    "YearBuilt",
    "BedroomAbvGr",
    "FullBath",
    "HalfBath",
    "TotalBsmtSF",
    "GarageCars",
    "HouseStyle",
    "OverallCond",
    "YearRemodAdd",
    "KitchenQual",
    "ExterQual",
    "GarageArea",
    "CentralAir",
    "HeatingQC",
]
NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "NAmes": "North Ames",
    "NoRidge": "Northridge",
    "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights",
    "NWAmes": "Northwest Ames",
    "OldTown": "Old Town",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "SWISU": "South and West of Iowa State University",
    "Timber": "Timberland",
    "Veenker": "Veenker",
}
VALUE_LABELS = {
    "MSZoning": {
        "C (all)": "Commercial",
        "FV": "Floating village residential",
        "RH": "High-density residential",
        "RL": "Low-density residential",
        "RM": "Medium-density residential",
    },
    "BldgType": {
        "1Fam": "Single-family detached",
        "2fmCon": "Two-family conversion",
        "Duplex": "Duplex",
        "Twnhs": "Townhouse, inside unit",
        "TwnhsE": "Townhouse, end unit",
    },
    "HouseStyle": {
        "1.5Fin": "One-and-a-half stories, finished upper level",
        "1.5Unf": "One-and-a-half stories, unfinished upper level",
        "1Story": "One story",
        "2.5Fin": "Two-and-a-half stories, finished upper level",
        "2.5Unf": "Two-and-a-half stories, unfinished upper level",
        "2Story": "Two stories",
        "SFoyer": "Split foyer",
        "SLvl": "Split level",
    },
    "Neighborhood": NEIGHBORHOOD_LABELS,
    "Alley": {"Grvl": "Gravel", "Pave": "Paved"},
    "Utilities": {
        "AllPub": "All public utilities",
        "NoSeWa": "Electricity and gas only",
    },
    "Condition1": {
        "Artery": "Adjacent to a major street",
        "Feedr": "Adjacent to a feeder street",
        "Norm": "Normal",
        "PosA": "Near a positive feature",
        "PosN": "Near a positive feature (other)",
        "RRAe": "Near a negatively affecting railroad",
        "RRAn": "Adjacent to a railroad",
        "RRNe": "Near a railroad",
        "RRNn": "Adjacent to a north-south railroad",
    },
    "Condition2": {
        "Artery": "Adjacent to a major street",
        "Feedr": "Adjacent to a feeder street",
        "Norm": "Normal",
        "PosN": "Near a positive feature (other)",
        "RRAe": "Near a negatively affecting railroad",
        "RRAn": "Adjacent to a railroad",
        "RRNn": "Adjacent to a north-south railroad",
    },
    "RoofStyle": {
        "Flat": "Flat",
        "Gable": "Gable",
        "Gambrel": "Gambrel",
        "Hip": "Hip",
        "Mansard": "Mansard",
        "Shed": "Shed",
    },
    "RoofMatl": {
        "ClyTile": "Clay or tile",
        "CompShg": "Composite shingles",
        "Membran": "Membrane",
        "Metal": "Metal",
        "Roll": "Roll roofing",
        "Tar&Grv": "Tar and gravel",
        "WdShake": "Wood shakes",
        "WdShngl": "Wood shingles",
    },
    "Exterior1st": {
        "AsbShng": "Asbestos shingles",
        "AsphShn": "Asphalt shingles",
        "BrkComm": "Common brick",
        "BrkFace": "Brick face",
        "CBlock": "Cinder block",
        "CemntBd": "Cement board",
        "HdBoard": "Hardboard",
        "ImStucc": "Imitation stucco",
        "MetalSd": "Metal siding",
        "Plywood": "Plywood",
        "Stone": "Stone",
        "Stucco": "Stucco",
        "VinylSd": "Vinyl siding",
        "Wd Sdng": "Wood siding",
        "WdShing": "Wood shingles",
    },
    "Exterior2nd": {
        "AsbShng": "Asbestos shingles",
        "AsphShn": "Asphalt shingles",
        "Brk Cmn": "Common brick",
        "BrkFace": "Brick face",
        "CBlock": "Cinder block",
        "CmentBd": "Cement board",
        "HdBoard": "Hardboard",
        "ImStucc": "Imitation stucco",
        "MetalSd": "Metal siding",
        "Other": "Other material",
        "Plywood": "Plywood",
        "Stone": "Stone",
        "Stucco": "Stucco",
        "VinylSd": "Vinyl siding",
        "Wd Sdng": "Wood siding",
        "Wd Shng": "Wood shingles",
    },
    "MasVnrType": {
        "BrkCmn": "Common brick",
        "BrkFace": "Brick face",
        "Stone": "Stone",
    },
    "Foundation": {
        "BrkTil": "Brick and tile",
        "CBlock": "Concrete block",
        "PConc": "Poured concrete",
        "Slab": "Concrete slab",
        "Stone": "Stone",
        "Wood": "Wood",
    },
    "OverallQual": {str(value): "{} / 10".format(value) for value in range(1, 11)},
    "OverallCond": {str(value): "{} / 9".format(value) for value in range(1, 10)},
    "ExterQual": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair"},
    "KitchenQual": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair"},
    "ExterCond": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "HeatingQC": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "CentralAir": {"Y": "Yes", "N": "No"},
    "Street": {"Pave": "Paved", "Grvl": "Gravel"},
    "PavedDrive": {"Y": "Paved", "P": "Partial pavement", "N": "Not paved"},
    "LotShape": {
        "Reg": "Regular",
        "IR1": "Slightly irregular",
        "IR2": "Moderately irregular",
        "IR3": "Irregular",
    },
    "LandContour": {
        "Lvl": "Nearly level",
        "Bnk": "Banked",
        "HLS": "Hillside",
        "Low": "Low-lying",
    },
    "LandSlope": {"Gtl": "Gentle", "Mod": "Moderate", "Sev": "Severe"},
    "LotConfig": {
        "Inside": "Interior lot",
        "Corner": "Corner lot",
        "CulDSac": "Cul-de-sac",
        "FR2": "Frontage on two sides",
        "FR3": "Frontage on three sides",
    },
    "GarageFinish": {"Fin": "Finished", "RFn": "Rough finished", "Unf": "Unfinished"},
    "BsmtQual": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair"},
    "BsmtCond": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "BsmtExposure": {
        "Gd": "Good exposure",
        "Av": "Average exposure",
        "Mn": "Minimum exposure",
        "No": "No exposure",
    },
    "BsmtFinType1": {
        "GLQ": "Good living quarters",
        "ALQ": "Average living quarters",
        "BLQ": "Below-average living quarters",
        "Rec": "Average recreation room",
        "LwQ": "Low-quality living quarters",
        "Unf": "Unfinished",
    },
    "BsmtFinType2": {
        "GLQ": "Good living quarters",
        "ALQ": "Average living quarters",
        "BLQ": "Below-average living quarters",
        "Rec": "Average recreation room",
        "LwQ": "Low-quality living quarters",
        "Unf": "Unfinished",
    },
    "Heating": {
        "Floor": "Floor furnace",
        "GasA": "Gas forced-air furnace",
        "GasW": "Gas hot-water or steam",
        "Grav": "Gravity furnace",
        "OthW": "Other hot-water or steam",
        "Wall": "Wall furnace",
    },
    "Electrical": {
        "FuseA": "Fuse box, adequate",
        "FuseF": "Fuse box, typically 60 amps",
        "FuseP": "Fuse box, poor",
        "Mix": "Mixed wiring",
        "SBrkr": "Standard circuit breakers",
    },
    "Functional": {
        "Typ": "Typical",
        "Min1": "Minor deductions (level 1)",
        "Min2": "Minor deductions (level 2)",
        "Mod": "Moderate deductions",
        "Maj1": "Major deductions (level 1)",
        "Maj2": "Major deductions (level 2)",
    },
    "FireplaceQu": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair", "Po": "Poor"},
    "GarageType": {
        "2Types": "More than one garage type",
        "Attchd": "Attached",
        "Basment": "Basement garage",
        "BuiltIn": "Built-in",
        "CarPort": "Car port",
        "Detchd": "Detached",
    },
    "GarageQual": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "GarageCond": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "PoolQC": {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair"},
    "Fence": {
        "GdPrv": "Good privacy",
        "GdWo": "Good wood",
        "MnPrv": "Minimum privacy",
        "MnWw": "Minimum wood/wire",
    },
    "MiscFeature": {
        "Gar2": "Second garage",
        "Othr": "Other feature",
        "Shed": "Shed",
    },
    "SaleType": {
        "WD": "Warranty deed (regular sale)",
        "New": "New construction",
        "COD": "Court officer deed",
        "CWD": "Warranty deed (cash)",
        "Con": "Contract",
        "ConLw": "Contract (low down payment)",
        "ConLI": "Contract (low interest)",
        "ConLD": "Contract (low down payment)",
        "Oth": "Other sale type",
    },
    "SaleCondition": {
        "Normal": "Normal sale",
        "Abnorml": "Abnormal sale",
        "AdjLand": "Adjacent land purchase",
        "Alloca": "Allocation",
        "Family": "Family sale",
        "Partial": "Partial",
    },
}
CORE_REQUIRED_FIELDS = {
    "Neighborhood",
    "LotArea",
    "GrLivArea",
    "OverallQual",
    "YearBuilt",
}
INTEGER_FIELDS = {
    "MSSubClass",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "MoSold",
    "YrSold",
}


def _option_label(feature, value):
    """Map a saved category to a readable choice without changing its model value."""
    if value == "(missing)":
        return "Not present / not recorded"
    if feature in VALUE_LABELS and value in VALUE_LABELS[feature]:
        return VALUE_LABELS[feature][value]
    return value.replace("_", " ")


def build_form_fields(model):
    """Build form controls from feature columns and categories in the saved model."""
    preprocessor = model["preprocessor"]
    numeric_columns = set(preprocessor["numeric_columns"])
    features = set(preprocessor["feature_columns"])
    if not CORE_REQUIRED_FIELDS.issubset(features):
        raise ValueError(
            "The saved model does not support all required HomeValue inputs: {}".format(
                ", ".join(sorted(CORE_REQUIRED_FIELDS - features))
            )
        )

    ordered_columns = [column for column in PRIMARY_FIELDS if column in features]
    ordered_columns.extend(
        column
        for column in preprocessor["feature_columns"]
        if column not in ordered_columns
    )
    fields = []
    for column in ordered_columns:
        is_numeric = column in numeric_columns
        options = []
        if not is_numeric:
            options = [
                {"value": value, "label": _option_label(column, value)}
                for value in preprocessor["category_levels"][column]
            ]
        fields.append(
            {
                "key": column,
                "label": FIELD_LABELS.get(column, column),
                "type": "number" if is_numeric else "select",
                "group": "main" if column in PRIMARY_FIELDS else "advanced",
                "required": column in CORE_REQUIRED_FIELDS,
                "integer": column in INTEGER_FIELDS,
                "unit": FIELD_UNITS.get(column, ""),
                "help": FIELD_HELP.get(column, ""),
                "options": options,
                "min": (
                    1
                    if column == "OverallQual"
                    else 1
                    if column == "OverallCond"
                    else 1
                    if column == "MoSold"
                    else 0
                    if is_numeric
                    else None
                ),
                "max": (
                    10
                    if column == "OverallQual"
                    else 9
                    if column == "OverallCond"
                    else 12
                    if column == "MoSold"
                    else None
                ),
            }
        )
    return fields


class HomeValueHandler(BaseHTTPRequestHandler):
    """Serve HomeValue's local web app and JSON property estimate API."""

    server_version = "HomeValueLocal/1.0"

    def _send_bytes(self, status, body, content_type):
        """Send a response with consistent cache and browser security headers."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, payload):
        """Serialize API responses as UTF-8 JSON."""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self):
        """Read a small JSON request body and reject missing or malformed payloads."""
        if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
            raise ValueError("Send property details as JSON.")
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError as error:
            raise ValueError("A valid request size is required.") from error
        if content_length <= 0:
            raise ValueError("The request body is empty.")
        if content_length > MAX_JSON_BYTES:
            raise ValueError("The request is too large.")
        body = self.rfile.read(content_length)
        if len(body) != content_length:
            raise ValueError("The request body was incomplete.")
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Request body must be valid UTF-8 JSON.") from error
        if not isinstance(payload, dict):
            raise ValueError("Send one JSON object containing the property details.")
        details = payload.get("details", payload)
        if not isinstance(details, dict):
            raise ValueError("Property details must be a JSON object.")
        return details

    def do_GET(self):
        """Serve the landing page, static assets, or model-derived form schema."""
        path = urlsplit(self.path).path
        if path == "/api/schema":
            model = self.server.model_bundle
            self._send_json(
                200,
                {
                    "brand": "HomeValue",
                    "target": model["target"],
                    "currency": "USD",
                    "region": "Ames, Iowa",
                    "fields": self.server.form_fields,
                },
            )
            return
        if path not in STATIC_FILES:
            self._send_json(404, {"error": "Page not found."})
            return
        filename, content_type = STATIC_FILES[path]
        try:
            body = (WEB_ROOT / filename).read_bytes()
        except OSError:
            self._send_json(500, {"error": "Could not load the website files."})
            return
        self._send_bytes(200, body, content_type)

    def do_POST(self):
        """Validate one property's details and estimate its price with the loaded model."""
        if urlsplit(self.path).path != "/api/estimate":
            self._send_json(404, {"error": "Endpoint not found."})
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        }:
            self._send_json(403, {"error": "Requests must come from the HomeValue page."})
            return

        try:
            details = self._read_json_body()
            fields_by_key = {
                field["key"]: field for field in self.server.form_fields
            }
            unknown_fields = sorted(set(details) - set(fields_by_key))
            if unknown_fields:
                raise ValueError(
                    "Unsupported property fields: {}".format(", ".join(unknown_fields))
                )

            cleaned_details = {}
            for key, value in details.items():
                if value is None or value == "":
                    continue
                field = fields_by_key[key]
                if field["type"] == "number":
                    if isinstance(value, bool):
                        raise ValueError("{} must be a number.".format(field["label"]))
                    try:
                        number = float(value)
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            "{} must be a number.".format(field["label"])
                        ) from error
                    if not math.isfinite(number):
                        raise ValueError("{} must be finite.".format(field["label"]))
                    if field["min"] is not None and number < field["min"]:
                        raise ValueError(
                            "{} must be at least {}.".format(
                                field["label"], field["min"]
                            )
                        )
                    if field["max"] is not None and number > field["max"]:
                        raise ValueError(
                            "{} must be no more than {}.".format(
                                field["label"], field["max"]
                            )
                        )
                    if field["integer"] and not number.is_integer():
                        raise ValueError(
                            "{} must be a whole number.".format(field["label"])
                        )
                    cleaned_details[key] = int(number) if number.is_integer() else number
                else:
                    allowed_values = {option["value"] for option in field["options"]}
                    if not isinstance(value, str) or value not in allowed_values:
                        raise ValueError(
                            "Choose a listed option for {}.".format(field["label"])
                        )
                    cleaned_details[key] = value

            missing_required = sorted(
                key
                for key in CORE_REQUIRED_FIELDS
                if key not in cleaned_details
            )
            if missing_required:
                labels = [fields_by_key[key]["label"] for key in missing_required]
                raise ValueError(
                    "Please fill in these required details: {}.".format(
                        ", ".join(labels)
                    )
                )

            prediction = predict_property(cleaned_details, self.server.model_bundle)
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return

        self._send_json(
            200,
            {
                "prediction": prediction,
                "target": self.server.model_bundle["target"],
                "currency": "USD",
                "region": "Ames, Iowa",
                "submitted": {
                    field["key"]: cleaned_details[field["key"]]
                    for field in self.server.form_fields
                    if field["key"] in cleaned_details
                },
                "used_training_defaults": [
                    field["key"]
                    for field in self.server.form_fields
                    if field["key"] not in cleaned_details
                ],
            },
        )

    def log_message(self, format_string, *args):
        """Log local requests without printing uploaded property values."""
        super().log_message(format_string, *args)


def main():
    """Load the trained model once and run the local HomeValue website."""
    try:
        model = load_saved_model(MODEL_PATH)
        fields = build_form_fields(model)
    except (OSError, ValueError) as error:
        raise SystemExit(
            "Could not start HomeValue: {}. Train a model first with train.py.".format(
                error
            )
        )

    # Bind only to loopback so uploaded form data and predictions stay on this computer.
    server = ThreadingHTTPServer(("127.0.0.1", 8000), HomeValueHandler)
    server.model_bundle = model
    server.form_fields = fields
    print("HomeValue is ready at http://127.0.0.1:8000")
    print(
        "Loaded {} model features once. Press Ctrl+C to stop.".format(
            len(model["preprocessor"]["feature_columns"])
        )
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping HomeValue.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
