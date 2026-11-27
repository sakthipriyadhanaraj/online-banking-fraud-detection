"""Local fraud-classification demo with a JSON API and browser interface."""
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODEL_PATH = Path(__file__).resolve().parent / "models" / "fraud_pipeline.joblib"
TRANSACTION_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
FEATURES = ["type", "amount", "step"]


def validate_transaction(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object.")
    transaction_type = payload.get("transaction_type")
    if not isinstance(transaction_type, str) or transaction_type not in TRANSACTION_TYPES:
        raise ValueError("Select a supported transaction type.")

    values = {"type": transaction_type}
    for field in FEATURES[1:]:
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} must be a number.")
        try:
            number = float(value)
        except (ValueError, OverflowError):
            raise ValueError(f"{field} must be a finite non-negative number.") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{field} must be a finite non-negative number.")
        values[field] = number

    if not values["step"].is_integer() or not 1 <= values["step"] <= 744:
        raise ValueError("step must be an integer from 1 to 744.")
    return pd.DataFrame([values], columns=FEATURES)


def create_app(model=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    if model is None:
        model_path = Path(os.environ.get("FRAUD_MODEL_PATH", str(MODEL_PATH)))
        if model_path.is_file():
            # Load only a trusted model generated locally by train.py.
            model = joblib.load(model_path)

    @app.get("/")
    @app.get("/main")
    @app.get("/mm")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ready" if model is not None else "model_unavailable"), 200 if model is not None else 503

    @app.post("/api/predict")
    @app.post("/predict")
    def predict():
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json."), 415

        try:
            transaction = validate_transaction(request.get_json(silent=True))
        except ValueError as error:
            return jsonify(error=str(error)), 400

        if model is None:
            return jsonify(error="Train a model with train.py before requesting predictions."), 503

        prediction = int(model.predict(transaction)[0])
        return jsonify(
            prediction="potential_fraud" if prediction == 1 else "legitimate",
            model_prediction=prediction,
        )

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Request body is too large."), 413

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
