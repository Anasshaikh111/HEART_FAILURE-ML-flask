# app.py
from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "logreg_pipeline.joblib")
model = joblib.load(MODEL_PATH)

# The feature order expected by the model
FEATURES = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time"
]

@app.route("/")
def index():
    return render_template("index.html", features=FEATURES)

@app.route("/predict", methods=["POST"])
def predict():
    # Collect form inputs into a DataFrame with correct order
    try:
        data = {f: float(request.form.get(f)) for f in FEATURES}
    except Exception as e:
        return f"Invalid input: {e}", 400

    X = pd.DataFrame([data], columns=FEATURES)
    proba = model.predict_proba(X)[0, 1]   # probability of DEATH_EVENT=1
    pred = int(model.predict(X)[0])

    return render_template("index.html", features=FEATURES, result={"prediction": pred, "probability": float(proba), "inputs": data})

@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json()
    if payload is None:
        return jsonify({"error": "Expecting JSON body"}), 400
    try:
        row = [float(payload[f]) for f in FEATURES]
    except KeyError as e:
        return jsonify({"error": f"Missing feature: {e}"}), 400
    except Exception as e:
        return jsonify({"error": f"Invalid value: {e}"}), 400

    X = pd.DataFrame([row], columns=FEATURES)
    proba = model.predict_proba(X)[0, 1]
    pred = int(model.predict(X)[0])

    return jsonify({"prediction": pred, "probability": float(proba)})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
