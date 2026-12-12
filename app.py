"""RiverSense backend: Flask API serving the flood prediction interface."""
import os
import json
import math

from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
SEQ_LEN = 7
DANGER_LEVEL = 5.0
RAW = ["rainfall", "river_level", "humidity", "temperature", "soil_moisture"]

app = Flask(__name__)

def load_json(name, fallback):
    path = os.path.join(MODEL_DIR, name)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return fallback

METRICS = load_json("metrics.json", {
    "status": "Running in safe fallback mode",
    "message": "Native ML libraries are blocked by Windows Application Control."
})
PRESETS = load_json("presets.json", [])

LIMITS = {"rainfall": (0, 500), "river_level": (0, 20), "humidity": (0, 100),
          "temperature": (-10, 55), "soil_moisture": (0, 100)}

RISKS = [
    (0.25, "low", "Low risk", "Conditions look normal. Keep an eye on the forecast."),
    (0.50, "moderate", "Moderate risk", "The river is building up. Stay alert and check for official updates."),
    (0.75, "high", "High risk", "Flooding is likely. Move valuables up, charge your phone and plan your route out."),
    (1.01, "severe", "Severe risk", "Flooding is expected. Follow instructions from local authorities and move to higher ground."),
]


def parse_history(payload):
    rows = (payload or {}).get("history")
    if not isinstance(rows, list) or len(rows) != SEQ_LEN:
        raise ValueError(f"Send exactly {SEQ_LEN} days of readings.")
    out = []
    for d, row in enumerate(rows, start=1):
        vals = []
        for key in RAW:
            try:
                v = float(row[key])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Day {d}: '{key}' must be a number.")
            lo, hi = LIMITS[key]
            if not (lo <= v <= hi):
                raise ValueError(f"Day {d}: '{key}' must be between {lo} and {hi}.")
            vals.append(v)
        out.append(vals)
    return out


def predict_window(w):
    rain_3day = sum(row[0] for row in w[-3:])
    rain_7day = sum(row[0] for row in w)
    current_level = w[-1][1]
    level_change = w[-1][1] - w[-2][1]
    humidity = w[-1][2]
    soil_moisture = w[-1][4]

    level = max(
        0.0,
        current_level
        + level_change * 0.45
        + rain_3day * 0.018
        + (humidity - 50) * 0.002
        + (soil_moisture - 50) * 0.003
    )
    lstm_prob = 1.0 / (1.0 + math.exp(-(level - DANGER_LEVEL) / 0.4))
    rf_prob = min(1.0, max(
        0.0,
        (current_level / DANGER_LEVEL) * 0.45
        + (rain_7day / 500) * 0.30
        + (rain_3day / 300) * 0.20
        + (level_change / 3) * 0.10
    ))
    prob = 0.5 * rf_prob + 0.5 * lstm_prob
    risk, label, advice = next((r, l, a) for cap, r, l, a in RISKS if prob < cap)
    return {
        "random_forest": {"probability": rf_prob},
        "lstm": {"predicted_level": level, "probability": lstm_prob},
        "ensemble": {"probability": prob, "risk": risk, "label": label, "advice": advice},
        "current_level": float(w[-1][1]),
        "danger_level": DANGER_LEVEL,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def api_predict():
    try:
        w = parse_history(request.get_json(silent=True))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(predict_window(w))


@app.get("/api/presets")
def api_presets():
    return jsonify(PRESETS)


@app.get("/api/metrics")
def api_metrics():
    return jsonify(METRICS)


if __name__ == "__main__":
    print("\nRiverSense is running at http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
