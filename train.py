"""
Train the two flood models and save everything the web app needs.

  * Random Forest : classifies "will the river cross the danger level tomorrow?"
  * LSTM          : reads the last 7 days of readings and forecasts tomorrow's river level

Run:  python train.py
(app.py also runs this automatically the first time if no models exist.)

Using your own data: put a CSV at data/flood_data.csv with daily rows, in time order, and
these columns: rainfall (mm), river_level (m), humidity (%), temperature (C), soil_moisture (%).
Set DANGER_LEVEL below to your river's real danger mark.
"""
import os
import json

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
DATA_DIR = os.path.join(BASE, "data")
CSV_PATH = os.path.join(DATA_DIR, "flood_data.csv")

DANGER_LEVEL = 5.0          # metres; river at or above this = flood
SEQ_LEN = 7                 # days of history used for each prediction
RAW = ["rainfall", "river_level", "humidity", "temperature", "soil_moisture"]
RF_FEATURES = ["rain_today", "rain_3day", "rain_7day", "river_level",
               "river_change", "humidity", "temperature", "soil_moisture"]


# ----------------------------------------------------------------------------- data
def generate_data(n_days=8000, seed=42):
    """Simulate daily monsoon-style weather and river behaviour."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    season = np.clip(np.sin(2 * np.pi * ((t % 365) - 150) / 365), 0, None)

    rainy = rng.random(n_days) < (0.12 + 0.55 * season)
    amount = rng.gamma(1.3, 9 * (1 + 1.8 * season))
    storm = rng.random(n_days) < (0.01 + 0.03 * season)
    amount = amount * (1 + storm * rng.uniform(2, 4, n_days))
    rain = np.where(rainy, amount, 0.0).clip(0, 200)

    humidity = (50 + 0.4 * np.minimum(rain, 50) + 15 * season + rng.normal(0, 5, n_days)).clip(30, 100)
    temp = (31 - 5 * season - 0.03 * rain + rng.normal(0, 1.5, n_days)).clip(15, 42)

    soil = np.zeros(n_days)
    level = np.zeros(n_days)
    s_state, lvl, prev_rain = 0.0, 1.5, 0.0
    for i in range(n_days):
        s_state = 0.82 * s_state + rain[i]
        soil[i] = min(100.0, 20 + 0.35 * s_state)
        runoff = 0.03 * rain[i] * (0.5 + soil[i] / 100) + 0.015 * prev_rain
        lvl = 1.5 + 0.72 * (lvl - 1.5) + runoff + rng.normal(0, 0.08)
        lvl = min(max(0.5, lvl), 12.0)   # river overflows onto the floodplain above ~12 m
        level[i] = lvl
        prev_rain = rain[i]

    return pd.DataFrame({"rainfall": rain.round(1), "river_level": level.round(2),
                         "humidity": humidity.round(0), "temperature": temp.round(1),
                         "soil_moisture": soil.round(0)})


def load_dataset():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        missing = [c for c in RAW if c not in df.columns]
        if missing:
            raise ValueError(f"{CSV_PATH} is missing columns: {missing}")
        return df[RAW].dropna().reset_index(drop=True), "your CSV"
    os.makedirs(DATA_DIR, exist_ok=True)
    df = generate_data()
    df.to_csv(CSV_PATH, index=False)
    return df, "simulated"


def rf_features(window):
    """window: array (7, 5) in RAW order -> feature vector for the Random Forest."""
    w = np.asarray(window, dtype=float)
    return np.array([w[-1, 0], w[-3:, 0].sum(), w[:, 0].sum(), w[-1, 1],
                     w[-1, 1] - w[-2, 1], w[-1, 2], w[-1, 3], w[-1, 4]])


def make_windows(arr):
    X_raw, X_rf, y_level = [], [], []
    for i in range(SEQ_LEN - 1, len(arr) - 1):
        w = arr[i - SEQ_LEN + 1: i + 1]
        X_raw.append(w)
        X_rf.append(rf_features(w))
        y_level.append(arr[i + 1, 1])
    return np.array(X_raw), np.array(X_rf), np.array(y_level)


def level_to_prob(level):
    """Turn a forecast river level into a flood probability (soft threshold at the danger mark)."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(level) - DANGER_LEVEL) / 0.4))


def safe_auc(y, p):
    try:
        return round(float(roc_auc_score(y, p)), 4)
    except ValueError:
        return None


def clf_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
            "roc_auc": safe_auc(y, prob),
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


class FloodLSTM(nn.Module):
    """Two-layer LSTM regressor that forecasts scaled next-day river level."""

    def __init__(self, n_features):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, 64, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.drop(x)
        x, _ = self.lstm2(x)
        return self.head(x[:, -1, :])


def train_lstm(X_tr, y_tr, epochs=40, batch_size=64, patience=6):
    """Train FloodLSTM with a chronological validation split and early stopping."""
    torch.manual_seed(42)
    val_start = int(len(X_tr) * 0.9)
    has_val = 0 < val_start < len(X_tr)
    X_fit = torch.tensor(X_tr[:val_start] if has_val else X_tr, dtype=torch.float32)
    y_fit = torch.tensor(y_tr[:val_start] if has_val else y_tr, dtype=torch.float32).unsqueeze(1)
    X_val = torch.tensor(X_tr[val_start:], dtype=torch.float32) if has_val else X_fit
    y_val = torch.tensor(y_tr[val_start:], dtype=torch.float32).unsqueeze(1) if has_val else y_fit

    loader = DataLoader(TensorDataset(X_fit, y_fit), batch_size=batch_size, shuffle=True)
    model = FloodLSTM(X_tr.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    history = {"loss": [], "val_loss": []}
    best_val, best_state, wait = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        total, n = 0.0, 0
        for bx, by in loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(bx)
            n += len(bx)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_val), y_val).item())

        history["loss"].append(round(total / max(1, n), 4))
        history["val_loss"].append(round(val_loss, 4))

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ----------------------------------------------------------------------------- training
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df, source = load_dataset()
    arr = df[RAW].to_numpy(dtype=float)
    X_raw, X_rf, y_level = make_windows(arr)
    y_flood = (y_level >= DANGER_LEVEL).astype(int)

    split = int(len(X_raw) * 0.8)          # time-ordered split: train on the past, test on the future
    tr, te = slice(0, split), slice(split, None)
    print(f"Data: {len(df)} days ({source}) | flood days: {y_flood.mean():.1%} | train {split} / test {len(X_raw) - split}")

    # ---- Random Forest
    print("Training Random Forest ...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=3,
                                class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(X_rf[tr], y_flood[tr])
    rf_prob = rf.predict_proba(X_rf[te])[:, 1]
    rf_m = clf_metrics(y_flood[te], rf_prob)
    rf_m["feature_importance"] = {n: round(float(v), 4) for n, v in zip(RF_FEATURES, rf.feature_importances_)}
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.joblib"))

    # ---- LSTM
    print("Training LSTM ...")
    scaler = StandardScaler().fit(arr[: split + SEQ_LEN])
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    lvl_mean, lvl_std = scaler.mean_[1], scaler.scale_[1]

    Xs = scaler.transform(X_raw.reshape(-1, len(RAW))).reshape(X_raw.shape)
    ys = (y_level - lvl_mean) / lvl_std

    model, history = train_lstm(Xs[tr], ys[tr])
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "lstm_model.pt"))

    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(Xs[te], dtype=torch.float32)).numpy().ravel()
    pred_level = pred_scaled * lvl_std + lvl_mean
    lstm_prob = level_to_prob(pred_level)
    lstm_m = clf_metrics(y_flood[te], lstm_prob)
    lstm_m.update({"mae": round(float(mean_absolute_error(y_level[te], pred_level)), 4),
                   "rmse": round(float(np.sqrt(mean_squared_error(y_level[te], pred_level))), 4),
                   "r2": round(float(r2_score(y_level[te], pred_level)), 4),
                   "epochs": len(history["loss"]),
                   "history": history})

    # ---- Ensemble (average of the two probabilities)
    ens_prob = 0.5 * rf_prob + 0.5 * lstm_prob
    ens_m = clf_metrics(y_flood[te], ens_prob)

    metrics = {"dataset": {"days": int(len(df)), "source": source, "flood_rate": round(float(y_flood.mean()), 4),
                           "train": int(split), "test": int(len(X_raw) - split), "danger_level": DANGER_LEVEL},
               "random_forest": rf_m, "lstm": lstm_m, "ensemble": ens_m}
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ---- Demo scenarios for the web UI, picked from the unseen test period
    te_raw = X_raw[te]
    labels = y_flood[te]

    def window_json(w):
        return [{"rainfall": round(float(r[0]), 1), "river_level": round(float(r[1]), 2),
                 "humidity": int(round(r[2])), "temperature": round(float(r[3]), 1),
                 "soil_moisture": int(round(r[4]))} for r in w]

    calm = int(np.argmin(np.abs(ens_prob - 0.04)))
    watch = int(np.argmin(np.abs(ens_prob - 0.5)))
    severe = int(np.argmax(np.where(labels == 1, ens_prob, -1)))
    presets = [
        {"id": "calm", "name": "Calm week", "note": "Dry spell, low river", "history": window_json(te_raw[calm])},
        {"id": "watch", "name": "River rising", "note": "Heavy rain, near the mark", "history": window_json(te_raw[watch])},
        {"id": "severe", "name": "Storm surge", "note": "Extreme rain, river high", "history": window_json(te_raw[severe])},
    ]
    step = max(1, len(te_raw) // 60)
    samples = [window_json(w) for w in te_raw[::step][:60]]
    with open(os.path.join(MODEL_DIR, "presets.json"), "w") as f:
        json.dump({"presets": presets, "samples": samples}, f)

    print(f"Random Forest  : F1 {rf_m['f1']}  recall {rf_m['recall']}  AUC {rf_m['roc_auc']}")
    print(f"LSTM           : MAE {lstm_m['mae']} m  RMSE {lstm_m['rmse']} m  R2 {lstm_m['r2']}  F1 {lstm_m['f1']}")
    print(f"Ensemble       : F1 {ens_m['f1']}  recall {ens_m['recall']}  AUC {ens_m['roc_auc']}")
    print("Done. Models saved in /models")


if __name__ == "__main__":
    main()
