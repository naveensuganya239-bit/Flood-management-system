# RiverSense: Flood Prediction System (Random Forest + LSTM)

Flask backend + web frontend. Give it 7 days of rain, river level, humidity, temperature and soil moisture; it forecasts tomorrow's flood risk.

## Run it

Use Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

The first run trains both models automatically (about a minute). After that it starts instantly.
To retrain manually: `python train.py`

## Project structure

```
app.py              Flask API + serves the page
train.py            data generation, Random Forest, LSTM, evaluation, demo scenarios
templates/index.html
static/style.css
static/app.js       UI, charts, API calls
models/             saved models + metrics (created by training)
data/flood_data.csv training data (created by training, or put your own here)
```

## How it works

| Part | Role |
|---|---|
| Random Forest | Classifier. Features: rain today, 3-day and 7-day rain totals, river level, level change, humidity, temperature, soil moisture. Output: flood probability. |
| LSTM | Reads the whole 7-day x 5-feature sequence and forecasts tomorrow's river level (regression). Probability = soft threshold around the danger level. |
| Combined | Average of both probabilities, mapped to Low / Moderate / High / Severe. |

"Flood" means the river level reaches `DANGER_LEVEL` (5.0 m, set at the top of train.py) the next day.
Train/test split is chronological (train on the past, test on the future), which is the honest way to test time-series models.

## Using real data

Delete `data/flood_data.csv` and `models/*`, then put your own `data/flood_data.csv` in place with daily rows in date order and these columns:
`rainfall, river_level, humidity, temperature, soil_moisture`
Change `DANGER_LEVEL` in train.py to your river's danger mark, then run `python train.py`.

## API

- `POST /api/predict` with `{"history": [7 objects with the 5 fields, oldest first]}`
- `GET /api/presets`, `GET /api/metrics`

## Troubleshooting

- `pip install torch` fails or is slow: install the CPU build from https://pytorch.org/get-started/locally/.
- Page loads but charts or fonts are missing: it needs internet for Chart.js and Google Fonts.
- Port 5000 busy: change `port=5000` at the bottom of app.py.
