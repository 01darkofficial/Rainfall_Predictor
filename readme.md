# Rainfall Predictor

A machine learning pipeline that predicts monthly rainfall using historical weather data and a Random Forest model.

---

## Results

| Metric                        | Value                     |
| ----------------------------- | ------------------------- |
| R² Score                      | 0.945                     |
| Mean Absolute Error           | ~31 mm                    |
| Cross-Validation MAE (5-fold) | 0.498 ± 0.077 (log scale) |

The model explains **94.5% of rainfall variance** across all 36 cities.

---

## Features Used

| Feature                  | Description                                            |
| ------------------------ | ------------------------------------------------------ |
| `tavg`, `tmin`, `tmax`   | Monthly average, min, max temperature                  |
| `pres`                   | Atmospheric pressure                                   |
| `prcp_3m`                | 3-month rolling rainfall sum                           |
| `pres_3m`, `tavg_3m`     | 3-month rolling pressure and temperature               |
| `prcp_lag1`, `prcp_lag3` | Rainfall from 1 and 3 months ago                       |
| `pres_lag1`, `tavg_lag1` | Pressure and temperature from previous month           |
| `month`                  | Month number (1–12)                                    |
| `season`                 | Season (Winter / Pre-monsoon / Monsoon / Post-monsoon) |
| `city_code`              | Encoded city identifier                                |

---

## Project Structure

```
rainfall_predictor/
│
├── data/
│   └── maharashtra_weather.csv      # Raw dataset
│
├── main.py                          # Full pipeline
├── requirements.txt
└── README.md
```

---

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/01darkofficial/Rainfall_Predictor.git
cd rainfall-predictor
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Set up your environment file**

```bash
cp .env.example .env
```

Open `.env` and set your dataset path:

```
DATA_PATH=/your/absolute/path/to/data/maharashtra_weather.csv
```

---

## Usage

Run:

```bash
python main.py
```

The pipeline will:

1. Load and clean the data
2. Drop unusable columns (100% missing or >50% missing)
3. Interpolate remaining gaps per city
4. Engineer rolling, lag, and date features
5. Log-transform the rainfall target to handle skew
6. Run 5-fold cross-validation
7. Train a Random Forest model
8. Report MAE and R² on the held-out test set
9. Show feature importance (printed + bar chart)
10. Plot weather trends for Jalgaon, Mumbai, and Pune

---

## Pipeline Overview

```
Raw CSV
   │
   ▼
Load & parse dates
   │
   ▼
Drop empty/sparse columns (wspd, tsun)
   │
   ▼
Interpolate gaps per city (tavg, tmin, tmax, pres)
Fill missing rainfall → 0
   │
   ▼
Feature engineering
  ├── Rolling: 3-month mean/sum (temperature, pressure, rainfall)
  ├── Lag: previous 1 and 3 months
  └── Date: month number + season
   │
   ▼
Log-transform rainfall target (log1p)
   │
   ▼
Train / Test split (80/20, no shuffle — respects time order)
   │
   ▼
5-Fold Cross-Validation → MAE per fold
   │
   ▼
Random Forest (200 trees)
   │
   ▼
Evaluate on test set → MAE (mm) + R²
```

---

## Key Design Decisions

**Why log-transform rainfall?**
Rainfall is heavily right-skewed — most months are dry (median ~25mm) but monsoon peaks reach 1768mm. Training on raw values biases the model toward extreme months. `log1p` compresses the range so all months contribute equally during training. Predictions are converted back with `expm1` for reporting.

**Why no shuffle in train/test split?**
This is time-series data. Shuffling would let the model train on future months to predict past months — data leakage. Keeping chronological order means the test set is always the most recent 20% of data, which is a realistic evaluation of predicting the future.

**Why rolling windows of 3 months, not 7?**
The dataset is monthly. A 3-month window captures the season transition (e.g. dry April → wet June) which is the key signal for monsoon onset. A 7-month window would look back almost a full year and blur the seasonal pattern.

**Why drop `day` and `day_of_week`?**
Every row represents an entire month, not a single day. These features would just be noise.

---

## Tech Stack

- **Python 3.10+**
- **pandas** — data loading, cleaning, feature engineering
- **NumPy** — log transformation
- **scikit-learn** — Random Forest, cross-validation, metrics
- **Matplotlib** — visualisation

---

## Possible Improvements

- Try XGBoost or Gradient Boosting for better handling of monsoon extremes
- Add per-city error breakdown to identify which cities are hardest to predict
- Build a prediction function for future months given current conditions
- Use `TimeSeriesSplit` from scikit-learn for more rigorous CV on sequential data

---

## Author

Made by Wizard as a beginner ML project to learn data cleaning, feature engineering, and regression modelling on real Indian weather data.
