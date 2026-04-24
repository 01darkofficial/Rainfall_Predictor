import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from dotenv import load_dotenv

load_dotenv()  # reads .env into environment variables

# -------------------------------------
# Load Dataset
# -------------------------------------

def load_weather_data(file_path):
    df = pd.read_csv(
        file_path,
        na_values=["", " ", "NA", "null"]
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


# -------------------------------------
# Clean Data For One City
# -------------------------------------

def clean_city_data(df, city_name):
    df = df[df["city"] == city_name].copy()
    df = df.sort_values("date")

    cols_to_interp = ["pres", "wspd", "tavg", "tmin", "tmax", "tsun"]
    existing_cols = [col for col in cols_to_interp if col in df.columns]
    df[existing_cols] = df[existing_cols].interpolate()

    important_cols = ["tavg", "tmin", "tmax", "prcp", "wspd", "pres", "tsun"]
    existing_important = [col for col in important_cols if col in df.columns]

    print("\nRows BEFORE dropna:", len(df))
    df = df.dropna(subset=existing_important, how="all")
    df = df.dropna()
    print("Rows AFTER dropna:", len(df))

    if "prcp" in df.columns:
        df["prcp"] = df["prcp"].fillna(0)

    before_cols = set(df.columns)
    df = df.dropna(axis=1, how="all")
    removed = before_cols - set(df.columns)
    print("Removed columns:", removed)

    df = df.set_index("date")
    return df


# -------------------------------------
# Clean All Cities (keeps city column)
# -------------------------------------

def clean_all_cities(df):
    df = df.sort_values(["city", "date"]).copy()

    protected_cols = {"date", "city"}

    # Drop columns that are 100% NaN (e.g. wspd)
    empty_cols = [
        col for col in df.columns
        if col not in protected_cols and df[col].isna().all()
    ]
    df = df.drop(columns=empty_cols)
    if empty_cols:
        print("Dropped fully-empty columns:", empty_cols)

    # Drop columns where more than 50% of values are missing (e.g. tsun)
    sparse_cols = [
        col for col in df.columns
        if col not in protected_cols
        and pd.api.types.is_numeric_dtype(df[col])
        and df[col].isna().mean() > 0.5
    ]
    df = df.drop(columns=sparse_cols)
    if sparse_cols:
        print("Dropped sparse columns (>50% NaN):", sparse_cols)

    # Interpolate remaining numeric weather columns per city
    cols_to_interp = ["pres", "tavg", "tmin", "tmax"]
    existing_interp = [col for col in cols_to_interp if col in df.columns]
    df[existing_interp] = df.groupby("city")[existing_interp].transform(
        lambda x: x.interpolate()
    )

    # Fill missing rainfall with 0
    if "prcp" in df.columns:
        df["prcp"] = df["prcp"].fillna(0)

    # Drop rows missing ANY core value
    core_cols = ["tavg", "tmin", "tmax", "prcp", "pres"]
    existing_core = [col for col in core_cols if col in df.columns]
    df = df.dropna(subset=existing_core)

    df = df.set_index("date")

    print("\nRemaining columns:", df.columns.tolist())
    print("\nRows per city AFTER cleaning:")
    print(df["city"].value_counts())
    print("Total rows after cleaning:", len(df))

    return df


# -------------------------------------
# Add Rolling Features
# -------------------------------------

def add_rolling_features(df):
    df = df.reset_index()
    df = df.sort_values(["city", "date"])

    df["tavg_3m"] = df.groupby("city")["tavg"].transform(
        lambda x: x.rolling(3).mean()
    )
    df["prcp_3m"] = df.groupby("city")["prcp"].transform(
        lambda x: x.rolling(3).sum()
    )
    df["pres_3m"] = df.groupby("city")["pres"].transform(
        lambda x: x.rolling(3).mean()
    )

    df = df.set_index("date")
    return df


# -------------------------------------
# Lag Features
# -------------------------------------

def add_lag_features(df):
    df = df.reset_index()
    df = df.sort_values(["city", "date"])

    # Lag 1 = previous month, lag 3 = 3 months ago (meaningful for monthly data)
    df["prcp_lag1"] = df.groupby("city")["prcp"].shift(1)
    df["prcp_lag3"] = df.groupby("city")["prcp"].shift(3)
    df["tavg_lag1"] = df.groupby("city")["tavg"].shift(1)
    df["pres_lag1"] = df.groupby("city")["pres"].shift(1)

    df = df.set_index("date")
    return df


def encode_city(df):
    df["city_code"] = df["city"].astype("category").cat.codes
    return df


# -------------------------------------
# Date Features — monthly granularity only
# -------------------------------------

def add_date_features(df):
    # day and day_of_week are meaningless for monthly data
    df["month"] = df.index.month

    # Season is more informative than raw month for monsoon prediction
    df["season"] = df["month"].map({
        12: 0, 1: 0, 2: 0,   # Winter
        3: 1, 4: 1, 5: 1,    # Pre-monsoon / Summer
        6: 2, 7: 2, 8: 2,    # Monsoon
        9: 3, 10: 3, 11: 3   # Post-monsoon
    })

    return df


# -------------------------------------
# Log-transform target to handle skew
# -------------------------------------

def log_transform_target(df):
    # prcp ranges 0–1768mm with median ~24mm — heavily right-skewed
    # log1p(x) = log(x+1) handles zeros safely
    df["prcp_log"] = np.log1p(df["prcp"])
    return df


# -------------------------------------
# Basic Weather Plot (single city, date-indexed)
# -------------------------------------

def plot_basic_weather(df, city_name):
    fig, ax = plt.subplots(3, 1, figsize=(12, 14))

    for axis in ax:
        axis.grid()

    ax[0].plot(df.index, df["tavg"], label="Avg Temp")
    ax[0].plot(df.index, df["tmin"], label="Min Temp")
    ax[0].plot(df.index, df["tmax"], label="Max Temp")
    ax[0].set_title(f"Temperature Trends — {city_name}")
    ax[0].legend()

    ax[1].plot(df.index, df["prcp"])
    ax[1].set_title("Rainfall (mm)")

    ax[2].plot(df.index, df["pres"])
    ax[2].set_title("Atmospheric Pressure")

    plt.tight_layout()
    plt.show()


# -------------------------------------
# City Weather Plot (multi-city df)
# -------------------------------------

def plot_city_weather(df, city_name):
    city_df = df[df["city"] == city_name]

    if city_df.empty:
        print(f"No data found for city: {city_name}")
        return

    fig, ax = plt.subplots(3, 1, figsize=(12, 14))

    for axis in ax:
        axis.grid()

    ax[0].plot(city_df.index, city_df["tavg"])
    ax[0].set_title(f"Temperature — {city_name}")

    ax[1].plot(city_df.index, city_df["prcp"])
    ax[1].set_title("Rainfall (mm)")

    ax[2].plot(city_df.index, city_df["pres"])
    ax[2].set_title("Pressure (hPa)")

    plt.tight_layout()
    plt.show()


# -------------------------------------
# Rolling Trend Plot
# -------------------------------------

def plot_rolling_weather(df, city_name):
    fig, ax = plt.subplots(3, 1, figsize=(12, 14))

    for axis in ax:
        axis.grid()

    ax[0].plot(df.index, df["tavg_3m"], label="Avg Temp 3-month", linestyle="--")
    ax[0].set_title(f"3-Month Avg Temperature — {city_name}")

    ax[1].plot(df.index, df["prcp_3m"], linestyle="--")
    ax[1].set_title("3-Month Rainfall Sum")

    ax[2].plot(df.index, df["pres_3m"], linestyle="--")
    ax[2].set_title("3-Month Pressure Avg")

    plt.tight_layout()
    plt.show()


# -------------------------------------
# Monthly Rainfall Plot
# -------------------------------------

def plot_monthly_rainfall(df):
    month_series = df["month"] if "month" in df.columns else df.index.month
    monthly_avg = df.groupby(month_series)["prcp"].mean()

    plt.figure(figsize=(10, 5))
    plt.plot(monthly_avg.index, monthly_avg.values, marker="o")
    plt.title("Average Monthly Rainfall Across All Cities")
    plt.xlabel("Month")
    plt.ylabel("Rainfall (mm)")
    plt.xticks(
        range(1, 13),
        ["Jan","Feb","Mar","Apr","May","Jun",
         "Jul","Aug","Sep","Oct","Nov","Dec"]
    )
    plt.grid()
    plt.tight_layout()
    plt.show()


# -------------------------------------
# Prepare Model Data
# -------------------------------------

def prepare_model_data(df, use_log_target=True):
    desired_features = [
        "city_code",
        "tavg", "tmin", "tmax", "pres",
        "tavg_3m", "prcp_3m", "pres_3m",
        "prcp_lag1", "prcp_lag3", "tavg_lag1", "pres_lag1",
        "month", "season"
    ]

    features = [col for col in desired_features if col in df.columns]

    # Use log-transformed target if available — reduces skew impact
    target = "prcp_log" if use_log_target and "prcp_log" in df.columns else "prcp"

    X = df[features]
    y = df[target]

    return X, y


# -------------------------------------
# Train Model
# -------------------------------------

def train_model(X, y):
    model = RandomForestRegressor(
        n_estimators=200,       # more trees = more stable
        max_features="sqrt",    # standard best practice
        min_samples_leaf=3,     # avoids overfitting on small dataset
        random_state=42
    )
    model.fit(X, y)
    print("Model trained successfully.")
    return model


# -------------------------------------
# Evaluate Model (handles log target)
# -------------------------------------

def evaluate_model(model, X, y, use_log_target=True):
    predictions = model.predict(X)

    if use_log_target:
        # Convert back to mm for interpretable MAE
        y_actual = np.expm1(y)
        preds_actual = np.expm1(predictions)
    else:
        y_actual = y
        preds_actual = predictions

    mae = mean_absolute_error(y_actual, preds_actual)
    r2 = r2_score(y_actual, preds_actual)

    print(f"Mean Absolute Error : {mae:.2f} mm")
    print(f"R² Score            : {r2:.4f}")

    return mae, r2


# -------------------------------------
# Cross Validation
# -------------------------------------

def cross_validate_model(X, y, use_log_target=True):
    model = RandomForestRegressor(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        random_state=42
    )

    # Negative MAE is sklearn convention; flip sign for readability
    scores = cross_val_score(
        model, X, y,
        cv=5,
        scoring="neg_mean_absolute_error"
    )
    mae_scores = -scores

    if use_log_target:
        # Rough back-conversion: expm1 of mean log-MAE gives approximate mm scale
        print("\n5-Fold Cross-Validation MAE (log scale):")
    else:
        print("\n5-Fold Cross-Validation MAE (mm):")

    for i, score in enumerate(mae_scores, 1):
        print(f"  Fold {i}: {score:.4f}")

    print(f"  Mean : {mae_scores.mean():.4f}")
    print(f"  Std  : {mae_scores.std():.4f}")

    return mae_scores


# -------------------------------------
# Feature Importance
# -------------------------------------

def show_feature_importance(model, X):
    importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    print("\nFeature Importance:")
    print(importance.to_string())

    # Bar chart
    plt.figure(figsize=(10, 5))
    importance.plot(kind="bar")
    plt.title("Feature Importance")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.show()


# -------------------------------------
# Main Pipeline
# -------------------------------------

def main():
    file_path = os.getenv("DATA_PATH", "data/maharashtra_weather.csv")

    USE_LOG_TARGET = True   # toggle to compare log vs raw

    # Load
    df = load_weather_data(file_path)
    print("\nCities BEFORE cleaning:")
    print(df["city"].unique())

    # Clean
    df = clean_all_cities(df)
    df = encode_city(df)

    # Feature engineering
    df = add_rolling_features(df)
    df = add_date_features(df)
    df = add_lag_features(df)

    # Log-transform rainfall target
    df = log_transform_target(df)

    # Drop NaNs introduced by rolling/lag
    df = df.dropna()

    # Save processed dataset
    df.to_csv("processed_weather_all_cities.csv")

    print("\nRainfall distribution (mm):")
    print(df["prcp"].describe().round(2))

    print("\nLog-rainfall distribution:")
    print(df["prcp_log"].describe().round(4))

    # Prepare & split
    X, y = prepare_model_data(df, use_log_target=USE_LOG_TARGET)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Cross-validate before final train
    cross_validate_model(X, y, use_log_target=USE_LOG_TARGET)

    # Train on full train split
    model = train_model(X_train, y_train)
    show_feature_importance(model, X_train)

    # Evaluate on held-out test set
    print("\n--- Test Set Performance ---")
    evaluate_model(model, X_test, y_test, use_log_target=USE_LOG_TARGET)

    print("\nCities available:")
    print(df["city"].unique())

    print("\nRows for Jalgaon:")
    print(len(df[df["city"] == "Jalgaon"]))

    # Visualize
    for city in ["Jalgaon", "Mumbai", "Pune"]:
        plot_city_weather(df, city)

    plot_monthly_rainfall(df)


if __name__ == "__main__":
    main()