"""
Hyperlocal Predictive AQI Forecasting Agent.

Trains a gradient-boosted regressor to predict PM2.5 24 hours ahead, per
ward, using lag features + weather + traffic. Benchmarks against a
persistence baseline (naive forecast = value 24h ago), matching the
evaluation criterion in the problem statement ("RMSE vs persistence
baseline").
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

DATA_PATH = "/home/claude/atmosai/data/synthetic_caaqms_data.csv"
HORIZON = 24  # hours ahead


def build_features(df):
    df = df.sort_values(["ward_id", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["dow"] = df["timestamp"].dt.dayofweek

    feats = []
    for ward_id, g in df.groupby("ward_id"):
        g = g.copy().reset_index(drop=True)
        g["pm25_lag_1h"] = g["pm25"].shift(1)
        g["pm25_lag_24h"] = g["pm25"].shift(24)
        g["pm25_lag_48h"] = g["pm25"].shift(48)
        g["pm25_roll_mean_6h"] = g["pm25"].rolling(6).mean()
        g["target_pm25_t+24"] = g["pm25"].shift(-HORIZON)
        # persistence baseline forecast = current value repeated 24h forward
        g["persistence_forecast"] = g["pm25"]
        feats.append(g)
    out = pd.concat(feats, ignore_index=True)
    out = out.dropna(subset=[
        "pm25_lag_1h", "pm25_lag_24h", "pm25_lag_48h",
        "pm25_roll_mean_6h", "target_pm25_t+24"
    ])
    return out


def main():
    df = pd.read_csv(DATA_PATH)
    feat_df = build_features(df)

    feature_cols = [
        "pm25_lag_1h", "pm25_lag_24h", "pm25_lag_48h", "pm25_roll_mean_6h",
        "temperature", "humidity", "wind_speed", "wind_dir",
        "boundary_layer_height", "traffic_index",
        "construction_flag", "industrial_flag", "biomass_flag",
        "hour", "dow",
    ]

    # time-based split: last 20% of the timeline held out per ward
    feat_df = feat_df.sort_values("timestamp")
    split_idx = int(len(feat_df) * 0.8)
    cutoff_ts = feat_df.iloc[split_idx]["timestamp"]
    train = feat_df[feat_df["timestamp"] <= cutoff_ts]
    test = feat_df[feat_df["timestamp"] > cutoff_ts]

    model = XGBRegressor(
        n_estimators=250, max_depth=5, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=42
    )
    model.fit(train[feature_cols], train["target_pm25_t+24"])

    pred = model.predict(test[feature_cols])
    rmse_model = float(np.sqrt(mean_squared_error(test["target_pm25_t+24"], pred)))
    rmse_persistence = float(np.sqrt(mean_squared_error(test["target_pm25_t+24"], test["persistence_forecast"])))
    improvement_pct = round((rmse_persistence - rmse_model) / rmse_persistence * 100, 1)

    metrics = {
        "horizon_hours": HORIZON,
        "rmse_model": round(rmse_model, 2),
        "rmse_persistence_baseline": round(rmse_persistence, 2),
        "improvement_pct_vs_baseline": improvement_pct,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }
    print("Forecast evaluation:", json.dumps(metrics, indent=2))

    # produce latest 24h-ahead forecast per ward for the dashboard
    latest = feat_df.sort_values("timestamp").groupby("ward_id").tail(1)
    latest_pred = model.predict(latest[feature_cols])
    forecast_rows = []
    for (_, row), p in zip(latest.iterrows(), latest_pred):
        forecast_rows.append({
            "ward_id": row["ward_id"],
            "ward_name": row["ward_name"],
            "lat": row["lat"], "lon": row["lon"],
            "current_pm25": round(float(row["pm25"]), 1),
            "forecast_pm25_24h": round(float(p), 1),
            "population": int(row["population"]),
        })

    with open("/home/claude/atmosai/data/forecast_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open("/home/claude/atmosai/data/latest_forecast.json", "w") as f:
        json.dump(forecast_rows, f, indent=2)

    print(f"\nSaved metrics -> data/forecast_metrics.json")
    print(f"Saved latest forecast -> data/latest_forecast.json")
    return metrics, forecast_rows


if __name__ == "__main__":
    main()
