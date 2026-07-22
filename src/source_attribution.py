"""
Geospatial Pollution Source Attribution Engine.

Trains a multi-output regressor to recover the fractional contribution of
each source category (traffic, construction, industrial, biomass) to the
observed PM2.5 reading, using land-use flags, traffic index and weather as
predictors. Because the synthetic generator embeds ground-truth
contribution weights, we can directly report attribution accuracy (mean
absolute error vs. ground truth) -- the same validation approach used
against real emission inventories in production.
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

DATA_PATH = "/home/claude/atmosai/data/synthetic_caaqms_data.csv"
SOURCES = ["traffic", "construction", "industrial", "biomass"]


def main():
    df = pd.read_csv(DATA_PATH)

    feature_cols = [
        "traffic_index", "construction_flag", "industrial_flag", "biomass_flag",
        "wind_speed", "boundary_layer_height", "pm25", "no2", "so2",
    ]
    target_cols = [f"true_source_{s}" for s in SOURCES]

    X = df[feature_cols]
    y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    pred = np.clip(pred, 0, 1)
    pred = pred / pred.sum(axis=1, keepdims=True)  # renormalise to sum to 1

    mae_per_source = {
        s: round(float(mean_absolute_error(y_test[f"true_source_{s}"], pred[:, i])), 4)
        for i, s in enumerate(SOURCES)
    }
    overall_mae = round(float(np.mean(list(mae_per_source.values()))), 4)
    # confidence proxy: 1 - normalised MAE, reported per source
    confidence_per_source = {s: round(1 - mae_per_source[s] / 0.5, 3) for s in SOURCES}

    metrics = {
        "mae_per_source_vs_ground_truth": mae_per_source,
        "overall_mae": overall_mae,
        "attribution_confidence_by_source": confidence_per_source,
        "n_test": int(len(X_test)),
    }
    print("Attribution model evaluation:", json.dumps(metrics, indent=2))

    # latest attribution snapshot per ward, for the dashboard
    latest = df.sort_values("timestamp").groupby("ward_id").tail(1).copy()
    latest_pred = model.predict(latest[feature_cols])
    latest_pred = np.clip(latest_pred, 0, 1)
    latest_pred = latest_pred / latest_pred.sum(axis=1, keepdims=True)

    rows = []
    for (_, row), p in zip(latest.iterrows(), latest_pred):
        dominant_idx = int(np.argmax(p))
        rows.append({
            "ward_id": row["ward_id"],
            "ward_name": row["ward_name"],
            "attribution": {s: round(float(p[i]), 3) for i, s in enumerate(SOURCES)},
            "dominant_source": SOURCES[dominant_idx],
            "confidence": round(float(p[dominant_idx]), 3),
        })

    with open("/home/claude/atmosai/data/attribution_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open("/home/claude/atmosai/data/latest_attribution.json", "w") as f:
        json.dump(rows, f, indent=2)

    print("\nSaved metrics -> data/attribution_metrics.json")
    print("Saved latest attribution -> data/latest_attribution.json")
    return metrics, rows


if __name__ == "__main__":
    main()
