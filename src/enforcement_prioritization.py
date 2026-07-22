"""
Enforcement Intelligence & Prioritisation Agent.

Combines forecast severity, source attribution confidence, population
exposure and a synthetic prior-violation count into a single weighted
priority score, then produces a ranked, evidence-backed worklist for
pollution control inspectors.
"""
import json
import numpy as np
import pandas as pd

np.random.seed(7)

AQI_BREAKPOINTS = [
    (0, 30, "Good"), (30, 60, "Satisfactory"), (60, 90, "Moderate"),
    (90, 120, "Poor"), (120, 250, "Very Poor"), (250, 10_000, "Severe"),
]

def pm25_to_category(pm25):
    for lo, hi, label in AQI_BREAKPOINTS:
        if lo <= pm25 < hi:
            return label
    return "Severe"

def main():
    forecast = pd.DataFrame(json.load(open("/home/claude/atmosai/data/latest_forecast.json")))
    attribution = pd.DataFrame(json.load(open("/home/claude/atmosai/data/latest_attribution.json")))

    df = forecast.merge(attribution, on=["ward_id", "ward_name"])

    # synthetic prior violation history (stand-in for PCB consent/violation registry)
    df["prior_violations_90d"] = np.random.randint(0, 6, size=len(df))

    # normalise components to 0-1
    df["severity_score"] = (df["forecast_pm25_24h"] - df["forecast_pm25_24h"].min()) / \
                            (df["forecast_pm25_24h"].max() - df["forecast_pm25_24h"].min() + 1e-6)
    df["exposure_score"] = (df["population"] - df["population"].min()) / \
                            (df["population"].max() - df["population"].min() + 1e-6)
    df["violation_score"] = df["prior_violations_90d"] / df["prior_violations_90d"].max()

    df["priority_score"] = (
        0.40 * df["severity_score"] +
        0.25 * df["exposure_score"] +
        0.20 * df["confidence"] +
        0.15 * df["violation_score"]
    )

    df["aqi_category"] = df["forecast_pm25_24h"].apply(pm25_to_category)
    df = df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    df["priority_rank"] = df.index + 1

    worklist = []
    for _, row in df.iterrows():
        worklist.append({
            "priority_rank": int(row["priority_rank"]),
            "ward_id": row["ward_id"],
            "ward_name": row["ward_name"],
            "forecast_pm25_24h": row["forecast_pm25_24h"],
            "aqi_category": row["aqi_category"],
            "dominant_source": row["dominant_source"],
            "confidence": row["confidence"],
            "population_exposed": int(row["population"]),
            "prior_violations_90d": int(row["prior_violations_90d"]),
            "priority_score": round(float(row["priority_score"]), 3),
            "recommended_action": {
                "traffic": "Deploy traffic police + PUC checks at key junctions during peak hours",
                "construction": "Inspect active sites for dust-control (water sprinkling, barricading) compliance",
                "industrial": "Audit stack emissions against consent-to-operate limits; check APCD functioning",
                "biomass": "Night patrol for waste/biomass burning; coordinate with solid waste management dept.",
            }[row["dominant_source"]],
        })

    with open("/home/claude/atmosai/data/enforcement_worklist.json", "w") as f:
        json.dump(worklist, f, indent=2)

    print(json.dumps(worklist, indent=2))
    print("\nSaved -> data/enforcement_worklist.json")
    return worklist

if __name__ == "__main__":
    main()
