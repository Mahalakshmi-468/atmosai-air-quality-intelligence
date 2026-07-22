"""
Synthetic ground-truth generator for the AtmosAI prototype.

WHY SYNTHETIC DATA:
Live CPCB CAAQMS / Sentinel-5P / IMD feeds require registered API keys and
public internet access that is not available in this build environment.
This generator produces statistically realistic hourly data for a sample
city (6 wards) with the SAME schema the production pipeline would use, so
every downstream module (forecasting, attribution, enforcement,
advisories) runs on real code paths end-to-end. Swapping this file for a
live CPCB/Sentinel-5P/IMD connector is the only change needed to move to
production (see README.md, Section "Going to production").

Ground-truth source-contribution weights are baked in at generation time
so the attribution model's output can be validated against a known answer
-- exactly how source-apportionment models are validated against emission
inventories in the real world.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

WARDS = [
    {"ward_id": "W1", "ward_name": "Whitefield",      "lat": 12.9698, "lon": 77.7500, "profile": "traffic_heavy",      "population": 185000},
    {"ward_id": "W2", "ward_name": "Peenya Industrial","lat": 13.0280, "lon": 77.5200, "profile": "industrial_heavy",  "population": 142000},
    {"ward_id": "W3", "ward_name": "Electronic City",  "lat": 12.8452, "lon": 77.6602, "profile": "construction_heavy","population": 210000},
    {"ward_id": "W4", "ward_name": "Yelahanka",        "lat": 13.1007, "lon": 77.5963, "profile": "mixed",             "population": 165000},
    {"ward_id": "W5", "ward_name": "Jayanagar",        "lat": 12.9308, "lon": 77.5838, "profile": "residential_low",   "population": 98000},
    {"ward_id": "W6", "ward_name": "Bommanahalli",     "lat": 12.9077, "lon": 77.6228, "profile": "biomass_prone",     "population": 176000},
]

PROFILE_BASE = {
    "traffic_heavy":       dict(base=95,  traffic=0.85, construction=0.10, industrial=0.05, biomass=0.00),
    "industrial_heavy":    dict(base=110, traffic=0.15, construction=0.10, industrial=0.70, biomass=0.05),
    "construction_heavy":  dict(base=105, traffic=0.20, construction=0.65, industrial=0.10, biomass=0.05),
    "mixed":               dict(base=80,  traffic=0.35, construction=0.30, industrial=0.20, biomass=0.15),
    "residential_low":     dict(base=55,  traffic=0.40, construction=0.20, industrial=0.10, biomass=0.30),
    "biomass_prone":       dict(base=90,  traffic=0.20, construction=0.15, industrial=0.10, biomass=0.55),
}

N_DAYS = 45
START = datetime(2026, 6, 1)
HOURS = N_DAYS * 24

def gen_ward_series(ward):
    profile = PROFILE_BASE[ward["profile"]]
    rows = []
    for h in range(HOURS):
        ts = START + timedelta(hours=h)
        hour_of_day = ts.hour
        day_of_week = ts.weekday()

        # Diurnal pattern: morning/evening traffic peaks, night biomass burning peak
        traffic_index = 0.3 + 0.5 * np.exp(-((hour_of_day - 9) ** 2) / 8) \
                             + 0.5 * np.exp(-((hour_of_day - 19) ** 2) / 8)
        traffic_index = min(1.0, traffic_index) * (0.6 if day_of_week >= 5 else 1.0)

        construction_flag = 1 if (7 <= hour_of_day <= 18 and day_of_week < 6) else 0
        industrial_flag = 1 if (6 <= hour_of_day <= 22) else 0
        biomass_flag = 1 if (hour_of_day >= 19 or hour_of_day <= 5) else 0

        # weather
        wind_speed = max(0.5, np.random.normal(8, 3))
        wind_dir = np.random.uniform(0, 360)
        temperature = 22 + 8 * np.sin((hour_of_day - 6) / 24 * 2 * np.pi) + np.random.normal(0, 1)
        humidity = min(95, max(20, 60 + np.random.normal(0, 10)))
        boundary_layer_height = max(150, 900 - 500 * traffic_index + np.random.normal(0, 60))  # lower at night -> traps pollution

        # source contributions (ground truth, used only to VALIDATE attribution model)
        contrib_traffic = profile["traffic"] * traffic_index
        contrib_construction = profile["construction"] * construction_flag
        contrib_industrial = profile["industrial"] * industrial_flag * 0.8
        contrib_biomass = profile["biomass"] * biomass_flag

        total_contrib = contrib_traffic + contrib_construction + contrib_industrial + contrib_biomass + 1e-6
        w_traffic = contrib_traffic / total_contrib
        w_construction = contrib_construction / total_contrib
        w_industrial = contrib_industrial / total_contrib
        w_biomass = contrib_biomass / total_contrib

        dispersion_factor = 300 / boundary_layer_height  # poor dispersion -> higher AQI
        pm25 = profile["base"] * (0.5 + total_contrib) * dispersion_factor + np.random.normal(0, 6)
        pm25 = max(8, pm25)

        pm10 = pm25 * np.random.uniform(1.4, 1.9)
        no2 = 15 + 40 * traffic_index + np.random.normal(0, 4)
        so2 = 5 + 20 * contrib_industrial + np.random.normal(0, 2)

        rows.append({
            "timestamp": ts.isoformat(),
            "ward_id": ward["ward_id"],
            "ward_name": ward["ward_name"],
            "lat": ward["lat"], "lon": ward["lon"],
            "population": ward["population"],
            "pm25": round(pm25, 1),
            "pm10": round(max(pm10, pm25), 1),
            "no2": round(max(no2, 0), 1),
            "so2": round(max(so2, 0), 1),
            "temperature": round(temperature, 1),
            "humidity": round(humidity, 1),
            "wind_speed": round(wind_speed, 1),
            "wind_dir": round(wind_dir, 1),
            "boundary_layer_height": round(boundary_layer_height, 1),
            "traffic_index": round(traffic_index, 3),
            "construction_flag": construction_flag,
            "industrial_flag": industrial_flag,
            "biomass_flag": biomass_flag,
            # ground truth, kept ONLY for evaluating the attribution model
            "true_source_traffic": round(w_traffic, 3),
            "true_source_construction": round(w_construction, 3),
            "true_source_industrial": round(w_industrial, 3),
            "true_source_biomass": round(w_biomass, 3),
        })
    return rows

def main():
    all_rows = []
    for ward in WARDS:
        all_rows.extend(gen_ward_series(ward))
    df = pd.DataFrame(all_rows)
    df.to_csv("/home/claude/atmosai/data/synthetic_caaqms_data.csv", index=False)
    print(f"Generated {len(df)} rows across {len(WARDS)} wards -> data/synthetic_caaqms_data.csv")
    print(df.groupby('ward_name')['pm25'].mean().round(1))

if __name__ == "__main__":
    main()
