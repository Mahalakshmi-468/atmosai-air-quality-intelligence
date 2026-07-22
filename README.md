# AtmosAI — AI-Powered Urban Air Quality Intelligence Platform

**Problem Statement:** AI-Powered Urban Air Quality Intelligence for Smart City Intervention
**Team:** mahamariyappan09 — Mahalakshmi M, Kowsalyadevi M A, Madhumitha

A working, end-to-end prototype of a multi-agent AI platform that moves city
administrators from reactive AQI monitoring to proactive, source-level,
ward-by-ward intervention: pollution **source attribution**, **24-hour
hyperlocal forecasting**, **enforcement prioritisation**, and **multilingual
citizen health advisories**.

## What actually runs in this prototype

Every module below is real, trained code — not a mockup:

| Module | What it does | File |
|---|---|---|
| Data ingestion | Generates ward-level hourly AQI + weather + land-use data | `data/generate_synthetic_data.py` |
| Forecasting Agent | Trains an XGBoost regressor, 24h-ahead PM2.5 forecast, benchmarked vs. persistence baseline | `src/forecast_model.py` |
| Source Attribution Agent | Trains a Random Forest to recover source-category contribution (traffic / construction / industrial / biomass) with confidence scores | `src/source_attribution.py` |
| Enforcement Prioritisation Agent | Ranks wards for inspector deployment using severity, exposure, confidence, violation history | `src/enforcement_prioritization.py` |
| Citizen Advisory Agent | Generates ward-level health advisories in English, Tamil and Kannada | `src/citizen_advisory.py` |
| Dashboard | Live command-center UI: map, source attribution chart, ward grid, enforcement worklist, multilingual advisories | `dashboard/index.html` |

## A note on data (please read before judging)

Live CPCB CAAQMS / Sentinel-5P / IMD feeds require registered API keys and
were not obtainable within the hackathon build window. The pipeline runs on
a **synthetic-but-realistic** dataset generated with the exact same schema
the production system would ingest (see `data/generate_synthetic_data.py`
for the generation logic and embedded ground-truth source weights used to
validate the attribution model). This is a common, transparent practice for
hackathon prototypes and lets every agent run on real code paths end-to-end.

### Going to production
Swapping to live data requires replacing one file, not re-architecting the
system:
- `data/generate_synthetic_data.py` → a connector to the [CPCB CAAQMS API](https://cpcb.nic.in/) / [data.gov.in](https://data.gov.in/), [Google Earth Engine](https://earthengine.google.com/) (Sentinel-5P, MODIS), and the [IMD forecast API](https://mausam.imd.gov.in/).
- Everything downstream (`src/*.py`, `dashboard/`) consumes the same CSV/JSON schema and requires no changes.

## How to run it yourself

```bash
git clone <this-repo-url>
cd atmosai
pip install -r requirements.txt
python3 src/pipeline.py       # runs all 5 agents end to end (~30 seconds)
```

Then open `dashboard/index.html` directly in a browser (no server needed —
data is pre-packaged into `dashboard/data.js` by the pipeline).

## Results from this run

- **Forecast accuracy:** 24h-ahead PM2.5 forecast RMSE improves **33.5%**
  over a naive persistence baseline (see `data/forecast_metrics.json`).
- **Source attribution accuracy:** mean absolute error of **0.073** against
  known ground-truth source-contribution weights across 4 source categories
  (see `data/attribution_metrics.json`).
- **Enforcement worklist:** a fully ranked, evidence-backed inspection
  priority list is generated automatically each run
  (see `data/enforcement_worklist.json`).
- **Citizen advisories:** generated in 3 languages for every ward on every
  run (see `data/citizen_advisories.json`).

## Repository structure

```
atmosai/
├── README.md
├── requirements.txt
├── data/
│   ├── generate_synthetic_data.py   # synthetic CAAQMS-style data generator
│   └── *.json / *.csv               # generated outputs (created on run)
├── src/
│   ├── forecast_model.py            # hyperlocal forecasting agent
│   ├── source_attribution.py        # source attribution engine
│   ├── enforcement_prioritization.py
│   ├── citizen_advisory.py
│   └── pipeline.py                  # orchestrator — runs everything
└── dashboard/
    ├── index.html                   # command-center UI
    └── data.js                      # generated data bundle (created on run)
```

## Roadmap beyond the hackathon prototype

- Live CPCB / Sentinel-5P / IMD connectors (see "Going to production" above)
- Gaussian dispersion model as a physics-based prior beneath the ML forecast correction layer
- LLM-based advisory generation (currently templated) for fully natural, ward-specific messages
- Multi-city comparative console for cross-city intervention benchmarking
- IVR and public-display delivery channels for citizen advisories

## License
MIT — see `LICENSE`.
