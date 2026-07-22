"""
AtmosAI end-to-end pipeline orchestrator.

Runs: data generation (stand-in for live CAAQMS/Sentinel/IMD ingestion) ->
forecasting agent -> source attribution agent -> enforcement prioritisation
agent -> citizen advisory agent -> packages everything into a single JSON
bundle consumed by the dashboard (dashboard/data.js).

Usage:
    python3 src/pipeline.py
"""
import json
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS = [
    ("Generating synthetic CAAQMS-style ward data", "data/generate_synthetic_data.py"),
    ("Training hyperlocal forecasting agent", "src/forecast_model.py"),
    ("Training source attribution agent", "src/source_attribution.py"),
    ("Running enforcement prioritisation agent", "src/enforcement_prioritization.py"),
    ("Generating multilingual citizen advisories", "src/citizen_advisory.py"),
]


def run_step(label, script):
    print(f"\n{'='*70}\n>> {label}\n{'='*70}")
    result = subprocess.run([sys.executable, os.path.join(ROOT, script)],
                             capture_output=True, text=True)
    print(result.stdout[-1500:])
    if result.returncode != 0:
        print(result.stderr)
        raise SystemExit(f"Step failed: {script}")


def package_for_dashboard():
    def load(name):
        with open(os.path.join(ROOT, "data", name)) as f:
            return json.load(f)

    bundle = {
        "forecast_metrics": load("forecast_metrics.json"),
        "latest_forecast": load("latest_forecast.json"),
        "attribution_metrics": load("attribution_metrics.json"),
        "latest_attribution": load("latest_attribution.json"),
        "enforcement_worklist": load("enforcement_worklist.json"),
        "citizen_advisories": load("citizen_advisories.json"),
    }
    out_path = os.path.join(ROOT, "dashboard", "data.js")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("window.ATMOSAI_DATA = ")
        json.dump(bundle, f, ensure_ascii=False)
        f.write(";\n")
    print(f"\nDashboard data bundle written -> dashboard/data.js")


def main():
    for label, script in STEPS:
        run_step(label, script)
    package_for_dashboard()
    print("\nPipeline complete. Open dashboard/index.html in a browser to view results.")


if __name__ == "__main__":
    main()
