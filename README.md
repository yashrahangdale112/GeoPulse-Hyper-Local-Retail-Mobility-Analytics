# GeoPulse: Hyper-Local Retail Mobility Analytics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC.svg)](tests/test_geopulse.py)
https://geopulse-hyper-local-retail-mobility-analytics-ajhpxrfs7wzzwwt.streamlit.app/

**Internship Project — Infotact Solutions (Data Associate L1. Intern)**  
**Author:** Yash Rahangdale (`yashrahangdale112@gmail.com`) |
---

## Business Question
> *Which NYC zones and hours show the highest hyper-local taxi drop-off activity, and where should a retailer deploy direct footfall measurement sensors next?*

> **Analytical Guardrail:** Taxi drop-offs measure urban mobility activity — **not** direct store footfall, unique shoppers, or POS sales. GeoPulse serves as a directional pre-screening index to prioritize physical footfall audits.

---

## Project Deliverables & Repository Structure

```text
GeoPulse-Hyper-Local-Retail-Mobility-Analytics/
├── app.py                              # Interactive Streamlit + Plotly dashboard
├── requirements.txt                    # Python dependencies
├── .gitignore
├── README.md                           # Project overview & quickstart
├── src/
│   ├── __init__.py
│   ├── data_generator.py               # Synthetic NYC mobility generator (30d, 25 zones, ~4% anomalies)
│   ├── geopulse.py                     # Cleaning, validation, audit, hourly aggregation & scoring
│   ├── modeling.py                     # Hourly demand forecasting (Ridge/RF/GBR) & K-Means clustering
│   ├── eda_charts.py                   # Publication-ready Matplotlib charts
│   └── generate_ppt.py                 # Programmatic executive PPTX builder
├── tests/
│   └── test_geopulse.py                # Automated pytest suite
├── data/
│   ├── raw/
│   │   └── raw_mobility_trips.csv      # Raw simulated trip logs
│   └── processed/
│       ├── dim_zone.csv                # 25 NYC retail/mobility zones with coordinates & profiles
│       ├── mobility_hourly.csv         # Aggregated date × hour × zone_id metrics
│       ├── data_quality_audit.csv      # Retained vs. excluded record audit by rule
│       ├── retail_opportunity_scores.csv
│       ├── zone_segments.csv           # K-Means retail archetypes + opportunity scores
│       └── forecast_predictions.csv    # Chronological test-set hourly predictions
├── reports/
│   ├── model_evaluation.json           # Machine-readable forecasting & clustering metrics
│   └── model_evaluation.md             # Formatted model evaluation summary
├── docs/
│   ├── ARCHITECTURE.md                 # System architecture, validation rules, scoring formula
│   ├── PROJECT_REPORT.md               # Full internship analytical report
│   └── GeoPulse_Presentation.pptx      # Executive slide deck (PowerPoint)
└── assets/
    └── charts/                         # Generated EDA & model verification PNGs
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline
```bash
python -m src.data_generator
python -m src.geopulse
python -m src.modeling
python -m src.eda_charts
python -m src.generate_ppt
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

---

## Key Capabilities
1. **Auditable Data Quality Pipeline:** Validates every trip against 6 deterministic rules (timestamps, duration, fare, distance, passenger count, zone mapping) and logs exclusions in `data_quality_audit.csv`.
2. **Retail Opportunity Scoring (0–100):** Ranks zones by drop-off volume (45%), core retail window concentration 11:00–21:00 (25%), weekend lift ratio (15%), and net inflow (15%).
3. **ML Demand Forecasting & Zone Segmentation:** Benchmarks Ridge, Random Forest, and Gradient Boosting on a chronological split, and clusters zones into 4 actionable retail archetypes via K-Means.
4. **Interactive Decision Dashboard:** Filter by borough, day type, and hour range; inspect the spatial map, forecast residuals, and data quality audit.
