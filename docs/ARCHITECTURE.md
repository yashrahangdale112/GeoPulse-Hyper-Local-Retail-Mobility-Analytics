# GeoPulse Architecture & Technical Documentation

## 1. System Overview
**GeoPulse: Hyper-Local Retail Mobility Analytics** is a modular Python data analytics and machine learning pipeline designed to transform raw urban taxi mobility logs into zone-level retail opportunity intelligence, hourly demand forecasts, and an interactive decision-support dashboard.

```
[Raw Mobility Trips] ──► [Clean & Validate (src/geopulse.py)] ──► [data_quality_audit.csv]
         │                                │
         │                                ▼
         │                     [Aggregate Hourly (date × hour × zone)]
         │                                │
         ▼                                ▼
  [dim_zone.csv] ────────────► [Retail Opportunity Scoring]
                                          │
                    ┌─────────────────────┴─────────────────────┐
                    ▼                                           ▼
     [ML Pipeline (src/modeling.py)]               [Visualization & BI]
     • Ridge / RF / GBR Forecasting                • Matplotlib Charts (src/eda_charts.py)
     • K-Means Zone Segmentation                   • Streamlit + Plotly (app.py)
                                                   • Executive PPTX (src/generate_ppt.py)
```

## 2. Module Responsibilities

| Module | Responsibility | Key Outputs |
|---|---|---|
| `src/data_generator.py` | Generates 30 days of realistic NYC taxi mobility trips across 25 retail/transit zones with ~4% injected anomalies. | `data/raw/raw_mobility_trips.csv`, `data/processed/dim_zone.csv` |
| `src/geopulse.py` | Enforces schema & business-rule validation, builds the audit log, aggregates hourly metrics (`pickups`, `dropoffs`, `net_inflow`), and computes composite Retail Opportunity Scores (0–100). | `data/processed/mobility_hourly.csv`, `data/processed/data_quality_audit.csv`, `data/processed/retail_opportunity_scores.csv` |
| `src/modeling.py` | Engineers cyclical & lag features, trains & evaluates Ridge, Random Forest, and Gradient Boosting regressors on a chronological split, and clusters zones via K-Means. | `reports/model_evaluation.json`, `reports/model_evaluation.md`, `data/processed/forecast_predictions.csv`, `data/processed/zone_segments.csv` |
| `src/eda_charts.py` | Produces 5 publication-grade static charts for reports and slides. | `assets/charts/*.png` |
| `src/generate_ppt.py` | Programmatically builds the executive internship presentation deck. | `docs/GeoPulse_Presentation.pptx` |
| `app.py` | Interactive Streamlit + Plotly dashboard with borough/day/hour filters, spatial map, forecast explorer, and audit view. | Live web dashboard (`streamlit run app.py`) |

## 3. Data Validation Rules
Every raw trip record is evaluated against six deterministic rules in priority order:
1. `missing_or_invalid_timestamp`: Null or unparseable pickup/dropoff timestamps.
2. `non_positive_duration`: Drop-off timestamp earlier than or equal to pickup timestamp.
3. `non_positive_fare`: Null or `<= $0.00` fare amount.
4. `invalid_trip_distance`: Null, `<= 0` miles, or `> 100` miles (extreme outlier).
5. `invalid_passenger_count`: Null or `<= 0` passengers.
6. `unmapped_zone_id`: Pickup or drop-off zone ID not present in `dim_zone.csv`.

## 4. Retail Opportunity Score Formula
Each zone is scored from **0 to 100** using min-max normalized components:
- **45%** Total Drop-Off Volume (30-day activity scale)
- **25%** Core Retail Window Share (11:00–21:00 drop-off concentration)
- **15%** Weekend Retail Lift Ratio (weekend vs. weekday hourly average)
- **15%** Net Inflow Strength (`dropoffs - pickups`, capturing destination attraction)
