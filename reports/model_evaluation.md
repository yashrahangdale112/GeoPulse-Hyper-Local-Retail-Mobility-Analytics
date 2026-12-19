# GeoPulse Model Evaluation Results

## 1. Hourly Drop-Off Demand Forecasting
- **Chronological Split Date:** `2026-10-24`
- **Best Performing Model:** `RandomForest`

| Model | MAE (trips/hr) | RMSE (trips/hr) | R² Score | Train Rows | Test Rows |
|---|---:|---:|---:|---:|---:|
| Ridge_Baseline | 2.206 | 2.838 | 0.5945 | 12,992 | 4,142 |
| RandomForest | 2.051 | 2.673 | 0.6402 | 12,992 | 4,142 |
| GradientBoosting | 2.060 | 2.680 | 0.6383 | 12,992 | 4,142 |

## 2. Hyper-Local Zone Segmentation (K-Means)
- **Clusters (`k`):** 4
- **Silhouette Score:** `0.3692`

| Archetype | Zones | Avg Drop-Offs | Avg Opportunity Score |
|---|---:|---:|---:|
| Flagship Commercial Core | 4 | 5,692 | 88.4 |
| High-Density Lifestyle & Dining Hub | 11 | 5,400 | 59.3 |
| Balanced Neighborhood Retail | 3 | 5,181 | 44.9 |
| Emerging / Transit-Peripheral Zone | 7 | 2,715 | 36.1 |
