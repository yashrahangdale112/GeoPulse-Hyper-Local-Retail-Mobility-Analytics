# GeoPulse: Hyper-Local Retail Mobility Analytics — Project Report

**Prepared By:** Yash Rahangdale (Data Associate L1. Intern)  
**Organization:** Infotact Solutions  
**Reference No.:** `ITS/DA/1932`  

---

## 1. Executive Summary
**GeoPulse** is an end-to-end Data Analytics and Machine Learning solution designed to answer a core retail site-selection and operations question:
> *Which NYC zones and hours show the highest hyper-local taxi drop-off activity, and where should a retailer deploy direct footfall measurement sensors next?*

Across **121,581 simulated trip records** spanning **30 days** and **25 NYC zones**, the GeoPulse ETL pipeline validated and retained **116,718 clean trips (96.0%)** while quarantining **4,863 anomalous records (4.0%)**. Using a composite **Retail Opportunity Score (0–100)**, **K-Means Zone Segmentation**, and **Hourly Demand Forecasting**, GeoPulse identifies **Union Sq (98.40)**, **Upper East Side South (94.16)**, and **SoHo (88.85)** as Tier-1 priority zones for direct footfall measurement.

> **Important Scope Note:** Taxi drop-off volume is a proxy for urban mobility and arrival intensity—not direct store footfall, unique shoppers, or POS revenue.

---

## 2. Data Engineering & Quality Audit
Raw trip logs (`data/raw/raw_mobility_trips.csv`) were audited against six deterministic validation rules in `src/geopulse.py`.

| Status | Rule / Reason | Record Count | % of Raw |
|---|---|---:|---:|
| **Retained** | Validated clean trips | **116,718** | **96.0%** |
| Excluded | `invalid_trip_distance` (≤ 0 or > 100 mi) | 1,459 | 1.2% |
| Excluded | `non_positive_fare` (≤ \$0.00) | 973 | 0.8% |
| Excluded | `missing_or_invalid_timestamp` | 973 | 0.8% |
| Excluded | `unmapped_zone_id` (not in `dim_zone`) | 972 | 0.8% |
| Excluded | `invalid_passenger_count` (≤ 0) | 486 | 0.4% |
| **Total** | **All Raw Records** | **121,581** | **100.0%** |

Validated trips were aggregated to `date × hour × zone_id` in `data/processed/mobility_hourly.csv`, capturing `pickups`, `dropoffs`, `net_inflow = dropoffs - pickups`, and average trip economics.

---

## 3. Exploratory Data Analysis & Retail Opportunity Scoring
Zones were ranked using a weighted composite score:
- **45%** Total Drop-Off Volume
- **25%** Core Retail Window Share (11:00–21:00)
- **15%** Weekend Lift Ratio (Weekend vs. Weekday hourly average)
- **15%** Net Inflow Strength

### Top 10 Priority Zones
| Rank | Zone Name | Borough | Total Drop-Offs | Retail Window (%) | Weekend Lift | Opportunity Score | Retail Archetype |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | Union Sq | Manhattan | 6,653 | 64.42% | 1.132x | **98.40** | Flagship Commercial Core |
| 2 | Upper East Side South | Manhattan | 6,482 | 63.65% | 1.139x | **94.16** | Flagship Commercial Core |
| 3 | SoHo | Manhattan | 5,877 | 63.38% | 1.179x | **88.85** | Flagship Commercial Core |
| 4 | Astoria | Queens | 3,757 | 64.39% | 1.168x | **72.19** | Flagship Commercial Core |
| 5 | East Village | Manhattan | 5,964 | 59.10% | 1.055x | **70.13** | High-Density Lifestyle & Dining Hub |
| 6 | Penn Station/Madison Sq West | Manhattan | 6,596 | 58.58% | 0.975x | **70.10** | High-Density Lifestyle & Dining Hub |
| 7 | Clinton East | Manhattan | 5,716 | 58.64% | 1.110x | **69.24** | High-Density Lifestyle & Dining Hub |
| 8 | Murray Hill | Manhattan | 5,236 | 59.70% | 1.067x | **64.00** | High-Density Lifestyle & Dining Hub |
| 9 | Greenwich Village South | Manhattan | 5,424 | 58.15% | 1.074x | **59.93** | High-Density Lifestyle & Dining Hub |
| 10 | LaGuardia Airport | Queens | 5,021 | 59.51% | 1.006x | **59.44** | High-Density Lifestyle & Dining Hub |

---

## 4. Machine Learning Evaluation

### 4.1 Hourly Drop-Off Forecasting (Chronological Split: `2026-10-24`)
Models were trained on `12,992` historical zone-hour rows and evaluated on `4,142` future test rows using cyclical time encodings (`sin`/`cos` of hour and day-of-week) and lagged zone baselines (`lag_24h`, `lag_7d`, `rolling_mean_7d`).

| Model | MAE (trips/hr) | RMSE (trips/hr) | R² Score |
|---|---:|---:|---:|
| Ridge Baseline | 2.206 | 2.838 | 0.5945 |
| **Random Forest (Best)** | **2.051** | **2.673** | **0.6402** |
| Gradient Boosting | 2.060 | 2.680 | 0.6383 |

### 4.2 K-Means Zone Segmentation (`k = 4`, Silhouette Score = `0.3692`)
- **Flagship Commercial Core (4 zones):** Avg 5,692 drop-offs | Avg Score 88.4
- **High-Density Lifestyle & Dining Hub (11 zones):** Avg 5,400 drop-offs | Avg Score 59.3
- **Balanced Neighborhood Retail (3 zones):** Avg 5,181 drop-offs | Avg Score 44.9
- **Emerging / Transit-Peripheral Zone (7 zones):** Avg 2,715 drop-offs | Avg Score 36.1

---

## 5. Actionable Recommendations
1. **Tier-1 Footfall Sensor Deployment:** Prioritize **Union Sq**, **Upper East Side South**, and **SoHo** for 14-day pilot camera/Wi-Fi footfall counters to calibrate taxi-to-store conversion rates.
2. **Dynamic Shift Scheduling:** Align weekday store staffing to the **16:00–20:00** peak arrival window, and expand weekend afternoon coverage across **12:00–21:00** in high-lift zones (`SoHo` 1.179x, `Astoria` 1.168x).
3. **Format-to-Archetype Alignment:** Target flagship & high-street apparel in *Flagship Commercial Cores*, while tailoring F&B/experiential retail to *High-Density Lifestyle & Dining Hubs*.
