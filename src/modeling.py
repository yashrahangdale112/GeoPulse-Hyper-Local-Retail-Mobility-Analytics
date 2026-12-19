"""Machine Learning pipeline for GeoPulse: Hourly Demand Forecasting & Zone Segmentation."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def prepare_forecast_features(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Create complete zone x date x hour grid with cyclical and lag features."""
    df = hourly_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["zone_id", "date_dt", "hour"]).reset_index(drop=True)

    # Cyclical hour & day encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week_num"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week_num"] / 7.0)
    df["is_weekend_int"] = df["is_weekend"].astype(int)

    # Lagged zone-level dropoffs (same hour 24h ago and 7 days ago)
    df["lag_24h_dropoffs"] = df.groupby(["zone_id", "hour"])["dropoffs"].shift(1)
    df["lag_7d_dropoffs"] = df.groupby(["zone_id", "hour"])["dropoffs"].shift(7)
    df["zone_rolling_mean_7d"] = (
        df.groupby(["zone_id", "hour"])["dropoffs"]
        .transform(lambda s: s.shift(1).rolling(window=7, min_periods=1).mean())
    )

    df = df.dropna(subset=["lag_24h_dropoffs", "zone_rolling_mean_7d"]).copy()
    df["lag_7d_dropoffs"] = df["lag_7d_dropoffs"].fillna(df["zone_rolling_mean_7d"])
    return df


def train_and_evaluate_forecasters(
    hourly_df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Train Ridge, RandomForest, and GradientBoosting on chronological split."""
    feat_df = prepare_forecast_features(hourly_df)
    unique_dates = sorted(feat_df["date"].unique())
    split_idx = max(1, int(len(unique_dates) * 0.75))
    split_date = unique_dates[split_idx]

    train_df = feat_df[feat_df["date"] < split_date].copy()
    test_df = feat_df[feat_df["date"] >= split_date].copy()

    num_cols = [
        "hour",
        "day_of_week_num",
        "is_weekend_int",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "lag_24h_dropoffs",
        "lag_7d_dropoffs",
        "zone_rolling_mean_7d",
    ]
    cat_cols = ["borough", "zone_id"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "Ridge_Baseline": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.06, random_state=42
        ),
    }

    X_train = train_df[num_cols + cat_cols]
    y_train = train_df["dropoffs"]
    X_test = test_df[num_cols + cat_cols]
    y_test = test_df["dropoffs"]

    results = {}
    best_name = None
    best_r2 = -np.inf
    best_preds = None

    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0, None)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        results[name] = {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 4),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        }
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_preds = preds

    test_df["predicted_dropoffs"] = np.round(best_preds, 2)
    test_df["residual"] = np.round(test_df["dropoffs"] - test_df["predicted_dropoffs"], 2)
    test_df["best_model"] = best_name

    pred_cols = [
        "date",
        "hour",
        "zone_id",
        "zone_name",
        "borough",
        "dropoffs",
        "predicted_dropoffs",
        "residual",
        "best_model",
    ]
    return {"split_date": split_date, "best_model": best_name, "models": results}, test_df[pred_cols]


def segment_zones(scores_df: pd.DataFrame, n_clusters: int = 4) -> tuple[pd.DataFrame, float]:
    """Cluster zones into retail mobility archetypes using K-Means."""
    df = scores_df.copy()
    cluster_features = [
        "total_dropoffs",
        "retail_window_share_pct",
        "weekend_lift_ratio",
        "net_inflow_total",
        "avg_fare_usd",
    ]
    X = StandardScaler().fit_transform(df[cluster_features].fillna(0.0))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = km.fit_predict(X)
    sil_score = float(silhouette_score(X, labels))

    df["cluster_id"] = labels

    # Assign human-readable archetype names ranked by cluster mean total_dropoffs & weekend lift
    cluster_summary = (
        df.groupby("cluster_id")[["total_dropoffs", "weekend_lift_ratio"]]
        .mean()
        .sort_values("total_dropoffs", ascending=False)
    )
    archetype_names = [
        "Flagship Commercial Core",
        "High-Density Lifestyle & Dining Hub",
        "Balanced Neighborhood Retail",
        "Emerging / Transit-Peripheral Zone",
    ]
    label_map = {
        cid: archetype_names[idx] if idx < len(archetype_names) else f"Segment {idx + 1}"
        for idx, cid in enumerate(cluster_summary.index)
    }
    df["retail_archetype"] = df["cluster_id"].map(label_map)
    return df, round(sil_score, 4)


def run_modeling_pipeline(project_root: str | Path) -> dict:
    """Execute forecasting + clustering and persist evaluation artifacts."""
    root = Path(project_root)
    proc_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    hourly_df = pd.read_csv(proc_dir / "mobility_hourly.csv")
    scores_df = pd.read_csv(proc_dir / "retail_opportunity_scores.csv")

    forecast_eval, preds_df = train_and_evaluate_forecasters(hourly_df)
    segmented_df, sil_score = segment_zones(scores_df, n_clusters=4)

    preds_df.to_csv(proc_dir / "forecast_predictions.csv", index=False)
    segmented_df.to_csv(proc_dir / "zone_segments.csv", index=False)

    eval_payload = {
        "forecasting": forecast_eval,
        "clustering": {
            "algorithm": "KMeans",
            "n_clusters": 4,
            "silhouette_score": sil_score,
            "zones_clustered": int(len(segmented_df)),
        },
    }

    json_path = reports_dir / "model_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    # Write human-readable Markdown evaluation report
    md_lines = [
        "# GeoPulse Model Evaluation Results",
        "",
        "## 1. Hourly Drop-Off Demand Forecasting",
        f"- **Chronological Split Date:** `{forecast_eval['split_date']}`",
        f"- **Best Performing Model:** `{forecast_eval['best_model']}`",
        "",
        "| Model | MAE (trips/hr) | RMSE (trips/hr) | R² Score | Train Rows | Test Rows |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m_name, metrics in forecast_eval["models"].items():
        md_lines.append(
            f"| {m_name} | {metrics['mae']:.3f} | {metrics['rmse']:.3f} | "
            f"{metrics['r2']:.4f} | {metrics['train_rows']:,} | {metrics['test_rows']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Hyper-Local Zone Segmentation (K-Means)",
            f"- **Clusters (`k`):** 4",
            f"- **Silhouette Score:** `{sil_score:.4f}`",
            "",
            "| Archetype | Zones | Avg Drop-Offs | Avg Opportunity Score |",
            "|---|---:|---:|---:|",
        ]
    )
    arch_summary = (
        segmented_df.groupby("retail_archetype", as_index=False)
        .agg(
            zones=("zone_id", "count"),
            avg_dropoffs=("total_dropoffs", "mean"),
            avg_score=("retail_opportunity_score", "mean"),
        )
        .sort_values("avg_dropoffs", ascending=False)
    )
    for _, row in arch_summary.iterrows():
        md_lines.append(
            f"| {row['retail_archetype']} | {int(row['zones'])} | "
            f"{row['avg_dropoffs']:,.0f} | {row['avg_score']:.1f} |"
        )

    md_path = reports_dir / "model_evaluation.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return eval_payload


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    summary = run_modeling_pipeline(root_dir)
    print(json.dumps(summary, indent=2))
