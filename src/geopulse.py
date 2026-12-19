"""Core ETL, validation, aggregation, and retail opportunity scoring for GeoPulse."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def clean_and_validate(
    raw_df: pd.DataFrame,
    dim_zone: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate raw mobility trips against schema and business rules.

    Returns:
        clean_df: Validated trip records with parsed timestamps and derived duration.
        audit_df: Data quality audit summary with retained/excluded counts by reason.
    """
    df = raw_df.copy()
    total_records = len(df)
    valid_zones = set(dim_zone["zone_id"].astype(int).tolist())

    df["pickup_dt"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    df["dropoff_dt"] = pd.to_datetime(df["dropoff_datetime"], errors="coerce")

    rules = {
        "missing_or_invalid_timestamp": df["pickup_dt"].isna() | df["dropoff_dt"].isna(),
        "non_positive_duration": (df["dropoff_dt"] <= df["pickup_dt"]).fillna(False),
        "non_positive_fare": df["fare_amount_usd"].isna() | (df["fare_amount_usd"] <= 0),
        "invalid_trip_distance": (
            df["trip_distance_miles"].isna()
            | (df["trip_distance_miles"] <= 0)
            | (df["trip_distance_miles"] > 100)
        ),
        "invalid_passenger_count": df["passenger_count"].isna() | (df["passenger_count"] <= 0),
        "unmapped_zone_id": (
            ~df["pu_zone_id"].isin(valid_zones) | ~df["do_zone_id"].isin(valid_zones)
        ),
    }

    # Assign primary exclusion reason (first failing rule in priority order)
    exclusion_reason = pd.Series("retained", index=df.index, dtype="object")
    for reason, mask in rules.items():
        apply_mask = (exclusion_reason == "retained") & mask
        exclusion_reason[apply_mask] = reason

    audit_rows = [
        {
            "status": "retained" if reason == "retained" else "excluded",
            "reason": reason,
            "record_count": int(count),
            "pct_of_raw": round(float(count) / total_records * 100.0, 2) if total_records else 0.0,
        }
        for reason, count in exclusion_reason.value_counts().items()
    ]
    audit_df = pd.DataFrame(audit_rows).sort_values(
        by=["status", "record_count"], ascending=[True, False]
    ).reset_index(drop=True)

    clean_df = df.loc[exclusion_reason == "retained"].copy()
    clean_df["trip_duration_min"] = (
        (clean_df["dropoff_dt"] - clean_df["pickup_dt"]).dt.total_seconds() / 60.0
    ).round(2)
    return clean_df, audit_df


def aggregate_hourly(clean_df: pd.DataFrame, dim_zone: pd.DataFrame) -> pd.DataFrame:
    """Aggregate validated trips to date x hour x zone_id level.

    Computes both pickups and dropoffs per zone-hour, net retail inflow
    (dropoffs - pickups), and average trip economics.
    """
    df = clean_df.copy()
    df["pu_date"] = df["pickup_dt"].dt.date.astype(str)
    df["pu_hour"] = df["pickup_dt"].dt.hour.astype(int)
    df["do_date"] = df["dropoff_dt"].dt.date.astype(str)
    df["do_hour"] = df["dropoff_dt"].dt.hour.astype(int)

    pickups = (
        df.groupby(["pu_date", "pu_hour", "pu_zone_id"], as_index=False)
        .agg(pickups=("trip_id", "count"))
        .rename(columns={"pu_date": "date", "pu_hour": "hour", "pu_zone_id": "zone_id"})
    )

    dropoffs = (
        df.groupby(["do_date", "do_hour", "do_zone_id"], as_index=False)
        .agg(
            dropoffs=("trip_id", "count"),
            avg_fare_usd=("fare_amount_usd", "mean"),
            avg_distance_miles=("trip_distance_miles", "mean"),
            avg_duration_min=("trip_duration_min", "mean"),
            total_passengers_dropped=("passenger_count", "sum"),
        )
        .rename(columns={"do_date": "date", "do_hour": "hour", "do_zone_id": "zone_id"})
    )

    hourly = pd.merge(dropoffs, pickups, on=["date", "hour", "zone_id"], how="outer")
    hourly["pickups"] = hourly["pickups"].fillna(0).astype(int)
    hourly["dropoffs"] = hourly["dropoffs"].fillna(0).astype(int)
    hourly["total_passengers_dropped"] = hourly["total_passengers_dropped"].fillna(0).astype(int)

    for col in ["avg_fare_usd", "avg_distance_miles", "avg_duration_min"]:
        hourly[col] = hourly[col].fillna(0.0).round(2)

    hourly["net_inflow"] = hourly["dropoffs"] - hourly["pickups"]

    dt_series = pd.to_datetime(hourly["date"])
    hourly["day_of_week"] = dt_series.dt.day_name()
    hourly["day_of_week_num"] = dt_series.dt.dayofweek
    hourly["is_weekend"] = dt_series.dt.dayofweek >= 5

    hourly = hourly.merge(
        dim_zone[["zone_id", "zone_name", "borough", "retail_profile"]],
        on="zone_id",
        how="left",
    )
    return hourly.sort_values(["date", "hour", "zone_id"]).reset_index(drop=True)


def _minmax_scale(series: pd.Series) -> pd.Series:
    """Scale a numeric series to [0, 100]."""
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        return pd.Series(50.0, index=series.index)
    return ((series - s_min) / (s_max - s_min) * 100.0).round(2)


def compute_retail_opportunity_scores(
    hourly_df: pd.DataFrame,
    dim_zone: pd.DataFrame,
) -> pd.DataFrame:
    """Score each zone on retail footfall measurement priority (0-100).

    Weighted composite of:
    - 45% Total Drop-off Volume
    - 25% Retail Window Concentration (11:00 - 21:00 drop-offs share)
    - 15% Weekend Retail Lift (weekend avg hourly dropoffs / weekday avg)
    - 15% Positive Net Inflow Strength (net destination attraction)
    """
    df = hourly_df.copy()
    df["is_retail_window"] = df["hour"].between(11, 21)

    zone_stats = df.groupby("zone_id", as_index=False).agg(
        total_dropoffs=("dropoffs", "sum"),
        total_pickups=("pickups", "sum"),
        total_passengers=("total_passengers_dropped", "sum"),
        avg_hourly_dropoffs=("dropoffs", "mean"),
        avg_fare_usd=("avg_fare_usd", "mean"),
        net_inflow_total=("net_inflow", "sum"),
    )

    retail_win = (
        df[df["is_retail_window"]]
        .groupby("zone_id", as_index=False)["dropoffs"]
        .sum()
        .rename(columns={"dropoffs": "retail_window_dropoffs"})
    )

    wknd = (
        df[df["is_weekend"]]
        .groupby("zone_id", as_index=False)["dropoffs"]
        .mean()
        .rename(columns={"dropoffs": "weekend_avg_dropoffs"})
    )
    wkdy = (
        df[~df["is_weekend"]]
        .groupby("zone_id", as_index=False)["dropoffs"]
        .mean()
        .rename(columns={"dropoffs": "weekday_avg_dropoffs"})
    )

    summary = (
        dim_zone.merge(zone_stats, on="zone_id", how="left")
        .merge(retail_win, on="zone_id", how="left")
        .merge(wknd, on="zone_id", how="left")
        .merge(wkdy, on="zone_id", how="left")
    )

    summary["retail_window_share_pct"] = (
        summary["retail_window_dropoffs"] / summary["total_dropoffs"].replace(0, np.nan) * 100.0
    ).fillna(0.0).round(2)
    summary["weekend_lift_ratio"] = (
        summary["weekend_avg_dropoffs"] / summary["weekday_avg_dropoffs"].replace(0, np.nan)
    ).fillna(1.0).round(3)

    s_vol = _minmax_scale(summary["total_dropoffs"])
    s_win = _minmax_scale(summary["retail_window_share_pct"])
    s_wknd = _minmax_scale(summary["weekend_lift_ratio"])
    s_inflow = _minmax_scale(summary["net_inflow_total"])

    summary["retail_opportunity_score"] = (
        0.45 * s_vol + 0.25 * s_win + 0.15 * s_wknd + 0.15 * s_inflow
    ).round(2)

    summary["priority_tier"] = pd.cut(
        summary["retail_opportunity_score"],
        bins=[-1, 40, 65, 101],
        labels=["Tier 3: Monitor", "Tier 2: Secondary Pilot", "Tier 1: Priority Footfall Audit"],
    )

    return summary.sort_values("retail_opportunity_score", ascending=False).reset_index(drop=True)


def run_etl_pipeline(project_root: str | Path) -> dict[str, Path]:
    """Execute full ETL pipeline and persist processed datasets."""
    root = Path(project_root)
    raw_path = root / "data" / "raw" / "raw_mobility_trips.csv"
    dim_path = root / "data" / "processed" / "dim_zone.csv"

    raw_df = pd.read_csv(raw_path)
    dim_zone = pd.read_csv(dim_path)

    clean_df, audit_df = clean_and_validate(raw_df, dim_zone)
    hourly_df = aggregate_hourly(clean_df, dim_zone)
    scores_df = compute_retail_opportunity_scores(hourly_df, dim_zone)

    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    hourly_path = proc_dir / "mobility_hourly.csv"
    audit_path = proc_dir / "data_quality_audit.csv"
    scores_path = proc_dir / "retail_opportunity_scores.csv"

    hourly_df.to_csv(hourly_path, index=False)
    audit_df.to_csv(audit_path, index=False)
    scores_df.to_csv(scores_path, index=False)

    return {
        "mobility_hourly": hourly_path,
        "data_quality_audit": audit_path,
        "retail_opportunity_scores": scores_path,
    }


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    outputs = run_etl_pipeline(root_dir)
    for name, path in outputs.items():
        print(f"Saved {name}: {path}")
