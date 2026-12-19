"""Unit and integration tests for GeoPulse ETL, scoring, and modeling."""

from pathlib import Path
import pandas as pd
from src.data_generator import build_dim_zone, generate_raw_mobility_data
from src.geopulse import clean_and_validate, aggregate_hourly, compute_retail_opportunity_scores


def test_clean_and_validate_filters_anomalies():
    raw_df, dim_zone = generate_raw_mobility_data(num_days=3, seed=7)
    clean_df, audit_df = clean_and_validate(raw_df, dim_zone)

    assert len(clean_df) < len(raw_df)
    assert audit_df["record_count"].sum() == len(raw_df)
    assert (clean_df["fare_amount_usd"] > 0).all()
    assert (clean_df["trip_distance_miles"] > 0).all()
    assert (clean_df["trip_distance_miles"] <= 100).all()
    assert (clean_df["passenger_count"] > 0).all()
    assert clean_df["do_zone_id"].isin(dim_zone["zone_id"]).all()


def test_aggregate_hourly_invariants():
    raw_df, dim_zone = generate_raw_mobility_data(num_days=3, seed=7)
    clean_df, _ = clean_and_validate(raw_df, dim_zone)
    hourly_df = aggregate_hourly(clean_df, dim_zone)

    assert hourly_df["dropoffs"].sum() == len(clean_df)
    assert hourly_df["pickups"].sum() == len(clean_df)
    assert (hourly_df["net_inflow"] == hourly_df["dropoffs"] - hourly_df["pickups"]).all()
    assert hourly_df["hour"].between(0, 23).all()


def test_retail_opportunity_scores_range():
    raw_df, dim_zone = generate_raw_mobility_data(num_days=5, seed=11)
    clean_df, _ = clean_and_validate(raw_df, dim_zone)
    hourly_df = aggregate_hourly(clean_df, dim_zone)
    scores_df = compute_retail_opportunity_scores(hourly_df, dim_zone)

    assert len(scores_df) == len(dim_zone)
    assert scores_df["retail_opportunity_score"].between(0, 100).all()
    assert scores_df["retail_opportunity_score"].is_monotonic_decreasing
