"""Synthetic hyper-local retail mobility dataset generator for GeoPulse.

Generates realistic NYC taxi-zone dimension data and raw trip records with
controlled data-quality anomalies so the cleaning and validation pipeline can
be audited end-to-end.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


NYC_ZONES = [
    # (zone_id, zone_name, borough, retail_profile, lat, lon, base_demand)
    (161, "Midtown Center", "Manhattan", "Flagship & Office", 40.7580, -73.9772, 95),
    (237, "Upper East Side South", "Manhattan", "Luxury & Boutique", 40.7686, -73.9656, 82),
    (236, "Upper East Side North", "Manhattan", "Neighborhood Retail", 40.7774, -73.9566, 74),
    (162, "Midtown East", "Manhattan", "Office & Quick-Service", 40.7565, -73.9718, 78),
    (230, "Times Sq/Theatre District", "Manhattan", "Tourism & Entertainment", 40.7590, -73.9845, 92),
    (186, "Penn Station/Madison Sq West", "Manhattan", "Transit Hub", 40.7505, -73.9935, 88),
    (170, "Murray Hill", "Manhattan", "Dining & Convenience", 40.7479, -73.9757, 68),
    (48, "Clinton East", "Manhattan", "Dining & Nightlife", 40.7623, -73.9897, 72),
    (79, "East Village", "Manhattan", "Lifestyle & Nightlife", 40.7265, -73.9815, 76),
    (234, "Union Sq", "Manhattan", "High-Street Retail", 40.7359, -73.9911, 84),
    (114, "Greenwich Village South", "Manhattan", "Boutique & Dining", 40.7296, -73.9985, 70),
    (211, "SoHo", "Manhattan", "Fashion & Luxury", 40.7233, -74.0030, 75),
    (68, "East Chelsea", "Manhattan", "Gallery & Retail", 40.7465, -73.9972, 69),
    (13, "Battery Park City", "Manhattan", "Financial & Mall", 40.7115, -74.0167, 52),
    (255, "Williamsburg (North Side)", "Brooklyn", "Trendy Retail & Dining", 40.7181, -73.9571, 64),
    (256, "Williamsburg (South Side)", "Brooklyn", "Neighborhood & Cafe", 40.7102, -73.9585, 50),
    (181, "Park Slope", "Brooklyn", "Family & Local Retail", 40.6721, -73.9778, 48),
    (65, "Downtown Brooklyn/MetroTech", "Brooklyn", "Commercial & Transit", 40.6928, -73.9857, 58),
    (97, "Fort Greene", "Brooklyn", "Cultural & Dining", 40.6892, -73.9745, 42),
    (138, "LaGuardia Airport", "Queens", "Airport Transit", 40.7769, -73.8740, 66),
    (7, "Astoria", "Queens", "Local High-Street", 40.7644, -73.9235, 46),
    (129, "Jackson Heights", "Queens", "Multicultural Retail", 40.7557, -73.8831, 40),
    (82, "Elmhurst", "Queens", "Mall & Transit", 40.7370, -73.8782, 38),
    (168, "Mott Haven/Port Morris", "Bronx", "Emerging Commercial", 40.8089, -73.9228, 30),
    (221, "St. George/New Brighton", "Staten Island", "Ferry Terminal Retail", 40.6437, -74.0736, 20),
]


def build_dim_zone() -> pd.DataFrame:
    """Return the NYC retail/mobility zone dimension table."""
    cols = [
        "zone_id",
        "zone_name",
        "borough",
        "retail_profile",
        "latitude",
        "longitude",
        "base_demand",
    ]
    return pd.DataFrame(NYC_ZONES, columns=cols)


def _hourly_multiplier(hour: int, is_weekend: bool, profile: str) -> float:
    """Return realistic demand multiplier by hour, day type, and zone profile."""
    # Base diurnal curve
    if 0 <= hour <= 5:
        base = 0.22 if not is_weekend else 0.42
    elif 6 <= hour <= 9:
        base = 1.15 if not is_weekend else 0.55
    elif 10 <= hour <= 15:
        base = 1.05 if not is_weekend else 1.20
    elif 16 <= hour <= 19:
        base = 1.45 if not is_weekend else 1.38
    else:
        base = 1.10 if not is_weekend else 1.35

    # Profile-specific retail modifiers
    if "Nightlife" in profile or "Dining" in profile:
        if hour >= 18 or hour <= 1:
            base *= 1.35
    elif "Office" in profile or "Financial" in profile:
        if not is_weekend and (8 <= hour <= 18):
            base *= 1.25
        elif is_weekend:
            base *= 0.65
    elif "Fashion" in profile or "High-Street" in profile or "Luxury" in profile:
        if 11 <= hour <= 19:
            base *= 1.22
        if is_weekend and 12 <= hour <= 20:
            base *= 1.18
    elif "Transit" in profile:
        if (7 <= hour <= 9) or (17 <= hour <= 19):
            base *= 1.30
    return base


def generate_raw_mobility_data(
    start_date: str = "2026-10-01",
    num_days: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic raw trip records and zone dimension table.

    Includes ~4% realistic data quality anomalies (negative fares, zero/negative
    distances, invalid zone IDs, missing timestamps, and extreme distance outliers)
    to exercise the validation and data quality audit pipeline.
    """
    rng = np.random.default_rng(seed)
    dim_zone = build_dim_zone()
    zone_ids = dim_zone["zone_id"].to_numpy()
    zone_profiles = dict(zip(dim_zone["zone_id"], dim_zone["retail_profile"]))
    zone_base = dict(zip(dim_zone["zone_id"], dim_zone["base_demand"]))

    # Precompute relative weights for pickup/dropoff attraction
    base_weights = np.array([zone_base[z] for z in zone_ids], dtype=float)
    pickup_probs = base_weights / base_weights.sum()

    dates = pd.date_range(start=start_date, periods=num_days, freq="D")
    records: list[dict] = []
    trip_counter = 1

    for dt in dates:
        is_weekend = dt.dayofweek >= 5
        for hour in range(24):
            # Total trips in this hour across our 25-zone sample
            hour_scale = _hourly_multiplier(hour, is_weekend, "General")
            n_trips = int(rng.poisson(lam=180 * hour_scale))

            # Sample pickup zones
            pu_zones = rng.choice(zone_ids, size=n_trips, p=pickup_probs)

            # Dropoff weights depend on hour & retail profile
            do_weights = np.array(
                [
                    zone_base[z] * _hourly_multiplier(hour, is_weekend, zone_profiles[z])
                    for z in zone_ids
                ],
                dtype=float,
            )
            do_probs = do_weights / do_weights.sum()
            do_zones = rng.choice(zone_ids, size=n_trips, p=do_probs)

            minutes = rng.integers(0, 60, size=n_trips)
            seconds = rng.integers(0, 60, size=n_trips)
            durations_min = rng.gamma(shape=3.2, scale=4.5, size=n_trips).clip(2.0, 75.0)
            distances = (durations_min * rng.uniform(0.14, 0.32, size=n_trips)).round(2)
            fares = (3.0 + distances * 2.85 + durations_min * 0.45 + rng.normal(0, 1.2, size=n_trips)).clip(3.5, 140.0).round(2)
            passengers = rng.choice([1, 2, 3, 4], size=n_trips, p=[0.72, 0.18, 0.06, 0.04])

            for i in range(n_trips):
                pu_ts = dt + pd.Timedelta(hours=hour, minutes=int(minutes[i]), seconds=int(seconds[i]))
                do_ts = pu_ts + pd.Timedelta(minutes=float(durations_min[i]))
                records.append(
                    {
                        "trip_id": f"GP-{trip_counter:07d}",
                        "pickup_datetime": pu_ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "dropoff_datetime": do_ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "pu_zone_id": int(pu_zones[i]),
                        "do_zone_id": int(do_zones[i]),
                        "passenger_count": int(passengers[i]),
                        "trip_distance_miles": float(distances[i]),
                        "fare_amount_usd": float(fares[i]),
                    }
                )
                trip_counter += 1

    raw_df = pd.DataFrame(records)

    # Inject controlled data quality anomalies (~4% of records)
    n_total = len(raw_df)
    anomaly_idx = rng.choice(n_total, size=int(n_total * 0.04), replace=False)
    chunks = np.array_split(anomaly_idx, 5)

    # 1. Missing timestamps
    raw_df.loc[chunks[0], "dropoff_datetime"] = None
    # 2. Negative or zero fare
    raw_df.loc[chunks[1], "fare_amount_usd"] = -5.0
    # 3. Zero or negative trip distance
    raw_df.loc[chunks[2], "trip_distance_miles"] = 0.0
    # 4. Invalid / unmapped zone ID
    raw_df.loc[chunks[3], "do_zone_id"] = 999
    # 5. Extreme distance outlier (>100 miles) or zero passengers
    half = len(chunks[4]) // 2
    raw_df.loc[chunks[4][:half], "trip_distance_miles"] = 185.4
    raw_df.loc[chunks[4][half:], "passenger_count"] = 0

    return raw_df, dim_zone


def save_generated_data(output_dir: str | Path) -> tuple[Path, Path]:
    """Generate and persist raw trip data and dim_zone.csv."""
    out = Path(output_dir)
    raw_dir = out / "raw"
    proc_dir = out / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    raw_df, dim_zone = generate_raw_mobility_data()
    raw_path = raw_dir / "raw_mobility_trips.csv"
    dim_path = proc_dir / "dim_zone.csv"

    raw_df.to_csv(raw_path, index=False)
    dim_zone.to_csv(dim_path, index=False)
    return raw_path, dim_path


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "data"
    r_path, d_path = save_generated_data(base)
    print(f"Generated raw trips: {r_path}")
    print(f"Generated dim_zone:  {d_path}")
