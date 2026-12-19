"""GeoPulse: Hyper-Local Retail Mobility Analytics — Interactive Streamlit Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="GeoPulse | Hyper-Local Retail Mobility Analytics",
    page_icon="📍",
    layout="wide",
)


@st.cache_data
def load_data():
    hourly = pd.read_csv(PROC / "mobility_hourly.csv")
    segments = pd.read_csv(PROC / "zone_segments.csv")
    audit = pd.read_csv(PROC / "data_quality_audit.csv")
    preds = pd.read_csv(PROC / "forecast_predictions.csv")
    with open(REPORTS / "model_evaluation.json", "r", encoding="utf-8") as f:
        eval_json = json.load(f)
    return hourly, segments, audit, preds, eval_json


hourly_df, segments_df, audit_df, preds_df, eval_data = load_data()

# --- Header ---
st.title("📍 GeoPulse: Hyper-Local Retail Mobility Analytics")
st.caption(
    "Infotact Solutions — Data Associate L1. Intern Project | "
    "Note: Taxi drop-offs measure urban mobility activity, not direct retail footfall or sales."
)

# --- Sidebar Filters ---
st.sidebar.header("Dashboard Filters")
boroughs = ["All"] + sorted(segments_df["borough"].dropna().unique().tolist())
selected_borough = st.sidebar.selectbox("Borough", boroughs)

day_filter = st.sidebar.radio("Day Type", ["All Days", "Weekday", "Weekend"], horizontal=True)
hour_range = st.sidebar.slider("Hour of Day", min_value=0, max_value=23, value=(8, 22))

# Apply filters
f_hourly = hourly_df[hourly_df["hour"].between(hour_range[0], hour_range[1])].copy()
f_segments = segments_df.copy()

if selected_borough != "All":
    f_hourly = f_hourly[f_hourly["borough"] == selected_borough]
    f_segments = f_segments[f_segments["borough"] == selected_borough]

if day_filter == "Weekday":
    f_hourly = f_hourly[~f_hourly["is_weekend"]]
elif day_filter == "Weekend":
    f_hourly = f_hourly[f_hourly["is_weekend"]]

# --- KPI Row ---
total_retained = int(audit_df.loc[audit_df["status"] == "retained", "record_count"].sum())
total_dropoffs = int(f_hourly["dropoffs"].sum())
peak_hour = (
    int(f_hourly.groupby("hour")["dropoffs"].sum().idxmax())
    if not f_hourly.empty
    else 0
)
top_zone = f_segments.iloc[0]["zone_name"] if not f_segments.empty else "N/A"
best_model_name = eval_data["forecasting"]["best_model"]
best_r2 = eval_data["forecasting"]["models"][best_model_name]["r2"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Validated Trips (30d)", f"{total_retained:,}")
c2.metric("Filtered Drop-Offs", f"{total_dropoffs:,}")
c3.metric("Peak Activity Hour", f"{peak_hour:02d}:00")
c4.metric("Top Opportunity Zone", top_zone)
c5.metric(f"Forecast R² ({best_model_name})", f"{best_r2:.4f}")

st.divider()

# --- Tabs ---
tab_overview, tab_geo, tab_forecast, tab_audit = st.tabs(
    ["📊 Mobility & Opportunity", "🗺️ Hyper-Local Zone Map", "🤖 ML Forecast & Clusters", "🛡️ Data Quality Audit"]
)

with tab_overview:
    col_l, col_r = st.columns([1.15, 1])
    with col_l:
        st.subheader("Hourly Drop-Off Profile (Weekday vs. Weekend)")
        prof = (
            f_hourly.groupby(["hour", "is_weekend"], as_index=False)["dropoffs"]
            .mean()
            .assign(DayType=lambda d: d["is_weekend"].map({False: "Weekday", True: "Weekend"}))
        )
        fig_hr = px.line(
            prof,
            x="hour",
            y="dropoffs",
            color="DayType",
            markers=True,
            labels={"hour": "Hour of Day", "dropoffs": "Avg Drop-Offs / Zone-Hour"},
        )
        fig_hr.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_hr, use_container_width=True)

    with col_r:
        st.subheader("Top Zones by Retail Opportunity Score")
        top_n = f_segments.sort_values("retail_opportunity_score", ascending=True).tail(10)
        fig_top = px.bar(
            top_n,
            x="retail_opportunity_score",
            y="zone_name",
            color="borough",
            orientation="h",
            labels={"retail_opportunity_score": "Opportunity Score (0-100)", "zone_name": "Zone"},
        )
        fig_top.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_top, use_container_width=True)

    st.subheader("Priority Zones for Direct Footfall Measurement")
    display_cols = [
        "zone_name",
        "borough",
        "retail_profile",
        "retail_archetype",
        "total_dropoffs",
        "retail_window_share_pct",
        "weekend_lift_ratio",
        "net_inflow_total",
        "retail_opportunity_score",
        "priority_tier",
    ]
    st.dataframe(f_segments[display_cols], use_container_width=True, hide_index=True)

with tab_geo:
    st.subheader("Spatial Distribution of Retail Mobility Zones")
    fig_map = px.scatter_mapbox(
        f_segments,
        lat="latitude",
        lon="longitude",
        size="total_dropoffs",
        color="retail_opportunity_score",
        hover_name="zone_name",
        hover_data={
            "borough": True,
            "retail_archetype": True,
            "total_dropoffs": ":,",
            "retail_opportunity_score": ":.1f",
            "latitude": False,
            "longitude": False,
        },
        color_continuous_scale="Tealrose",
        size_max=34,
        zoom=10.6,
        mapbox_style="carto-positron",
    )
    fig_map.update_layout(height=540, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

with tab_forecast:
    col_m1, col_m2 = st.columns([1, 1.3])
    with col_m1:
        st.subheader("Model Evaluation Comparison")
        eval_rows = [
            {"Model": k, **v} for k, v in eval_data["forecasting"]["models"].items()
        ]
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)
        st.info(
            f"**K-Means Clustering:** 4 retail archetypes | "
            f"Silhouette Score: **{eval_data['clustering']['silhouette_score']:.4f}**"
        )

    with col_m2:
        st.subheader("Zone Archetype Clustering (Volume vs. Weekend Lift)")
        fig_cl = px.scatter(
            f_segments,
            x="total_dropoffs",
            y="weekend_lift_ratio",
            size="retail_opportunity_score",
            color="retail_archetype",
            hover_name="zone_name",
            labels={
                "total_dropoffs": "Total Drop-Offs (30 Days)",
                "weekend_lift_ratio": "Weekend / Weekday Lift Ratio",
            },
        )
        fig_cl.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_cl, use_container_width=True)

    st.subheader("Hourly Demand Forecast Explorer (Test Split)")
    zone_choice = st.selectbox(
        "Select Zone for Forecast Inspection",
        options=sorted(preds_df["zone_name"].unique().tolist()),
    )
    z_pred = preds_df[preds_df["zone_name"] == zone_choice].sort_values(["date", "hour"]).head(96)
    z_pred["timestamp"] = z_pred["date"] + " " + z_pred["hour"].astype(str).str.zfill(2) + ":00"
    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(x=z_pred["timestamp"], y=z_pred["dropoffs"], mode="lines", name="Actual Drop-Offs")
    )
    fig_fc.add_trace(
        go.Scatter(
            x=z_pred["timestamp"],
            y=z_pred["predicted_dropoffs"],
            mode="lines",
            name=f"Predicted ({best_model_name})",
            line=dict(dash="dash"),
        )
    )
    fig_fc.update_layout(height=360, xaxis_title="Timestamp", yaxis_title="Drop-Offs / Hour")
    st.plotly_chart(fig_fc, use_container_width=True)

with tab_audit:
    st.subheader("Data Quality & Validation Audit")
    col_a1, col_a2 = st.columns([1, 1])
    with col_a1:
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
    with col_a2:
        excl = audit_df[audit_df["status"] == "excluded"]
        fig_aud = px.bar(
            excl,
            x="reason",
            y="record_count",
            color="reason",
            title="Excluded Records by Validation Rule",
        )
        fig_aud.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_aud, use_container_width=True)
