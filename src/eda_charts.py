"""Generate publication-ready EDA and model evaluation charts for GeoPulse."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "font.size": 10,
    }
)


def generate_all_charts(project_root: str | Path) -> list[Path]:
    """Create 5 analytical charts in assets/charts/ and return their paths."""
    root = Path(project_root)
    proc = root / "data" / "processed"
    charts_dir = root / "assets" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    hourly = pd.read_csv(proc / "mobility_hourly.csv")
    segments = pd.read_csv(proc / "zone_segments.csv")
    preds = pd.read_csv(proc / "forecast_predictions.csv")

    created: list[Path] = []

    # 1. Top 12 Zones by Total Drop-offs & Retail Opportunity Score
    top12 = segments.sort_values("total_dropoffs", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top12["zone_name"], top12["total_dropoffs"], color="#0F766E")
    ax.set_title("Top 12 NYC Zones by Validated Drop-Off Volume", fontsize=13, fontweight="bold")
    ax.set_xlabel("Total Drop-Offs (30 Days)")
    for bar, score in zip(bars, top12["retail_opportunity_score"]):
        ax.text(
            bar.get_width() + 80,
            bar.get_y() + bar.get_height() / 2,
            f"Score: {score:.1f}",
            va="center",
            fontsize=8.5,
            color="#1E293B",
        )
    ax.set_xlim(0, top12["total_dropoffs"].max() * 1.18)
    plt.tight_layout()
    p1 = charts_dir / "top_zones_dropoffs.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Hourly Mobility Profile: Weekday vs Weekend
    prof = (
        hourly.groupby(["hour", "is_weekend"], as_index=False)["dropoffs"]
        .mean()
        .pivot(index="hour", columns="is_weekend", values="dropoffs")
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(prof.index, prof[False], marker="o", linewidth=2.2, label="Weekday Avg", color="#2563EB")
    ax.plot(prof.index, prof[True], marker="s", linewidth=2.2, label="Weekend Avg", color="#EA580C")
    ax.axvspan(11, 21, color="#FEF3C7", alpha=0.45, label="Core Retail Window (11:00-21:00)")
    ax.set_title("Average Hourly Drop-Offs per Zone: Weekday vs. Weekend", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Mean Drop-Offs per Zone-Hour")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    plt.tight_layout()
    p2 = charts_dir / "hourly_mobility_profile.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # 3. Borough Share of Drop-offs
    boro = (
        segments.groupby("borough", as_index=False)["total_dropoffs"]
        .sum()
        .sort_values("total_dropoffs", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(boro["borough"], boro["total_dropoffs"], color=["#0F766E", "#0284C7", "#D97706", "#7C3AED", "#64748B"])
    ax.set_title("Total Retail Mobility Drop-Offs by Borough", fontsize=13, fontweight="bold")
    ax.set_ylabel("Total Drop-Offs")
    for idx, val in enumerate(boro["total_dropoffs"]):
        ax.text(idx, val + 250, f"{val:,.0f}", ha="center", fontsize=9)
    plt.tight_layout()
    p3 = charts_dir / "borough_dropoffs.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3)

    # 4. K-Means Zone Segmentation Scatter
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    palette = ["#0F766E", "#2563EB", "#EA580C", "#7C3AED"]
    for idx, (arch, grp) in enumerate(segments.groupby("retail_archetype")):
        ax.scatter(
            grp["total_dropoffs"],
            grp["weekend_lift_ratio"],
            s=grp["retail_opportunity_score"] * 3.5,
            alpha=0.82,
            color=palette[idx % len(palette)],
            edgecolors="#0F172A",
            linewidth=0.7,
            label=arch,
        )
    ax.set_title("Zone Segmentation: Volume vs. Weekend Retail Lift", fontsize=13, fontweight="bold")
    ax.set_xlabel("Total Drop-Offs (30 Days)")
    ax.set_ylabel("Weekend / Weekday Lift Ratio")
    ax.legend(fontsize=8.5, loc="best")
    plt.tight_layout()
    p4 = charts_dir / "zone_clusters_scatter.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created.append(p4)

    # 5. Model Actual vs Predicted (Sample Top Zone over Test Window)
    top_zone_id = segments.iloc[0]["zone_id"]
    top_zone_name = segments.iloc[0]["zone_name"]
    sub = preds[preds["zone_id"] == top_zone_id].sort_values(["date", "hour"]).head(72)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x_idx = range(len(sub))
    ax.plot(x_idx, sub["dropoffs"].values, label="Actual Drop-Offs", color="#0F172A", linewidth=2)
    ax.plot(
        x_idx,
        sub["predicted_dropoffs"].values,
        label=f"Predicted ({sub['best_model'].iloc[0]})",
        color="#E11D48",
        linestyle="--",
        linewidth=2,
    )
    ax.set_title(f"Hourly Forecast Verification — {top_zone_name} (72-Hour Test Slice)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Test Hours")
    ax.set_ylabel("Drop-Offs / Hour")
    ax.legend()
    plt.tight_layout()
    p5 = charts_dir / "model_actual_vs_predicted.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    created.append(p5)

    return created


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    paths = generate_all_charts(root_dir)
    for p in paths:
        print(f"Generated chart: {p}")
