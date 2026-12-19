"""Generate the GeoPulse Internship Presentation (PPTX) using python-pptx."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


NAVY = RGBColor(15, 23, 42)
TEAL = RGBColor(15, 118, 110)
SLATE = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)


def _add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY

    tb = slide.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(203, 213, 225)
    p2.space_before = Pt(14)


def _add_bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb_title = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(11.8), Inches(0.8))
    p_t = tb_title.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(28)
    p_t.font.bold = True
    p_t.font.color.rgb = TEAL

    tb_body = slide.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.6), Inches(5.4))
    tf = tb_body.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(18)
        p.font.color.rgb = NAVY
        p.space_after = Pt(12)


def _add_chart_slide(prs: Presentation, title: str, chart_path: Path, caption: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb_title = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(11.8), Inches(0.7))
    p_t = tb_title.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(26)
    p_t.font.bold = True
    p_t.font.color.rgb = TEAL

    if chart_path.exists():
        slide.shapes.add_picture(str(chart_path), Inches(0.9), Inches(1.25), width=Inches(11.4))

    tb_cap = slide.shapes.add_textbox(Inches(0.9), Inches(6.65), Inches(11.4), Inches(0.5))
    p_c = tb_cap.text_frame.paragraphs[0]
    p_c.text = caption
    p_c.font.size = Pt(13)
    p_c.font.color.rgb = SLATE


def build_presentation(project_root: str | Path) -> Path:
    """Create docs/GeoPulse_Presentation.pptx from processed outputs and charts."""
    root = Path(project_root)
    proc = root / "data" / "processed"
    charts = root / "assets" / "charts"
    reports = root / "reports"
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    audit = pd.read_csv(proc / "data_quality_audit.csv")
    segments = pd.read_csv(proc / "zone_segments.csv")
    with open(reports / "model_evaluation.json", "r", encoding="utf-8") as f:
        eval_json = json.load(f)

    total_raw = int(audit["record_count"].sum())
    retained = int(audit.loc[audit["status"] == "retained", "record_count"].sum())
    excluded = total_raw - retained
    best_model = eval_json["forecasting"]["best_model"]
    best_metrics = eval_json["forecasting"]["models"][best_model]
    sil = eval_json["clustering"]["silhouette_score"]
    top3 = ", ".join(segments.head(3)["zone_name"].tolist())

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    _add_title_slide(
        prs,
        '"GeoPulse": Hyper-Local Retail Mobility Analytics',
        "Infotact Solutions — Data Associate L1. Intern | Yash Rahangdale (Ref: ITS/DA/1932)",
    )

    _add_bullet_slide(
        prs,
        "1. Project Objective & Business Question",
        [
            "Business Question: Which NYC zones and hours show the highest drop-off mobility, and where should a retailer deploy direct footfall sensors next?",
            "Scope: End-to-end Data Analytics workflow — Collect → Clean → Validate → Aggregate → Model → Dashboard → Insights.",
            "Analytical Guardrail: Taxi drop-offs measure urban mobility activity, NOT direct store footfall, unique shoppers, or POS sales.",
            "Deliverables: Modular Python ETL & ML pipeline, Streamlit + Plotly dashboard, Project Report, Model Evaluation, and Automated Tests.",
        ],
    )

    _add_bullet_slide(
        prs,
        "2. Data Engineering & Quality Audit",
        [
            f"Raw Mobility Records Processed: {total_raw:,} trips across 25 NYC zones over 30 days.",
            f"Validated & Retained Records: {retained:,} ({retained / total_raw * 100:.2f}%).",
            f"Excluded Anomalies: {excluded:,} ({excluded / total_raw * 100:.2f}%) — missing timestamps, non-positive fares/durations, zero/outlier distances, unmapped zone IDs.",
            "Aggregated Grain: date × hour × zone_id with pickups, drop-offs, net_inflow (dropoffs - pickups), and trip economics.",
        ],
    )

    _add_chart_slide(
        prs,
        "3. Top Retail Mobility Zones & Opportunity Scores",
        charts / "top_zones_dropoffs.png",
        f"Top 3 Priority Zones: {top3}. Composite score weights volume (45%), retail window share (25%), weekend lift (15%), and net inflow (15%).",
    )

    _add_chart_slide(
        prs,
        "4. Diurnal Mobility: Weekday vs. Weekend Patterns",
        charts / "hourly_mobility_profile.png",
        "Weekday demand peaks during morning (08:00-09:00) and evening (17:00-19:00) commutes; weekend demand stays elevated across 12:00-21:00.",
    )

    _add_chart_slide(
        prs,
        "5. K-Means Zone Segmentation (4 Retail Archetypes)",
        charts / "zone_clusters_scatter.png",
        f"K-Means clustering achieved Silhouette Score = {sil:.4f}, separating Flagship Cores from Lifestyle/Dining Hubs and Transit Gateways.",
    )

    _add_chart_slide(
        prs,
        "6. Hourly Drop-Off Demand Forecasting",
        charts / "model_actual_vs_predicted.png",
        f"Best Model: {best_model} | MAE = {best_metrics['mae']:.2f} trips/hr | RMSE = {best_metrics['rmse']:.2f} | R² = {best_metrics['r2']:.4f}.",
    )

    _add_bullet_slide(
        prs,
        "7. Actionable Business Recommendations",
        [
            f"Deploy Tier-1 Footfall Counters First: Prioritize {top3} where drop-off intensity and 11:00-21:00 retail concentration align.",
            "Align Store Staffing to Diurnal Curves: Shift weekday staff toward 16:00-20:00 peak inflow; expand weekend afternoon coverage (12:00-21:00).",
            "Tailor Format by Archetype: Flagship & high-street retail in Commercial Cores; experiential/F&B formats in High-Density Lifestyle & Dining Hubs.",
            "Next Step: Calibrate taxi mobility index against 14-day pilot camera/Wi-Fi footfall counts to establish zone-specific conversion multipliers.",
        ],
    )

    out_path = docs / "GeoPulse_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    p = build_presentation(root_dir)
    print(f"Generated presentation: {p}")
