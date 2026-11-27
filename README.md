# GeoPulse-Hyper-Local-Retail-Mobility-Analytics
"GeoPulse": Hyper-Local Retail Mobility Analytics
GeoPulse: Hyper-Local Retail Mobility Analytics
Data Analytics internship project (Infotact Solutions — Data Associate L1. Intern). This repo reproduces the step-by-step workflow: collect → clean → validate → aggregate → dashboard → insights.

Business question: Which NYC taxi zones and hours show the most yellow-taxi drop-off activity, and where should a retailer collect direct footfall measurements next?

Taxi drop-offs measure taxi activity — not retail footfall, unique customers, or sales.

Repository structure

CopyGeoPulse/
├── README.md
├── .gitignore
├── src/
│   └── geopulse.py              # Tested source code (cleaning, validation, aggregation)
├── data/processed/
│   ├── mobility_hourly.csv      # 262,961 rows: pickups/drop-offs by date × hour × zone
│   ├── dim_zone.csv             # Zone IDs, names, boroughs (dashboard filters)
│   └── data_quality_audit.csv   # Retained / excluded record counts, by reason
├── docs/
│   └── assignment_letter.pdf    # Original internship project assignment letter
└── assets/images/               # PDF page photos (page-1/2/3.png)
