Engineering Data Systems Pipeline: AUT-05

Project Overview
This repository contains a production-grade Python data analytics pipeline designed to evaluate automotive powertrain telemetry. Specifically, it analyzes high-frequency transmission logging parameters to isolate and interpret **Transmission Gear Shift Latency (AUT-05)** under the Automotive & Vehicle Dynamics research pillar.

The system ingests heavy-duty telemetry from the Vehicle Energy Dataset (VED) Refined suite, applies automated cleaning rules, enforces a unique mathematical data slice filter, integrates NumPy for physical system analysis, and generates publication-quality visual artifacts in alignment with the IEEE research format standard.

Software Architecture
The pipeline is engineered using an Object-Oriented Programming (OOP) framework with a modular pipeline class handling five discrete operational zones:
1. **Data Ingestion:** Fault-tolerant reading of compressed `.parquet` columnar formats via `pyarrow`.
2. **Data Cleaning & Filtering:** Automatic deduplication, null-value elimination, and isolation of a unique tracking slice (VehicleID: 45).
3. **Engineering Analytics:** Statistical optimization utilizing raw `NumPy` computing vectors for descriptive and distribution profiles.
4. **Static Visualizations:** Production of distribution histograms, speed-domain boxplots, and cross-correlation parameter heatmaps.
5. **Dynamic Animations:** Time-series transitions generated as interactive HTML telemetry layouts.

Directory Layout
EDS_250585_Vergara/
├── data/                  # Storage folder for raw and output CSV datasets
├── outputs/               # Saved static png charts and animation artifacts
├── main.py                # Core OOP software execution pipeline 
├── README.md              # Project documentation and setup manuals
└── requirements.txt       # Project third-party dependencies index