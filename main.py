"""
HVAC Energy Management System - Main Entry Point
=================================================
Orchestrates the full pipeline:
  1. Generate / load dummy sensor data
  2. Run energy-saving algorithms
  3. Run analytics engine
  4. Export reports to CSV / Excel
  5. Generate visual dashboard
"""

import io
import sys

# Force UTF-8 output on Windows so special chars print correctly
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import json
import numpy as np
import pandas as pd

# -- Path setup ----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from data.generate_data       import save_data
from algorithms.energy_saving import run_full_pipeline
from analytics.analysis       import (
    compute_hourly_aggregations,
    compute_daily_aggregations,
    rank_rooms_by_efficiency,
    detect_anomalies,
    compute_correlation_matrix,
    apply_rolling_averages,
    compute_kpis,
)
from visualization.dashboard  import generate_dashboard


def banner(text: str) -> None:
    line = "-" * 60
    print(f"\n{line}")
    print(f"  {text}")
    print(line)


def main():
    print("\n" + "=" * 65)
    print("  HVAC ENERGY MANAGEMENT SYSTEM")
    print("  Powered by NumPy + Pandas")
    print("=" * 65)

    # -- Step 1: Generate Data -------------------------------------------------
    banner("STEP 1 -- Generating Sensor Data")
    outdoor_df, room_df, combined_df = save_data(out_dir="data/output")

    # -- Step 2: Energy-Saving Algorithms --------------------------------------
    banner("STEP 2 -- Running Energy-Saving Algorithms")
    combined_df, savings_summary = run_full_pipeline(combined_df)
    print("\n  Savings Summary:")
    for k, v in savings_summary.items():
        if not isinstance(v, dict):
            print(f"    {k:<38} {v}")
        else:
            print(f"    {k}:")
            for kk, vv in v.items():
                print(f"      {str(kk):<30} {vv}")

    # -- Step 3: Rolling Averages ----------------------------------------------
    banner("STEP 3 -- Smoothing Sensor Readings")
    combined_df = apply_rolling_averages(combined_df, window_hours=4)

    # -- Step 4: Analytics -----------------------------------------------------
    banner("STEP 4 -- Running Analytics Engine")

    print("  -> Hourly aggregations ...")
    hourly_df = compute_hourly_aggregations(combined_df)

    print("  -> Daily aggregations ...")
    daily_df = compute_daily_aggregations(combined_df)

    print("  -> Room efficiency ranking ...")
    room_stats = rank_rooms_by_efficiency(combined_df)
    print("\n  Room Efficiency Ranking:")
    print(room_stats[["room", "total_energy_kwh",
                       "kwh_per_occupied_hour", "efficiency_rank"]].to_string(index=False))

    print("\n  -> Anomaly detection ...")
    combined_df = detect_anomalies(combined_df)

    print("  -> Correlation matrix ...")
    corr_matrix = compute_correlation_matrix(combined_df)

    print("  -> Computing KPIs ...")
    kpis = compute_kpis(combined_df, savings_summary)

    print("\n  -- KPI Summary --")
    for k, v in kpis.items():
        if not isinstance(v, dict):
            print(f"    {k:<42} {v}")

    # -- Step 5: Export Reports ------------------------------------------------
    banner("STEP 5 -- Exporting Reports")
    os.makedirs("reports", exist_ok=True)

    combined_df.to_csv("reports/hvac_full_analysis.csv", index=False)
    daily_df.to_csv("reports/daily_summary.csv",         index=False)
    hourly_df.to_csv("reports/hourly_summary.csv",       index=False)
    room_stats.to_csv("reports/room_efficiency.csv",     index=False)
    corr_matrix.to_csv("reports/correlation_matrix.csv")

    # Save KPIs as JSON
    kpis_serialisable = {}
    for k, v in kpis.items():
        if isinstance(v, dict):
            kpis_serialisable[k] = {
                str(kk): int(vv) if hasattr(vv, "item") else vv
                for kk, vv in v.items()
            }
        else:
            kpis_serialisable[k] = v

    with open("reports/kpis.json", "w", encoding="utf-8") as f:
        json.dump(kpis_serialisable, f, indent=2, default=str)

    # Excel workbook with multiple sheets
    try:
        with pd.ExcelWriter("reports/hvac_report.xlsx", engine="openpyxl") as writer:
            combined_df.head(5000).to_excel(writer, sheet_name="Full Data",   index=False)
            daily_df.to_excel(writer,          sheet_name="Daily Summary",    index=False)
            hourly_df.to_excel(writer,         sheet_name="Hourly Summary",   index=False)
            room_stats.to_excel(writer,        sheet_name="Room Efficiency",  index=False)
            corr_matrix.to_excel(writer,       sheet_name="Correlations")
        print("[OK] Excel report saved --> reports/hvac_report.xlsx")
    except ImportError:
        print("[Warning] openpyxl not installed -- skipping Excel export.")

    print("[OK] CSV reports saved  --> reports/")

    # -- Step 6: Visual Dashboard ----------------------------------------------
    banner("STEP 6 -- Generating Visual Dashboard")
    generate_dashboard(
        combined_df=combined_df,
        daily_df=daily_df,
        hourly_df=hourly_df,
        room_stats=room_stats,
        corr_matrix=corr_matrix,
        kpis=kpis,
        out_dir="reports",
    )

    # -- Done ------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  [OK] HVAC analysis complete!")
    print("       Reports   --> reports/")
    print("       Dashboard --> reports/hvac_dashboard.png")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
