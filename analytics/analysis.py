"""
HVAC Analytics Engine
=======================
Performs in-depth pandas analysis on the combined HVAC dataset:
  - Daily & hourly energy aggregations
  - Room-level performance ranking
  - Anomaly detection (Z-score based)
  - Correlation matrix (weather vs energy)
  - Efficiency KPI computation
  - Rolling average smoothing
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════════════════════
# 1. Hourly & Daily Aggregations
# ════════════════════════════════════════════════════════════════════════════

def compute_hourly_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates all rooms per hour:
    mean temp, mean humidity, total energy, occupancy rate.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"]      = df["timestamp"].dt.hour
    df["date"]      = df["timestamp"].dt.date

    hourly = df.groupby(["date", "hour"]).agg(
        avg_room_temp_c      = ("room_temp_c",       "mean"),
        avg_room_humidity_pct= ("room_humidity_pct", "mean"),
        total_energy_kwh     = ("energy_kwh",        "sum"),
        peak_energy_kwh      = ("energy_kwh",        "max"),
        avg_outdoor_temp_c   = ("outdoor_temp_c",    "mean"),
        avg_outdoor_humidity = ("outdoor_humidity_pct", "mean"),
        avg_solar_irradiance = ("solar_irradiance_wm2", "mean"),
        occupancy_rate       = ("occupancy",         "mean"),
        n_rooms              = ("room",              "nunique"),
    ).reset_index()

    hourly["avg_room_temp_c"]       = hourly["avg_room_temp_c"].round(2)
    hourly["avg_room_humidity_pct"] = hourly["avg_room_humidity_pct"].round(2)
    hourly["total_energy_kwh"]      = hourly["total_energy_kwh"].round(4)
    return hourly


def compute_daily_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates per calendar day across all rooms.
    Adds degree-days (cooling/heating load proxy).
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"]      = df["timestamp"].dt.date

    BASE_TEMP = 18.0  # degree-day base (°C)

    daily = df.groupby("date").agg(
        total_energy_kwh     = ("energy_kwh",        "sum"),
        avg_room_temp_c      = ("room_temp_c",       "mean"),
        max_room_temp_c      = ("room_temp_c",       "max"),
        min_room_temp_c      = ("room_temp_c",       "min"),
        avg_outdoor_temp_c   = ("outdoor_temp_c",    "mean"),
        max_outdoor_temp_c   = ("outdoor_temp_c",    "max"),
        avg_humidity_pct     = ("room_humidity_pct", "mean"),
        total_occupancy_hrs  = ("occupancy",         "sum"),
        avg_solar_irradiance = ("solar_irradiance_wm2","mean"),
    ).reset_index()

    # Cooling degree days (CDD) and heating degree days (HDD)
    daily["CDD"] = np.maximum(0, daily["avg_outdoor_temp_c"] - BASE_TEMP).round(2)
    daily["HDD"] = np.maximum(0, BASE_TEMP - daily["avg_outdoor_temp_c"]).round(2)

    # Energy intensity (kWh per degree-day)
    daily["energy_per_CDD"] = (
        daily["total_energy_kwh"] / daily["CDD"].replace(0, np.nan)
    ).round(3)

    daily["total_energy_kwh"]    = daily["total_energy_kwh"].round(3)
    daily["avg_room_temp_c"]     = daily["avg_room_temp_c"].round(2)
    daily["avg_outdoor_temp_c"]  = daily["avg_outdoor_temp_c"].round(2)
    return daily


# ════════════════════════════════════════════════════════════════════════════
# 2. Room-Level Performance Ranking
# ════════════════════════════════════════════════════════════════════════════

def rank_rooms_by_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ranks rooms by energy efficiency score:
      Score = energy consumed per occupied hour (lower is better)
    """
    df = df.copy()
    room_stats = df.groupby("room").agg(
        total_energy_kwh     = ("energy_kwh",        "sum"),
        occupied_hours       = ("occupancy",         "sum"),
        avg_temp_deviation_c = ("room_temp_c",       lambda x:
                                 np.abs(x - 22.0).mean()),
        avg_humidity_pct     = ("room_humidity_pct", "mean"),
        avg_pmv              = ("pmv_index",         "mean") if "pmv_index" in df.columns
                                 else ("energy_kwh", lambda x: 0),
        dehumidify_hours     = ("dehumidify",        "sum") if "dehumidify" in df.columns
                                 else ("energy_kwh", lambda x: 0),
    ).reset_index()

    # Efficiency score: kWh per occupied hour
    room_stats["kwh_per_occupied_hour"] = (
        room_stats["total_energy_kwh"] /
        room_stats["occupied_hours"].replace(0, np.nan)
    ).round(4)

    room_stats["efficiency_rank"] = room_stats["kwh_per_occupied_hour"].rank(
        ascending=True, method="min"
    ).astype(int)

    room_stats = room_stats.sort_values("efficiency_rank")
    room_stats["total_energy_kwh"]     = room_stats["total_energy_kwh"].round(2)
    room_stats["avg_temp_deviation_c"] = room_stats["avg_temp_deviation_c"].round(3)
    return room_stats


# ════════════════════════════════════════════════════════════════════════════
# 3. Anomaly Detection (Z-Score)
# ════════════════════════════════════════════════════════════════════════════

def detect_anomalies(df: pd.DataFrame,
                     columns: list = None,
                     z_threshold: float = 3.0) -> pd.DataFrame:
    """
    Flags anomalies using Z-score method for numeric sensor columns.
    Rows with |z| > z_threshold are flagged as anomalies.
    """
    if columns is None:
        columns = ["room_temp_c", "room_humidity_pct", "energy_kwh",
                   "outdoor_temp_c", "outdoor_humidity_pct"]

    df = df.copy()
    df["anomaly_score"] = 0.0
    df["anomaly_flag"]  = False

    for col in columns:
        if col not in df.columns:
            continue
        z = (df[col] - df[col].mean()) / df[col].std(ddof=1)
        df[f"z_{col}"] = np.round(z, 3)
        df["anomaly_score"] += np.abs(z)

    df["anomaly_score"] = np.round(df["anomaly_score"] / len(columns), 3)
    df["anomaly_flag"]  = df["anomaly_score"] > z_threshold

    anomaly_count = df["anomaly_flag"].sum()
    print(f"   ⚠  Anomalies detected: {anomaly_count:,} rows "
          f"({100 * anomaly_count / len(df):.2f}%)")
    return df


# ════════════════════════════════════════════════════════════════════════════
# 4. Correlation Matrix
# ════════════════════════════════════════════════════════════════════════════

def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pearson correlation between key weather and energy variables.
    Returns a formatted correlation DataFrame.
    """
    cols = [
        "outdoor_temp_c", "outdoor_humidity_pct", "wind_speed_kmh",
        "solar_irradiance_wm2", "room_temp_c", "room_humidity_pct",
        "energy_kwh", "occupancy",
    ]
    available = [c for c in cols if c in df.columns]
    corr = df[available].corr(method="pearson").round(3)
    return corr


# ════════════════════════════════════════════════════════════════════════════
# 5. Rolling Window Smoothing
# ════════════════════════════════════════════════════════════════════════════

def apply_rolling_averages(df: pd.DataFrame,
                           window_hours: int = 4) -> pd.DataFrame:
    """
    Applies rolling mean to smooth sensor readings.
    Useful for trend detection and noise reduction.
    """
    df = df.copy().sort_values(["room", "timestamp"])
    smooth_cols = ["room_temp_c", "room_humidity_pct", "energy_kwh"]

    for col in smooth_cols:
        if col in df.columns:
            df[f"{col}_rolling{window_hours}h"] = (
                df.groupby("room")[col]
                  .transform(lambda x: x.rolling(window=window_hours,
                                                   min_periods=1).mean())
                  .round(3)
            )
    return df


# ════════════════════════════════════════════════════════════════════════════
# 6. KPI Summary Report
# ════════════════════════════════════════════════════════════════════════════

def compute_kpis(df: pd.DataFrame, savings_summary: Dict) -> Dict[str, Any]:
    """
    Computes high-level HVAC performance KPIs and merges with
    algorithm savings to produce the master report.
    """
    total_hours    = len(df["timestamp"].unique())
    total_rooms    = df["room"].nunique()
    occupied_hours = df[df["occupancy"] == 1]["timestamp"].nunique()

    # Average energy per room per day
    avg_daily_per_room = (
        df.groupby(["date_col" if "date_col" in df.columns else "room"])["energy_kwh"]
          .sum().mean()
    )

    # Comfort compliance rate
    if "comfort_status" in df.columns:
        comfortable = (df["comfort_status"] == "Comfortable").sum()
        comfort_pct = round(100 * comfortable / len(df), 2)
    else:
        comfort_pct = None

    kpis = {
        "monitoring_period_days"   : total_hours // 24,
        "total_rooms_monitored"    : total_rooms,
        "total_energy_kwh"         : round(df["energy_kwh"].sum(), 2),
        "avg_energy_per_hour_kwh"  : round(df["energy_kwh"].mean() * total_rooms, 4),
        "peak_energy_hour_kwh"     : round(df["energy_kwh"].max(), 4),
        "occupancy_rate_pct"       : round(100 * df["occupancy"].mean(), 2),
        "avg_room_temp_c"          : round(df["room_temp_c"].mean(), 2),
        "avg_room_humidity_pct"    : round(df["room_humidity_pct"].mean(), 2),
        "comfort_compliance_pct"   : comfort_pct,
        "cooling_mode_pct"         : round(100 * (df["hvac_mode"] == "cooling").mean(), 2),
        "heating_mode_pct"         : round(100 * (df["hvac_mode"] == "heating").mean(), 2),
        **savings_summary,
    }
    return kpis
