# -*- coding: utf-8 -*-
"""
HVAC Energy Saving Algorithms
================================
Implements multiple energy optimization strategies:

  1. Adaptive Setpoint Optimizer   - adjusts setpoints dynamically by room & comfort
  2. Predictive Pre-cooling        - pre-cools before peak solar / occupancy
  3. Humidity Comfort Controller   - minimises energy while staying in comfort band
  4. Occupancy-Based Scheduling    - cuts HVAC in unoccupied rooms
  5. Peak Load Shifting            - defers energy use away from peak grid hours
  6. Thermal Comfort Index (PMV)   - lightweight PMV approximation
  7. Energy Savings Summary        - compares baseline vs. optimised consumption
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict


# ── Comfort Constants ────────────────────────────────────────────────────────
COMFORT_TEMP_MIN  = 20.0   # °C
COMFORT_TEMP_MAX  = 26.0   # °C
COMFORT_HUM_MIN   = 30.0   # %
COMFORT_HUM_MAX   = 60.0   # %
PEAK_HOURS        = list(range(17, 22))   # 5 PM – 10 PM grid peak


# ════════════════════════════════════════════════════════════════════════════
# 1. Adaptive Setpoint Optimizer
# ════════════════════════════════════════════════════════════════════════════

def adaptive_setpoint(df: pd.DataFrame) -> pd.DataFrame:
    """
    Dynamically adjusts HVAC setpoints based on:
    - Outdoor temperature trend
    - Occupancy state
    - Time of day (peak vs. off-peak)

    Returns the dataframe with 'optimised_setpoint_c' column added.
    """
    df = df.copy()
    hour = pd.to_datetime(df["timestamp"]).dt.hour

    # Base comfort setpoint
    setpoint = np.where(df["occupancy"] == 1, 23.0, 27.0)

    # Warm outdoor → raise setpoint slightly (reduce cooling load)
    outdoor_hot = df["outdoor_temp_c"] > 32
    setpoint = np.where(outdoor_hot, setpoint + 1.0, setpoint)

    # Cool outdoor → lower setpoint (easy to maintain)
    outdoor_cool = df["outdoor_temp_c"] < 18
    setpoint = np.where(outdoor_cool, setpoint - 1.0, setpoint)

    # Peak hours → raise setpoint by 1 °C to save grid energy
    peak_mask = hour.isin(PEAK_HOURS)
    setpoint = np.where(peak_mask & (df["occupancy"] == 1), setpoint + 1.0, setpoint)

    df["optimised_setpoint_c"] = np.round(setpoint, 1)
    return df


# ════════════════════════════════════════════════════════════════════════════
# 2. Predictive Pre-cooling
# ════════════════════════════════════════════════════════════════════════════

def predictive_precooling(df: pd.DataFrame,
                          precool_hours: int = 2,
                          precool_temp: float = 21.0) -> pd.DataFrame:
    """
    Pre-cools rooms N hours BEFORE peak solar/occupancy windows to reduce
    compressor load during the hottest/busiest periods.

    Adds 'precool_active' (bool) and 'precool_setpoint_c' columns.
    """
    df = df.copy()
    df["precool_active"] = False
    df["precool_setpoint_c"] = df.get("optimised_setpoint_c", df["setpoint_c"])

    # Peak solar = 10:00 – 16:00, pre-cool window starts precool_hours before
    peak_solar_start = 10
    precool_window   = list(range(peak_solar_start - precool_hours, peak_solar_start))

    hour = pd.to_datetime(df["timestamp"]).dt.hour
    hot_day = df["outdoor_temp_c"] > 30

    precool_mask = hour.isin(precool_window) & hot_day & (df["occupancy"] == 0)
    df.loc[precool_mask, "precool_active"]    = True
    df.loc[precool_mask, "precool_setpoint_c"] = precool_temp

    return df


# ════════════════════════════════════════════════════════════════════════════
# 3. Humidity Comfort Controller
# ════════════════════════════════════════════════════════════════════════════

def humidity_comfort_control(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes a 'humidity_penalty' score and recommends dehumidifier action.
    Raises effective setpoint by up to 2 °C when humidity is low (less cooling
    needed for thermal comfort at same perceived temperature).
    """
    df = df.copy()
    hum = df["room_humidity_pct"]

    # Humidity penalty: deviation from ideal 45%
    df["humidity_penalty"] = np.abs(hum - 45.0) / 55.0   # normalised 0-1

    # Effective temperature feel (simplified: every 10% RH ~ 0.8°C feel)
    df["apparent_temp_c"] = df["room_temp_c"] + 0.8 * ((hum - 45) / 10)

    # Low humidity → can tolerate higher setpoint → save cooling energy
    low_hum_mask = hum < COMFORT_HUM_MIN + 5
    if "optimised_setpoint_c" in df.columns:
        df.loc[low_hum_mask, "optimised_setpoint_c"] += 1.5
    else:
        df["optimised_setpoint_c"] = df["setpoint_c"]
        df.loc[low_hum_mask, "optimised_setpoint_c"] += 1.5

    df["dehumidify"] = (hum > COMFORT_HUM_MAX).astype(int)

    return df


# ════════════════════════════════════════════════════════════════════════════
# 4. Occupancy-Based Scheduling
# ════════════════════════════════════════════════════════════════════════════

def occupancy_scheduler(df: pd.DataFrame,
                        unoccupied_setpoint: float = 28.0) -> pd.DataFrame:
    """
    Sets HVAC to a relaxed setpoint when rooms are unoccupied and
    computes the potential energy saving vs always-on baseline.
    """
    df = df.copy()
    baseline_power   = 2.0   # kW – always-on at full setpoint

    # Scheduled power: reduced when unoccupied
    scheduled_power  = np.where(df["occupancy"] == 1, baseline_power,
                                baseline_power * 0.3)

    df["scheduled_energy_kwh"] = np.round(scheduled_power, 4)
    df["saving_vs_baseline_kwh"] = np.round(baseline_power - scheduled_power, 4)

    # Update setpoint for unoccupied
    df["sched_setpoint_c"] = np.where(
        df["occupancy"] == 0,
        unoccupied_setpoint,
        df.get("optimised_setpoint_c", df["setpoint_c"])
    )
    return df


# ════════════════════════════════════════════════════════════════════════════
# 5. Peak Load Shifting
# ════════════════════════════════════════════════════════════════════════════

def peak_load_shifting(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates an 'adjusted_energy_kwh' that defers non-critical loads
    from peak hours (5–10 PM) to off-peak hours.

    Also adds 'is_peak_hour' and 'load_shift_factor' columns.
    """
    df = df.copy()
    hour = pd.to_datetime(df["timestamp"]).dt.hour
    df["is_peak_hour"] = hour.isin(PEAK_HOURS).astype(int)

    # During peak hours, reduce HVAC effort by 20% (allowed comfort drift)
    shift_factor = np.where(df["is_peak_hour"] == 1, 0.80, 1.05)
    df["load_shift_factor"]  = shift_factor
    df["adjusted_energy_kwh"] = np.round(df["energy_kwh"] * shift_factor, 4)

    return df


# ════════════════════════════════════════════════════════════════════════════
# 6. Thermal Comfort Index (simplified PMV)
# ════════════════════════════════════════════════════════════════════════════

def compute_pmv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simplified Predicted Mean Vote (PMV) — lightweight approximation.
    PMV range: -3 (cold) … 0 (neutral) … +3 (hot)
    Comfort zone: -0.5 ≤ PMV ≤ +0.5
    """
    df = df.copy()
    T   = df["room_temp_c"].values
    RH  = df["room_humidity_pct"].values / 100.0
    met = 1.2    # metabolic rate (sedentary)
    clo = 0.5    # clothing insulation (light summer)

    # Operative temperature approximation
    To = T

    # Simplified PMV from operative temperature
    pmv = (0.303 * np.exp(-0.036 * met) + 0.028) * (
        (met - 0.8) * 58.15
        - 3.05e-3 * (5733 - 6.99 * (met - 0.8) * 58.15 - RH * 1000 * np.exp(17.27 * T / (T + 237.3)))
        - 0.42 * ((met - 0.8) * 58.15 - 58.15)
        - 1.7e-5 * met * 58.15 * (5867 - RH * 1000 * np.exp(17.27 * T / (T + 237.3)))
        - 0.0014 * met * 58.15 * (34 - T)
    )

    df["pmv_index"]     = np.round(np.clip(pmv, -3, 3), 3)
    df["comfort_status"] = pd.cut(
        df["pmv_index"],
        bins=[-4, -1.5, -0.5, 0.5, 1.5, 4],
        labels=["Very Cold", "Cool", "Comfortable", "Warm", "Hot"]
    )
    return df


# ════════════════════════════════════════════════════════════════════════════
# 7. Full Pipeline & Savings Summary
# ════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Runs all energy-saving algorithms in sequence and returns
    the enriched DataFrame + a savings summary dictionary.
    """
    print("  → Running Adaptive Setpoint Optimizer …")
    df = adaptive_setpoint(df)

    print("  → Running Predictive Pre-cooling …")
    df = predictive_precooling(df)

    print("  → Running Humidity Comfort Control …")
    df = humidity_comfort_control(df)

    print("  → Running Occupancy-Based Scheduling …")
    df = occupancy_scheduler(df)

    print("  → Running Peak Load Shifting …")
    df = peak_load_shifting(df)

    print("  → Computing PMV Thermal Comfort Index …")
    df = compute_pmv(df)

    # ── Savings Summary ──────────────────────────────────────────────────
    total_baseline   = (df["energy_kwh"].sum())
    total_scheduled  = (df["scheduled_energy_kwh"].sum())
    total_adjusted   = (df["adjusted_energy_kwh"].sum())
    total_saving_occ = df["saving_vs_baseline_kwh"].sum()

    peak_energy_before = df[df["is_peak_hour"] == 1]["energy_kwh"].sum()
    peak_energy_after  = df[df["is_peak_hour"] == 1]["adjusted_energy_kwh"].sum()

    summary = {
        "total_baseline_kwh"          : round(total_baseline, 2),
        "occupancy_optimised_kwh"     : round(total_scheduled, 2),
        "peak_shifted_kwh"            : round(total_adjusted, 2),
        "occupancy_saving_kwh"        : round(total_saving_occ, 2),
        "occupancy_saving_pct"        : round(100 * total_saving_occ / total_baseline, 2),
        "peak_energy_before_kwh"      : round(peak_energy_before, 2),
        "peak_energy_after_kwh"       : round(peak_energy_after, 2),
        "peak_saving_kwh"             : round(peak_energy_before - peak_energy_after, 2),
        "precool_events"              : int(df["precool_active"].sum()),
        "dehumidify_events"           : int(df["dehumidify"].sum()),
        "comfort_distribution"        : df["comfort_status"].value_counts().to_dict(),
    }

    return df, summary
