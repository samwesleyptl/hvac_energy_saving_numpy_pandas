"""
HVAC Data Generator
====================
Generates realistic dummy sensor data for HVAC system simulation.
Includes: outside weather, room temperature, humidity, energy usage.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# ── Reproducibility ─────────────────────────────────────────────────────────
np.random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
HOURS_IN_DAY    = 24
DAYS            = 30          # 30 days of data
N_SAMPLES       = HOURS_IN_DAY * DAYS    # hourly readings
ROOMS           = ["Living Room", "Bedroom 1", "Bedroom 2", "Kitchen", "Office"]
N_ROOMS         = len(ROOMS)


def generate_outdoor_weather(n: int) -> pd.DataFrame:
    """
    Simulates realistic outdoor weather conditions over n hours.
    Uses sinusoidal patterns for temperature and humidity.
    """
    # Time index (hourly)
    start = datetime(2024, 6, 1, 0, 0, 0)
    timestamps = [start + timedelta(hours=i) for i in range(n)]
    hour_of_day = np.array([ts.hour for ts in timestamps])
    day_of_year = np.array([ts.timetuple().tm_yday for ts in timestamps])

    # Outdoor temp: seasonal baseline + daily swing + Gaussian noise
    seasonal_baseline = 28 + 8 * np.sin(2 * np.pi * (day_of_year - 80) / 365)  # °C
    daily_swing       = 7 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)          # peaks at 18:00
    noise             = np.random.normal(0, 0.8, n)
    outdoor_temp      = np.clip(seasonal_baseline + daily_swing + noise, -5, 48)

    # Relative humidity (%): inversely correlated with temperature
    humidity_base  = 65 - 0.5 * (outdoor_temp - 20)
    humidity_noise = np.random.normal(0, 3, n)
    humidity       = np.clip(humidity_base + humidity_noise, 20, 100)

    # Wind speed (km/h): log-normal
    wind_speed = np.clip(np.random.lognormal(mean=2.5, sigma=0.6, size=n), 0, 80)

    # Solar irradiance (W/m²): zero at night, sine curve during day
    solar_raw  = np.maximum(0, 900 * np.sin(np.pi * (hour_of_day - 6) / 12))
    cloud_factor = np.clip(np.random.uniform(0.3, 1.0, n), 0, 1)
    solar_irradiance = solar_raw * cloud_factor

    df = pd.DataFrame({
        "timestamp"        : timestamps,
        "outdoor_temp_c"   : np.round(outdoor_temp, 2),
        "outdoor_humidity_pct": np.round(humidity, 2),
        "wind_speed_kmh"   : np.round(wind_speed, 2),
        "solar_irradiance_wm2": np.round(solar_irradiance, 2),
    })
    return df


def generate_room_data(outdoor_df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulates room-level temperature, humidity, occupancy,
    HVAC setpoint and energy consumption per room.
    """
    frames = []
    n = len(outdoor_df)
    hour_of_day = outdoor_df["timestamp"].dt.hour.values
    outdoor_temp = outdoor_df["outdoor_temp_c"].values

    for room in ROOMS:
        # Room thermal lag from outdoor (rooms heat up slower)
        thermal_lag   = np.convolve(outdoor_temp, np.ones(4) / 4, mode="same")
        interior_noise = np.random.normal(0, 0.5, n)

        # Room temp: thermal lag + offset per room type + noise
        room_offset = {
            "Living Room": 0.5,
            "Bedroom 1"  : -0.5,
            "Bedroom 2"  : -1.0,
            "Kitchen"    : 2.5,   # cooking heat gain
            "Office"     : 1.0,   # equipment heat gain
        }
        room_temp = thermal_lag + room_offset.get(room, 0) + interior_noise

        # Occupancy: work hours for office, evenings for living room etc.
        occupancy = _generate_occupancy(room, hour_of_day, n)

        # HVAC setpoint (°C): 22 when occupied, 26 when unoccupied (eco mode)
        setpoint = np.where(occupancy == 1, 22.0, 26.0)

        # Room humidity (%): correlated with outdoor + occupancy effect
        room_humidity = outdoor_df["outdoor_humidity_pct"].values * 0.7 + \
                        np.random.normal(10, 2, n) + occupancy * 3
        room_humidity = np.clip(room_humidity, 30, 90)

        # Energy consumed (kWh): proportional to temp difference from setpoint
        temp_diff   = np.abs(room_temp - setpoint)
        base_power  = np.where(occupancy == 1, 1.8, 0.5)   # kW
        energy_kwh  = base_power * (1 + 0.1 * temp_diff) + np.random.normal(0, 0.05, n)
        energy_kwh  = np.clip(energy_kwh, 0, 5)

        # HVAC mode: cooling or heating
        hvac_mode = np.where(room_temp > setpoint, "cooling", "heating")

        room_df = pd.DataFrame({
            "timestamp"        : outdoor_df["timestamp"].values,
            "room"             : room,
            "room_temp_c"      : np.round(room_temp, 2),
            "room_humidity_pct": np.round(room_humidity, 2),
            "setpoint_c"       : setpoint,
            "occupancy"        : occupancy,
            "hvac_mode"        : hvac_mode,
            "energy_kwh"       : np.round(energy_kwh, 4),
        })
        frames.append(room_df)

    return pd.concat(frames, ignore_index=True)


def _generate_occupancy(room: str, hour_of_day: np.ndarray, n: int) -> np.ndarray:
    """Rule-based occupancy schedule per room type."""
    occ = np.zeros(n, dtype=int)
    if room == "Office":
        occ = np.where((hour_of_day >= 9) & (hour_of_day < 18), 1, 0)
    elif room == "Living Room":
        occ = np.where(((hour_of_day >= 7) & (hour_of_day < 9)) |
                       ((hour_of_day >= 18) & (hour_of_day < 23)), 1, 0)
    elif room in ("Bedroom 1", "Bedroom 2"):
        occ = np.where((hour_of_day >= 22) | (hour_of_day < 7), 1, 0)
    elif room == "Kitchen":
        occ = np.where(((hour_of_day >= 7) & (hour_of_day < 9)) |
                       ((hour_of_day >= 12) & (hour_of_day < 13)) |
                       ((hour_of_day >= 18) & (hour_of_day < 20)), 1, 0)
    # Add random variation (~10%)
    flip = np.random.choice([0, 1], size=n, p=[0.9, 0.1])
    return np.clip(occ ^ flip, 0, 1)


def save_data(out_dir: str = "data") -> None:
    os.makedirs(out_dir, exist_ok=True)

    print("[*] Generating outdoor weather data ...")
    outdoor_df = generate_outdoor_weather(N_SAMPLES)

    print("[*] Generating room sensor data ...")
    room_df = generate_room_data(outdoor_df)

    # Merge for combined dataset
    combined = room_df.merge(outdoor_df, on="timestamp", how="left")

    outdoor_path  = os.path.join(out_dir, "outdoor_weather.csv")
    room_path     = os.path.join(out_dir, "room_sensors.csv")
    combined_path = os.path.join(out_dir, "hvac_combined.csv")

    outdoor_df.to_csv(outdoor_path,  index=False)
    room_df.to_csv(room_path,        index=False)
    combined.to_csv(combined_path,   index=False)

    print(f"[OK] Saved: {outdoor_path}  ({len(outdoor_df):,} rows)")
    print(f"[OK] Saved: {room_path}     ({len(room_df):,} rows)")
    print(f"[OK] Saved: {combined_path} ({len(combined):,} rows)")
    return outdoor_df, room_df, combined


if __name__ == "__main__":
    save_data()
