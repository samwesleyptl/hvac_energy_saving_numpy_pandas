# -*- coding: utf-8 -*-
"""
HVAC Dashboard — Matplotlib Visualizations
============================================
Generates a rich multi-panel report saved to reports/hvac_dashboard.png
Panels:
  1. Outdoor Temp & Solar Irradiance (30-day trend)
  2. Room Temperature vs Setpoint (per room)
  3. Hourly Energy Heatmap (rooms × hours)
  4. Energy Saving: Baseline vs Optimised
  5. Humidity Distribution (violin plots)
  6. Occupancy vs Energy Scatter
  7. PMV Comfort Distribution (pie chart)
  8. Correlation Heatmap
  9. Rolling Average Energy (all rooms)
 10. Daily CDD vs Total Energy
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import os
import warnings
warnings.filterwarnings("ignore")

# ── Palette ──────────────────────────────────────────────────────────────────
COLORS = {
    "bg"       : "#0D1117",
    "panel"    : "#161B22",
    "border"   : "#30363D",
    "accent1"  : "#58A6FF",   # blue
    "accent2"  : "#F78166",   # coral
    "accent3"  : "#3FB950",   # green
    "accent4"  : "#D2A8FF",   # purple
    "accent5"  : "#FFA657",   # amber
    "text"     : "#E6EDF3",
    "subtext"  : "#8B949E",
}

ROOM_COLORS = {
    "Living Room": "#58A6FF",
    "Bedroom 1"  : "#D2A8FF",
    "Bedroom 2"  : "#F78166",
    "Kitchen"    : "#FFA657",
    "Office"     : "#3FB950",
}

# ── Helper ────────────────────────────────────────────────────────────────────
def _style_ax(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["subtext"], labelsize=8)
    ax.spines["bottom"].set_color(COLORS["border"])
    ax.spines["left"].set_color(COLORS["border"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, color=COLORS["text"], fontsize=9, fontweight="bold", pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, color=COLORS["subtext"], fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=COLORS["subtext"], fontsize=8)
    ax.tick_params(axis="x", colors=COLORS["subtext"])
    ax.tick_params(axis="y", colors=COLORS["subtext"])


def generate_dashboard(combined_df: pd.DataFrame,
                       daily_df: pd.DataFrame,
                       hourly_df: pd.DataFrame,
                       room_stats: pd.DataFrame,
                       corr_matrix: pd.DataFrame,
                       kpis: dict,
                       out_dir: str = "reports") -> None:

    os.makedirs(out_dir, exist_ok=True)
    combined_df = combined_df.copy()
    combined_df["timestamp"] = pd.to_datetime(combined_df["timestamp"])

    plt.rcParams.update({
        "font.family"      : "DejaVu Sans",
        "text.color"       : COLORS["text"],
        "axes.labelcolor"  : COLORS["subtext"],
        "xtick.color"      : COLORS["subtext"],
        "ytick.color"      : COLORS["subtext"],
        "figure.facecolor" : COLORS["bg"],
        "axes.facecolor"   : COLORS["panel"],
        "grid.color"       : COLORS["border"],
        "grid.alpha"       : 0.4,
    })

    fig = plt.figure(figsize=(22, 26), facecolor=COLORS["bg"])
    gs  = gridspec.GridSpec(5, 4, figure=fig,
                            hspace=0.52, wspace=0.38,
                            left=0.05, right=0.97,
                            top=0.95, bottom=0.03)

    # ── Title Bar ────────────────────────────────────────────────────────────
    fig.text(0.5, 0.975, "🌡  HVAC Energy Management Dashboard",
             ha="center", va="center", fontsize=20, fontweight="bold",
             color=COLORS["text"])
    fig.text(0.5, 0.963,
             f"30-Day Analysis  |  {kpis['total_rooms_monitored']} Rooms  |  "
             f"Total Energy: {kpis['total_energy_kwh']:,.1f} kWh  |  "
             f"Occupancy Rate: {kpis['occupancy_rate_pct']}%  |  "
             f"Comfort Compliance: {kpis.get('comfort_compliance_pct', '—')}%",
             ha="center", va="center", fontsize=10, color=COLORS["subtext"])

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 1 — Outdoor Temperature & Solar Irradiance (full width)
    # ─────────────────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :3])
    _style_ax(ax1, "Outdoor Temperature & Solar Irradiance (30-Day)",
              ylabel="Temp (°C) / Irradiance (W/m²)")

    outdoor_hourly = combined_df.drop_duplicates("timestamp").sort_values("timestamp")
    ax1.fill_between(outdoor_hourly["timestamp"], outdoor_hourly["outdoor_temp_c"],
                     alpha=0.25, color=COLORS["accent2"])
    ax1.plot(outdoor_hourly["timestamp"], outdoor_hourly["outdoor_temp_c"],
             color=COLORS["accent2"], lw=1.2, label="Outdoor Temp (°C)")

    ax1b = ax1.twinx()
    ax1b.fill_between(outdoor_hourly["timestamp"],
                      outdoor_hourly["solar_irradiance_wm2"],
                      alpha=0.15, color=COLORS["accent5"])
    ax1b.plot(outdoor_hourly["timestamp"], outdoor_hourly["solar_irradiance_wm2"],
              color=COLORS["accent5"], lw=0.8, alpha=0.7, label="Solar Irradiance (W/m²)")
    ax1b.tick_params(colors=COLORS["subtext"], labelsize=8)
    ax1b.spines["right"].set_color(COLORS["border"])
    ax1b.spines["top"].set_visible(False)
    ax1b.set_ylabel("Solar Irradiance (W/m²)", color=COLORS["subtext"], fontsize=8)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               facecolor=COLORS["panel"], edgecolor=COLORS["border"],
               labelcolor=COLORS["text"], fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 2 — KPI Cards (top-right column)
    # ─────────────────────────────────────────────────────────────────────────
    ax_kpi = fig.add_subplot(gs[0, 3])
    ax_kpi.set_facecolor(COLORS["panel"])
    ax_kpi.axis("off")
    ax_kpi.set_title("Key Performance Indicators", color=COLORS["text"],
                     fontsize=9, fontweight="bold", pad=6)

    kpi_items = [
        ("⚡ Total Energy",     f"{kpis['total_energy_kwh']:,.1f} kWh",  COLORS["accent1"]),
        ("💰 Occupancy Saving", f"{kpis.get('occupancy_saving_pct', 0):.1f}%", COLORS["accent3"]),
        ("🔝 Peak Saved",       f"{kpis.get('peak_saving_kwh', 0):.1f} kWh", COLORS["accent5"]),
        ("🌡 Avg Room Temp",   f"{kpis['avg_room_temp_c']} °C",          COLORS["accent2"]),
        ("💧 Avg Humidity",    f"{kpis['avg_room_humidity_pct']} %",      COLORS["accent4"]),
        ("❄ Cooling Mode",    f"{kpis['cooling_mode_pct']} %",           COLORS["accent1"]),
        ("🔥 Heating Mode",   f"{kpis['heating_mode_pct']} %",           COLORS["accent2"]),
    ]
    for i, (label, value, color) in enumerate(kpi_items):
        y = 0.92 - i * 0.135
        ax_kpi.text(0.05, y, label, transform=ax_kpi.transAxes,
                    fontsize=8, color=COLORS["subtext"])
        ax_kpi.text(0.95, y, value, transform=ax_kpi.transAxes,
                    fontsize=9, fontweight="bold", color=color, ha="right")
        # Draw separator line in axes coordinates
        ax_kpi.plot([0.05, 0.95], [y - 0.05, y - 0.05],
                    transform=ax_kpi.transAxes,
                    color=COLORS["border"], lw=0.5, clip_on=False)

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 3 — Room Temp vs Setpoint (line chart per room)
    # ─────────────────────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    _style_ax(ax3, "Room Temperature vs Setpoint (First 7 Days)",
              ylabel="Temperature (°C)")

    cutoff = combined_df["timestamp"].min() + pd.Timedelta(days=7)
    for room, color in ROOM_COLORS.items():
        rdf = combined_df[(combined_df["room"] == room) &
                          (combined_df["timestamp"] <= cutoff)]
        ax3.plot(rdf["timestamp"], rdf["room_temp_c"],
                 color=color, lw=1.1, alpha=0.85, label=room)

    # Shaded comfort zone
    ax3.axhspan(20, 26, alpha=0.08, color=COLORS["accent3"], label="Comfort Zone")
    ax3.legend(facecolor=COLORS["panel"], edgecolor=COLORS["border"],
               labelcolor=COLORS["text"], fontsize=7, ncol=2, loc="upper right")
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 4 — Hourly Energy Heatmap
    # ─────────────────────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2:])
    _style_ax(ax4, "Avg Energy by Room & Hour of Day (kWh)")

    pivot = combined_df.groupby(
        ["room", combined_df["timestamp"].dt.hour]
    )["energy_kwh"].mean().unstack(fill_value=0)

    cmap = LinearSegmentedColormap.from_list(
        "hvac", ["#0D1117", "#1F6FEB", "#58A6FF", "#F78166", "#FF4444"]
    )
    im = ax4.imshow(pivot.values, cmap=cmap, aspect="auto", interpolation="nearest")
    ax4.set_yticks(range(len(pivot.index)))
    ax4.set_yticklabels(pivot.index, color=COLORS["text"], fontsize=8)
    ax4.set_xticks(range(0, 24, 3))
    ax4.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)],
                        color=COLORS["subtext"], fontsize=7)
    ax4.set_xlabel("Hour of Day", color=COLORS["subtext"], fontsize=8)
    cbar = fig.colorbar(im, ax=ax4, pad=0.02)
    cbar.ax.tick_params(labelcolor=COLORS["subtext"], labelsize=7)
    cbar.set_label("kWh", color=COLORS["subtext"], fontsize=7)

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 5 — Baseline vs Optimised Energy (bar chart)
    # ─────────────────────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :2])
    _style_ax(ax5, "Daily Energy: Baseline vs Occupancy-Optimised",
              ylabel="Energy (kWh)")

    daily_agg = combined_df.groupby(
        combined_df["timestamp"].dt.date
    ).agg(
        baseline   = ("energy_kwh",           "sum"),
        optimised  = ("scheduled_energy_kwh", "sum") if "scheduled_energy_kwh" in combined_df.columns
                      else ("energy_kwh", "sum"),
    ).reset_index()

    x = np.arange(len(daily_agg))
    ax5.bar(x - 0.2, daily_agg["baseline"],  width=0.38,
            color=COLORS["accent2"], alpha=0.85, label="Baseline")
    ax5.bar(x + 0.2, daily_agg["optimised"], width=0.38,
            color=COLORS["accent3"], alpha=0.85, label="Optimised")
    ax5.set_xticks(x[::5])
    ax5.set_xticklabels(daily_agg["timestamp"].iloc[::5], fontsize=7,
                        color=COLORS["subtext"], rotation=30)
    ax5.legend(facecolor=COLORS["panel"], edgecolor=COLORS["border"],
               labelcolor=COLORS["text"], fontsize=8)
    ax5.grid(True, axis="y", alpha=0.3)

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 6 — Humidity Distribution (box plot)
    # ─────────────────────────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2:])
    _style_ax(ax6, "Room Humidity Distribution (%)", ylabel="Humidity (%)")

    rooms_list  = list(ROOM_COLORS.keys())
    hum_data    = [combined_df[combined_df["room"] == r]["room_humidity_pct"].values
                   for r in rooms_list]

    bp = ax6.boxplot(hum_data, patch_artist=True, notch=True,
                     medianprops=dict(color=COLORS["text"], lw=2),
                     whiskerprops=dict(color=COLORS["border"]),
                     capprops=dict(color=COLORS["border"]),
                     flierprops=dict(marker="o", markersize=2,
                                     color=COLORS["subtext"], alpha=0.4))

    for patch, (room, color) in zip(bp["boxes"], ROOM_COLORS.items()):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax6.set_xticklabels([r.replace(" ", "\n") for r in rooms_list],
                        fontsize=8, color=COLORS["text"])
    ax6.axhspan(COMFORT_HUM_MIN := 30, COMFORT_HUM_MAX := 60,
                alpha=0.08, color=COLORS["accent3"])
    ax6.grid(True, axis="y", alpha=0.3)

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 7 — PMV Comfort Pie
    # ─────────────────────────────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[3, 0])
    ax7.set_facecolor(COLORS["panel"])
    ax7.set_title("PMV Comfort Distribution", color=COLORS["text"],
                  fontsize=9, fontweight="bold", pad=6)

    if "comfort_status" in combined_df.columns:
        comfort_counts = combined_df["comfort_status"].value_counts()
        pie_colors = ["#3FB950", "#58A6FF", "#FFA657", "#F78166", "#D2A8FF"]
        wedges, texts, autotexts = ax7.pie(
            comfort_counts.values,
            labels=comfort_counts.index,
            colors=pie_colors[:len(comfort_counts)],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": COLORS["text"], "fontsize": 7},
            wedgeprops={"edgecolor": COLORS["bg"], "linewidth": 1.5},
        )
        for at in autotexts:
            at.set_color(COLORS["bg"])
            at.set_fontsize(7)
            at.set_fontweight("bold")
    else:
        ax7.text(0.5, 0.5, "PMV data\nnot available", transform=ax7.transAxes,
                 ha="center", va="center", color=COLORS["subtext"])

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 8 — Occupancy vs Energy Scatter
    # ─────────────────────────────────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[3, 1])
    _style_ax(ax8, "Occupancy vs Energy", "Occupancy (0/1)", "Energy (kWh)")

    for room, color in ROOM_COLORS.items():
        rdf = combined_df[combined_df["room"] == room].sample(
            min(300, len(combined_df[combined_df["room"] == room])), random_state=1
        )
        ax8.scatter(rdf["occupancy"] + np.random.uniform(-0.1, 0.1, len(rdf)),
                    rdf["energy_kwh"], alpha=0.35, s=8,
                    color=color, label=room)

    ax8.set_xticks([0, 1])
    ax8.set_xticklabels(["Unoccupied", "Occupied"], color=COLORS["subtext"], fontsize=8)
    ax8.grid(True, alpha=0.3)

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 9 — Correlation Heatmap
    # ─────────────────────────────────────────────────────────────────────────
    ax9 = fig.add_subplot(gs[3, 2:])
    _style_ax(ax9, "Sensor Correlation Matrix")

    corr_vals = corr_matrix.values
    labels    = [l.replace("_", "\n") for l in corr_matrix.columns]
    cmap_corr = LinearSegmentedColormap.from_list(
        "corr", ["#F78166", "#161B22", "#58A6FF"]
    )
    im9 = ax9.imshow(corr_vals, cmap=cmap_corr, vmin=-1, vmax=1, aspect="auto")
    ax9.set_xticks(range(len(labels)))
    ax9.set_yticks(range(len(labels)))
    ax9.set_xticklabels(labels, fontsize=6.5, color=COLORS["subtext"], rotation=45, ha="right")
    ax9.set_yticklabels(labels, fontsize=6.5, color=COLORS["subtext"])

    for i in range(len(corr_vals)):
        for j in range(len(corr_vals)):
            val = corr_vals[i, j]
            ax9.text(j, i, f"{val:.2f}", ha="center", va="center",
                     fontsize=6, color=COLORS["text"] if abs(val) < 0.5 else COLORS["bg"],
                     fontweight="bold")

    cbar9 = fig.colorbar(im9, ax=ax9, pad=0.02, shrink=0.8)
    cbar9.ax.tick_params(labelcolor=COLORS["subtext"], labelsize=7)

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 10 — Rolling Average Energy per Room
    # ─────────────────────────────────────────────────────────────────────────
    ax10 = fig.add_subplot(gs[4, :2])
    _style_ax(ax10, "4-Hour Rolling Average Energy per Room",
              ylabel="Energy kWh (rolling avg)")

    roll_col = "energy_kwh_rolling4h"
    if roll_col not in combined_df.columns:
        roll_col = "energy_kwh"

    for room, color in ROOM_COLORS.items():
        rdf = combined_df[combined_df["room"] == room].sort_values("timestamp")
        ax10.plot(rdf["timestamp"], rdf[roll_col],
                  color=color, lw=1.1, alpha=0.85, label=room)

    ax10.legend(facecolor=COLORS["panel"], edgecolor=COLORS["border"],
                labelcolor=COLORS["text"], fontsize=7, ncol=3)
    ax10.grid(True, alpha=0.3)
    ax10.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))

    # ─────────────────────────────────────────────────────────────────────────
    # Panel 11 — Daily CDD vs Total Energy
    # ─────────────────────────────────────────────────────────────────────────
    ax11 = fig.add_subplot(gs[4, 2:])
    _style_ax(ax11, "Daily Cooling Degree Days vs Total Energy",
              "Cooling Degree Days (CDD)", "Total Energy (kWh)")

    ax11.scatter(daily_df["CDD"], daily_df["total_energy_kwh"],
                 c=daily_df["avg_outdoor_temp_c"], cmap="plasma",
                 s=60, alpha=0.8, edgecolors=COLORS["border"], lw=0.5)

    # Trend line
    if len(daily_df) > 2:
        z   = np.polyfit(daily_df["CDD"], daily_df["total_energy_kwh"], 1)
        p   = np.poly1d(z)
        xs  = np.linspace(daily_df["CDD"].min(), daily_df["CDD"].max(), 100)
        ax11.plot(xs, p(xs), color=COLORS["accent1"], lw=1.5,
                  linestyle="--", label=f"Trend (slope={z[0]:.1f})")
        ax11.legend(facecolor=COLORS["panel"], edgecolor=COLORS["border"],
                    labelcolor=COLORS["text"], fontsize=8)

    sm = plt.cm.ScalarMappable(cmap="plasma",
                                norm=plt.Normalize(daily_df["avg_outdoor_temp_c"].min(),
                                                   daily_df["avg_outdoor_temp_c"].max()))
    sm.set_array([])
    cbar11 = fig.colorbar(sm, ax=ax11, pad=0.02, shrink=0.8)
    cbar11.set_label("Avg Outdoor Temp (°C)", color=COLORS["subtext"], fontsize=7)
    cbar11.ax.tick_params(labelcolor=COLORS["subtext"], labelsize=7)
    ax11.grid(True, alpha=0.3)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(out_dir, "hvac_dashboard.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    print("[OK] Dashboard saved: " + out_path)
    return out_path
