#!/usr/bin/env python3
"""
Childcare time distributions: 2003–07 vs 2020–24.

6-panel grid (rows=fathers/mothers, cols=time windows):
  Weekday 6AM–9AM  |  Weekday 4PM–12AM  |  Weekend all hours

Each panel: overlaid density curves for the two eras.

Universe: employed parents of own HH child <6, ages 25–54.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import gaussian_kde
from pathlib import Path

DATA = Path("/Users/andersknospe/Desktop/Claude/ATUS/multiyear_2003_2024")
OUT = Path("/Users/andersknospe/Desktop/Claude/ATUS/charts")
OUT.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

print("Loading data...")
resp = pd.read_csv(DATA / "atusresp-0324/atusresp_0324.dat",
                   usecols=["TUCASEID", "TULINENO", "TUYEAR", "TUDIARYDAY", "TUFNWGTP"])
rost = pd.read_csv(DATA / "atusrost-0324/atusrost_0324.dat")
act  = pd.read_csv(DATA / "atusact-0324/atusact_0324.dat")
cps  = pd.read_csv(DATA / "atuscps-0324/atuscps_0324.dat",
                   usecols=["TUCASEID", "TULINENO", "PRTAGE", "PESEX", "PEMLR"])

parents_of_young = set(
    rost[(rost["TERRP"] == 22) & (rost["TEAGE"] < 6)]["TUCASEID"].unique()
)

df = resp.merge(cps, on=["TUCASEID", "TULINENO"], how="left")
df = df[
    (df["PRTAGE"] >= 25) & (df["PRTAGE"] <= 54) &
    (df["PEMLR"].isin([1, 2])) &
    (df["TUCASEID"].isin(parents_of_young))
].copy()

print(f"  Total parents: {len(df):,}")

# ══════════════════════════════════════════════════════════════════════════════
# CHILDCARE ACTIVITIES — compute minute-level presence
# ══════════════════════════════════════════════════════════════════════════════

act_cc = act[act["TRTIER1P"] == 3].copy()

def time_to_diary_minute(time_str):
    parts = time_str.split(":")
    return (int(parts[0]) * 60 + int(parts[1]) - 240) % 1440

print("  Computing start minutes...")
act_cc["start_min"] = act_cc["TUSTARTTIM"].apply(time_to_diary_minute)

# ══════════════════════════════════════════════════════════════════════════════
# TIME WINDOWS (in diary minutes, where 0 = 4AM)
# ══════════════════════════════════════════════════════════════════════════════

# Diary minute 0 = 4:00 AM
# 6AM = minute 120, 9AM = minute 300
# 4PM = minute 720, midnight = minute 1200
# Weekend: all 1440 minutes

WINDOWS = {
    "Weekday 6AM–9AM": {
        "start": 120,   # 6AM
        "end": 300,      # 9AM
        "max_minutes": 180,
        "weekday_only": True,
    },
    "Weekday 4PM–12AM": {
        "start": 720,   # 4PM
        "end": 1200,     # midnight
        "max_minutes": 480,
        "weekday_only": True,
    },
    "Weekend, all hours": {
        "start": 0,
        "end": 1440,
        "max_minutes": 1440,
        "weekday_only": False,  # weekend only
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE PER-PERSON CHILDCARE IN EACH WINDOW
# ══════════════════════════════════════════════════════════════════════════════

print("  Computing per-person childcare in each window...")

def compute_cc_in_window(person_ids, act_cc_df, win_start, win_end):
    """
    For each person, compute total childcare minutes that fall within
    [win_start, win_end) diary minutes.
    """
    asub = act_cc_df[act_cc_df["TUCASEID"].isin(person_ids)].copy()

    result = {}
    for caseid, start, dur in asub[["TUCASEID", "start_min", "TUACTDUR24"]].values:
        start, dur = int(start), int(dur)
        end = start + dur

        # Count overlap with window
        if end <= 1440:
            overlap = max(0, min(end, win_end) - max(start, win_start))
        else:
            # Activity wraps around midnight (4AM boundary)
            # Part 1: start to 1440
            o1 = max(0, min(1440, win_end) - max(start, win_start))
            # Part 2: 0 to (end - 1440)
            wrap_end = end - 1440
            o2 = max(0, min(wrap_end, win_end) - max(0, win_start))
            overlap = max(0, o1) + max(0, o2)

        if overlap > 0:
            result[caseid] = result.get(caseid, 0) + overlap

    return result


# ══════════════════════════════════════════════════════════════════════════════
# BUILD DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════════════

# TUDIARYDAY: 1=Sun, 2=Mon, ..., 6=Fri, 7=Sat
WEEKDAYS = {2, 3, 4, 5, 6}
WEEKENDS = {1, 7}

def get_distribution(parent_df, act_cc_df, window_key):
    """Return (values, weights) arrays for the childcare distribution."""
    win = WINDOWS[window_key]

    if win["weekday_only"]:
        sub = parent_df[parent_df["TUDIARYDAY"].isin(WEEKDAYS)]
    else:
        sub = parent_df[parent_df["TUDIARYDAY"].isin(WEEKENDS)]

    ids = set(sub["TUCASEID"].values)
    cc_map = compute_cc_in_window(ids, act_cc_df, win["start"], win["end"])

    values = []
    weights = []
    for _, row in sub.iterrows():
        cid = row["TUCASEID"]
        values.append(cc_map.get(cid, 0))
        weights.append(row["TUFNWGTP"])

    return np.array(values, dtype=float), np.array(weights, dtype=float)


def weighted_kde(values, weights, grid, bw=8):
    """Compute weighted kernel density estimate on a grid."""
    # Replicate data points proportional to weights for KDE
    # Normalize weights to act as frequency weights
    w_norm = weights / weights.sum() * len(weights)

    # Use scipy's gaussian_kde with weighted data
    if len(values) == 0 or values.max() == values.min() == 0:
        return np.zeros_like(grid)

    try:
        kde = gaussian_kde(values, weights=w_norm, bw_method=bw / values.std()
                           if values.std() > 0 else 0.1)
        return kde(grid)
    except Exception:
        return np.zeros_like(grid)


# ══════════════════════════════════════════════════════════════════════════════
# PLOT
# ══════════════════════════════════════════════════════════════════════════════

BG = "#F5F0EB"
COLOR_EARLY = "#8899AA"   # muted gray-blue
COLOR_LATE  = "#E03030"   # bold red

fig, axes = plt.subplots(2, 3, figsize=(20, 11))

gender_labels = ["Fathers", "Mothers"]
gender_filters = [1, 2]
window_keys = list(WINDOWS.keys())

for row_idx, (gender_label, sex_code) in enumerate(zip(gender_labels, gender_filters)):
    parent_df = df[df["PESEX"] == sex_code]

    for col_idx, win_key in enumerate(window_keys):
        ax = axes[row_idx, col_idx]
        win = WINDOWS[win_key]

        # Early era
        early_df = parent_df[(parent_df["TUYEAR"] >= 2003) & (parent_df["TUYEAR"] <= 2007)]
        vals_e, wts_e = get_distribution(early_df, act_cc, win_key)

        # Late era
        late_df = parent_df[(parent_df["TUYEAR"] >= 2020) & (parent_df["TUYEAR"] <= 2024)]
        vals_l, wts_l = get_distribution(late_df, act_cc, win_key)

        # Print stats
        avg_e = np.average(vals_e, weights=wts_e) if len(vals_e) > 0 else 0
        avg_l = np.average(vals_l, weights=wts_l) if len(vals_l) > 0 else 0
        zero_e = np.average(vals_e == 0, weights=wts_e) * 100 if len(vals_e) > 0 else 0
        zero_l = np.average(vals_l == 0, weights=wts_l) * 100 if len(vals_l) > 0 else 0

        # Weighted std
        std_e = np.sqrt(np.average((vals_e - avg_e)**2, weights=wts_e)) if len(vals_e) > 0 else 0
        std_l = np.sqrt(np.average((vals_l - avg_l)**2, weights=wts_l)) if len(vals_l) > 0 else 0

        print(f"\n  {gender_label}, {win_key}:")
        print(f"    2003–07: n={len(vals_e):,}, mean={avg_e:.0f} min, "
              f"sd={std_e:.0f}, zero={zero_e:.0f}%")
        print(f"    2020–24: n={len(vals_l):,}, mean={avg_l:.0f} min, "
              f"sd={std_l:.0f}, zero={zero_l:.0f}%")

        # Grid for KDE
        x_max = win["max_minutes"]
        # Cap the display at a reasonable range
        display_max = min(x_max, max(
            np.percentile(vals_e, 99) if len(vals_e) > 0 else 60,
            np.percentile(vals_l, 99) if len(vals_l) > 0 else 60,
        ) * 1.3)
        display_max = max(display_max, 30)  # at least 30 min
        grid = np.linspace(0, display_max, 500)

        # Bandwidth proportional to window size
        bw = max(5, display_max * 0.04)

        density_e = weighted_kde(vals_e, wts_e, grid, bw=bw)
        density_l = weighted_kde(vals_l, wts_l, grid, bw=bw)

        # Plot densities
        ax.fill_between(grid, density_e, alpha=0.25, color=COLOR_EARLY, linewidth=0)
        ax.plot(grid, density_e, color=COLOR_EARLY, linewidth=2.2, alpha=0.9,
                label=f"2003–07")
        ax.fill_between(grid, density_l, alpha=0.25, color=COLOR_LATE, linewidth=0)
        ax.plot(grid, density_l, color=COLOR_LATE, linewidth=2.2, alpha=0.9,
                label=f"2020–24")

        # Vertical mean lines
        # Find density at mean for positioning
        ax.axvline(avg_e, color=COLOR_EARLY, linewidth=1.2, linestyle="--", alpha=0.6)
        ax.axvline(avg_l, color=COLOR_LATE, linewidth=1.2, linestyle="--", alpha=0.6)

        # Annotate means
        y_top = max(density_e.max(), density_l.max()) if max(density_e.max(), density_l.max()) > 0 else 1
        ax.text(avg_e, y_top * 0.92, f"  {avg_e:.0f}m",
                fontsize=9, color=COLOR_EARLY, fontweight="bold", va="top")
        ax.text(avg_l, y_top * 0.82, f"  {avg_l:.0f}m",
                fontsize=9, color=COLOR_LATE, fontweight="bold", va="top")

        # Panel title
        ax.set_title(f"{gender_label}, {win_key}", fontsize=13, fontweight="bold",
                     loc="left", pad=8)

        # Stats annotation
        ax.text(0.97, 0.95,
                f"Zero: {zero_e:.0f}% → {zero_l:.0f}%\n"
                f"SD: {std_e:.0f} → {std_l:.0f}",
                transform=ax.transAxes, fontsize=9, color="#888888",
                ha="right", va="top", linespacing=1.5)

        # X axis
        ax.set_xlabel("Childcare minutes", fontsize=10, color="#888888")
        ax.set_xlim(0, display_max)

        # Y axis — hide since density units aren't meaningful
        ax.set_ylabel("Density" if col_idx == 0 else "", fontsize=10, color="#888888")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(lambda v, _: "")

        # Style
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.5); ax.spines["left"].set_color("#CCCCCC")
        ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#CCCCCC")
        ax.grid(axis="y", alpha=0.15, linewidth=0.5)
        ax.tick_params(axis="both", length=0)
        ax.set_facecolor(BG)

        if row_idx == 0 and col_idx == 0:
            ax.legend(fontsize=10, frameon=True, framealpha=0.85,
                      edgecolor="#CCCCCC", fancybox=False, loc="upper right")

# Suptitle
fig.suptitle("The shifting distribution of childcare time",
             fontsize=22, fontweight="bold", y=0.99)
fig.text(0.5, 0.955,
         "Density of total childcare minutes per parent in each time window, "
         "2003–07 (blue) vs 2020–24 (red)",
         fontsize=12, color="#888888", ha="center")

# Source
fig.text(0.04, 0.005,
         "Source: ATUS, employed parents of own HH child <6, ages 25–54. "
         "Dashed lines = weighted means. SD = weighted standard deviation.",
         fontsize=10, color="#999999")

fig.patch.set_facecolor(BG)
plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.94])
plt.savefig(OUT / "childcare_distributions.png", dpi=150, bbox_inches="tight", facecolor=BG)
print("\n  ✓ childcare_distributions.png")
plt.close()
print("Done!")
