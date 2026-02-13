#!/usr/bin/env python3
"""
Childcare time-of-day by quartile of total childcare.

4-panel grid:
  Fathers 2003–07   |  Fathers 2020–24
  Mothers 2003–07   |  Mothers 2020–24

Within each panel: lines for bottom 25%, 25–50%, 50–75%, top 25%
of parents ranked by their total daily childcare minutes.

Universe: employed parents of own HH child <6, ages 25–54, ALL days.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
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
    # ALL days — no weekday filter
].copy()

fathers = df[df["PESEX"] == 1]
mothers = df[df["PESEX"] == 2]
print(f"  Fathers: {len(fathers):,}, Mothers: {len(mothers):,}")

# ══════════════════════════════════════════════════════════════════════════════
# IDENTIFY CHILDCARE ACTIVITIES
# ══════════════════════════════════════════════════════════════════════════════

act_cc = act[act["TRTIER1P"] == 3].copy()  # tier1 = 3 is childcare

# Total childcare minutes per person
cc_total = act_cc.groupby("TUCASEID")["TUACTDUR24"].sum().reset_index()
cc_total.columns = ["TUCASEID", "cc_total"]

# ══════════════════════════════════════════════════════════════════════════════
# TIME CONVERSION
# ══════════════════════════════════════════════════════════════════════════════

def time_to_diary_minute(time_str):
    parts = time_str.split(":")
    return (int(parts[0]) * 60 + int(parts[1]) - 240) % 1440

print("  Computing start minutes...")
act_cc["start_min"] = act_cc["TUSTARTTIM"].apply(time_to_diary_minute)

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE QUARTILE PROFILES
# ══════════════════════════════════════════════════════════════════════════════

QUARTILE_LABELS = ["Bottom 25%", "25th–50th", "50th–75th", "Top 25%"]
QUARTILE_COLORS = ["#D4D4D4", "#F0C060", "#E88040", "#C83030"]
QUARTILE_ALPHAS = [0.7, 0.85, 0.9, 1.0]


def compute_quartile_profiles(parent_df, act_cc_df, smooth_window=40):
    """
    Split parents into quartiles by total childcare, then compute
    each quartile's average childcare rate (min/hr) by minute of day.
    """
    ids = set(parent_df["TUCASEID"].values)
    wmap = parent_df.set_index("TUCASEID")["TUFNWGTP"].to_dict()

    # Get total childcare per person (0 for those with none)
    person_cc = parent_df[["TUCASEID"]].merge(cc_total, on="TUCASEID", how="left")
    person_cc["cc_total"] = person_cc["cc_total"].fillna(0)
    person_cc["weight"] = person_cc["TUCASEID"].map(wmap)

    # Weighted quartile breakpoints
    sorted_df = person_cc.sort_values("cc_total")
    cum_w = sorted_df["weight"].cumsum()
    total_w = cum_w.iloc[-1]
    q25_val = sorted_df.loc[cum_w >= total_w * 0.25, "cc_total"].iloc[0]
    q50_val = sorted_df.loc[cum_w >= total_w * 0.50, "cc_total"].iloc[0]
    q75_val = sorted_df.loc[cum_w >= total_w * 0.75, "cc_total"].iloc[0]

    print(f"    Quartile breaks: Q25={q25_val:.0f}, Q50={q50_val:.0f}, Q75={q75_val:.0f} min")

    # Assign quartiles
    def assign_q(row):
        v = row["cc_total"]
        if v <= q25_val:   return 0
        elif v <= q50_val: return 1
        elif v <= q75_val: return 2
        else:              return 3

    person_cc["quartile"] = person_cc.apply(assign_q, axis=1)

    # Print quartile sizes
    for q in range(4):
        qsub = person_cc[person_cc["quartile"] == q]
        avg_cc = np.average(qsub["cc_total"].values, weights=qsub["weight"].values)
        print(f"    Q{q} ({QUARTILE_LABELS[q]}): n={len(qsub):,}, "
              f"avg childcare={avg_cc:.0f} min/day")

    qmap = person_cc.set_index("TUCASEID")["quartile"].to_dict()

    # Subset activities
    asub = act_cc_df[act_cc_df["TUCASEID"].isin(ids)].copy()

    # Compute minute-level rates per quartile
    profiles = np.zeros((4, 1440))  # quartile × minute
    total_weights = np.zeros((4, 1440))

    # First: total weight at each minute for each quartile (from ALL activities, not just childcare)
    # We need the denominator: total weight of people in each quartile
    # Since every person has a diary covering all 1440 minutes, the denominator
    # at each minute is the sum of weights for all people in that quartile.
    quartile_total_w = np.zeros(4)
    for cid, w in wmap.items():
        q = qmap.get(cid, 0)
        quartile_total_w[q] += w

    # Numerator: weighted childcare minutes
    for caseid, start, dur in asub[["TUCASEID", "start_min", "TUACTDUR24"]].values:
        w = wmap.get(caseid, 0)
        if w is None or w <= 0:
            continue
        q = qmap.get(caseid, 0)
        start, dur = int(start), int(dur)
        end = start + dur
        if end <= 1440:
            profiles[q, start:end] += w
        else:
            profiles[q, start:1440] += w
            profiles[q, 0:end-1440] += w

    # Convert to min/hr
    for q in range(4):
        denom = quartile_total_w[q]
        if denom > 0:
            profiles[q, :] = (profiles[q, :] / denom) * 60

    # Smooth
    ker = np.ones(smooth_window) / smooth_window
    smoothed = np.zeros_like(profiles)
    for q in range(4):
        smoothed[q, :] = np.convolve(profiles[q, :], ker, mode="same")

    return smoothed, [q25_val, q50_val, q75_val]


# ══════════════════════════════════════════════════════════════════════════════
# PLOT
# ══════════════════════════════════════════════════════════════════════════════

BG = "#F5F0EB"


def plot_panel(ax, profiles, subtitle, n_obs, quartile_breaks):
    x = np.arange(1440)

    for q in range(4):
        ax.fill_between(x, 0, profiles[q], color=QUARTILE_COLORS[q],
                        alpha=QUARTILE_ALPHAS[q] * 0.3, linewidth=0)
        ax.plot(x, profiles[q], color=QUARTILE_COLORS[q],
                linewidth=2.2, alpha=QUARTILE_ALPHAS[q],
                label=QUARTILE_LABELS[q])

    ax.set_title(subtitle, fontsize=14, fontweight="bold", loc="left", pad=8)
    ax.text(0.98, 0.97, f"n = {n_obs:,}", transform=ax.transAxes,
            fontsize=9, color="#999999", ha="right", va="top")

    # X axis
    ax.set_xticks([0, 240, 480, 720, 960, 1200])
    ax.set_xticklabels(["4AM", "8AM", "12PM", "4PM", "8PM", "12AM"],
                       fontsize=10, fontfamily="monospace")
    ax.set_xlim(0, 1439)

    # Y axis
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("min/hr", fontsize=10, color="#888888")

    # Style
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5); ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#CCCCCC")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="both", length=0)
    ax.set_facecolor(BG)


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE AND PLOT
# ══════════════════════════════════════════════════════════════════════════════

panels = [
    (fathers,  2003, 2007, "Fathers, 2003–07",  0, 0),
    (fathers,  2020, 2024, "Fathers, 2020–24",  0, 1),
    (mothers,  2003, 2007, "Mothers, 2003–07",  1, 0),
    (mothers,  2020, 2024, "Mothers, 2020–24",  1, 1),
]

fig, axes = plt.subplots(2, 2, figsize=(18, 11), sharex=True, sharey=True)

for parent_df, yr_lo, yr_hi, subtitle, row, col in panels:
    sub = parent_df[(parent_df["TUYEAR"] >= yr_lo) & (parent_df["TUYEAR"] <= yr_hi)]
    print(f"\n{subtitle}: {len(sub):,} respondents")
    profiles, q_breaks = compute_quartile_profiles(sub, act_cc, smooth_window=40)
    plot_panel(axes[row, col], profiles, subtitle, len(sub), q_breaks)

# Shared y limits
y_max = 0
for row in range(2):
    for col in range(2):
        cur = axes[row, col].get_ylim()[1]
        if cur > y_max:
            y_max = cur
y_max = int(np.ceil(y_max / 5) * 5)
for row in range(2):
    for col in range(2):
        axes[row, col].set_ylim(0, y_max)
        axes[row, col].yaxis.set_major_locator(mticker.MultipleLocator(5))

# Suptitle
fig.suptitle("Childcare time across the day, by parental involvement quartile",
             fontsize=20, fontweight="bold", y=0.98)
fig.text(0.5, 0.945,
         "Parents ranked by total daily childcare minutes, then split into quartiles",
         fontsize=12, color="#888888", ha="center")

# Legend
handles = [mpatches.Patch(facecolor=QUARTILE_COLORS[q], edgecolor="#AAAAAA",
                          linewidth=0.5, alpha=QUARTILE_ALPHAS[q],
                          label=QUARTILE_LABELS[q]) for q in range(4)]
fig.legend(handles=handles, loc="upper right", fontsize=11,
           frameon=True, framealpha=0.85, edgecolor="#CCCCCC",
           fancybox=False, ncol=1, handlelength=1.5, handleheight=1.0,
           borderpad=0.6, labelspacing=0.4,
           bbox_to_anchor=(0.97, 0.93))

# Source
fig.text(0.04, 0.01,
         "Source: ATUS, employed parents of own HH child <6, ages 25–54, all days of week.\n"
         "Quartiles computed using survey weights on total daily childcare minutes.",
         fontsize=10, color="#999999")

fig.patch.set_facecolor(BG)
plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.93])
plt.savefig(OUT / "childcare_quartiles.png", dpi=150, bbox_inches="tight", facecolor=BG)
print("\n  ✓ childcare_quartiles.png")
plt.close()
print("Done!")
