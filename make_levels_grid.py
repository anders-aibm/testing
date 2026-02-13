#!/usr/bin/env python3
"""
4-panel grid: Raw time-use levels (stacked area, 60 min/hr total).

Top row:    Fathers 2003–07  |  Childless men 2003–07
Bottom row: Fathers 2020–24  |  Childless men 2020–24

All: employed men, ages 25–54, weekdays.
Fathers = own HH child < 6.  Childless = no own HH child < 18.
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
has_any_child = set(
    rost[(rost["TERRP"] == 22) & (rost["TEAGE"] < 18)]["TUCASEID"].unique()
)

df = resp.merge(cps, on=["TUCASEID", "TULINENO"], how="left")
df = df[
    (df["PRTAGE"] >= 25) & (df["PRTAGE"] <= 54) &
    (df["TUDIARYDAY"].isin([2, 3, 4, 5, 6])) &
    (df["PEMLR"].isin([1, 2])) &
    (df["PESEX"] == 1)  # men only
].copy()
df["is_father"] = df["TUCASEID"].isin(parents_of_young)
df["is_childless"] = ~df["TUCASEID"].isin(has_any_child)

# Keep only fathers of <6 or truly childless
df = df[df["is_father"] | df["is_childless"]].copy()
print(f"  {len(df):,} men ({df['is_father'].sum():,} fathers, "
      f"{df['is_childless'].sum():,} childless)")

# ══════════════════════════════════════════════════════════════════════════════
# ACTIVITY CATEGORIZATION
# ══════════════════════════════════════════════════════════════════════════════

CATEGORIES = ["sleep", "childcare", "work", "screen_time", "eating", "travel", "other"]
cat_idx = {c: i for i, c in enumerate(CATEGORIES)}
n_cats = len(CATEGORIES)

def categorize_activity(row):
    tier1, code = row["TRTIER1P"], row["TRCODEP"]
    if code in [10101, 10102]: return "sleep"
    if tier1 == 3:  return "childcare"
    if tier1 == 5:  return "work"
    if tier1 == 11: return "eating"
    if tier1 == 18: return "travel"
    if tier1 == 12: return "screen_time"
    return "other"

print("  Categorizing activities...")
act["category"] = act.apply(categorize_activity, axis=1)

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE ABSOLUTE LEVELS
# ══════════════════════════════════════════════════════════════════════════════

def time_to_diary_minute(time_str):
    parts = time_str.split(":")
    return (int(parts[0]) * 60 + int(parts[1]) - 240) % 1440


def compute_rate(subset_df, act_df, smooth_window=40):
    """Compute smoothed weighted activity rate (min/hr) by minute of day."""
    ids = set(subset_df["TUCASEID"].values)
    asub = act_df[act_df["TUCASEID"].isin(ids)].copy()
    asub["start_min"] = asub["TUSTARTTIM"].apply(time_to_diary_minute)
    wmap = subset_df.set_index("TUCASEID")["TUFNWGTP"].to_dict()

    w_arr = np.zeros((1440, n_cats), dtype=np.float64)
    tw = np.zeros(1440, dtype=np.float64)

    for caseid, start, dur, cat in asub[["TUCASEID", "start_min", "TUACTDUR24", "category"]].values:
        w = wmap.get(caseid, 0)
        if w is None or w <= 0:
            continue
        ci = cat_idx.get(cat, cat_idx["other"])
        start, dur = int(start), int(dur)
        end = start + dur
        if end <= 1440:
            w_arr[start:end, ci] += w
            tw[start:end] += w
        else:
            w_arr[start:1440, ci] += w; tw[start:1440] += w
            w_arr[0:end-1440, ci] += w; tw[0:end-1440] += w

    tw[tw == 0] = 1
    rate = (w_arr / tw[:, None]) * 60  # min per hour

    # Smooth
    out = np.zeros_like(rate)
    ker = np.ones(smooth_window) / smooth_window
    for i in range(n_cats):
        out[:, i] = np.convolve(rate[:, i], ker, mode="same")
    return out

# ══════════════════════════════════════════════════════════════════════════════
# PLOT
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "childcare":   "#4AB8E8",
    "screen_time": "#E8D44D",
    "work":        "#5EA86A",
    "sleep":       "#C8C8C8",
    "eating":      "#E8A848",
    "travel":      "#B0B0B0",
    "other":       "#D0C8D0",
}
LABELS = {
    "childcare":   "Childcare",
    "screen_time": "Screen time",
    "work":        "Work",
    "sleep":       "Sleep",
    "eating":      "Eating",
    "travel":      "Travel",
    "other":       "Other",
}
# Bottom-up stacking order: sleep on bottom, childcare on top
STACK_ORDER = ["sleep", "other", "travel", "eating", "work", "screen_time", "childcare"]
BG = "#F5F0EB"


def plot_panel(ax, rate, subtitle, n_obs):
    """Plot a single stacked area panel of absolute time use."""
    x = np.arange(1440)

    # Build cumulative stack from bottom up
    bottom = np.zeros(1440)
    for cat in STACK_ORDER:
        vals = rate[:, cat_idx[cat]]
        ax.fill_between(x, bottom, bottom + vals, color=COLORS[cat],
                        alpha=0.9, linewidth=0.3, edgecolor=COLORS[cat])
        bottom = bottom + vals

    # Panel subtitle
    ax.set_title(subtitle, fontsize=14, fontweight="bold", loc="left", pad=8)
    ax.text(0.98, 0.97, f"n = {n_obs:,}", transform=ax.transAxes,
            fontsize=9, color="#999999", ha="right", va="top")

    # X axis
    ax.set_xticks([0, 240, 480, 720, 960, 1200])
    ax.set_xticklabels(["4AM", "8AM", "12PM", "4PM", "8PM", "12AM"],
                       fontsize=10, fontfamily="monospace")
    ax.set_xlim(0, 1439)

    # Y axis: 0 to 60 min/hr
    ax.set_ylim(0, 60)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(15))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax.tick_params(axis="y", labelsize=10)

    # Style
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5); ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#CCCCCC")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="both", length=0)
    ax.set_facecolor(BG)


# ══════════════════════════════════════════════════════════════════════════════
# BUILD THE 4 GROUPS
# ══════════════════════════════════════════════════════════════════════════════

fathers_early    = df[(df["is_father"])   & (df["TUYEAR"] >= 2003) & (df["TUYEAR"] <= 2007)]
childless_early  = df[(df["is_childless"])& (df["TUYEAR"] >= 2003) & (df["TUYEAR"] <= 2007)]
fathers_late     = df[(df["is_father"])   & (df["TUYEAR"] >= 2020) & (df["TUYEAR"] <= 2024)]
childless_late   = df[(df["is_childless"])& (df["TUYEAR"] >= 2020) & (df["TUYEAR"] <= 2024)]

print(f"\n  Fathers 2003–07:    {len(fathers_early):,}")
print(f"  Childless 2003–07:  {len(childless_early):,}")
print(f"  Fathers 2020–24:    {len(fathers_late):,}")
print(f"  Childless 2020–24:  {len(childless_late):,}")

print("\nComputing rates...")
rate_fe = compute_rate(fathers_early, act)
rate_ce = compute_rate(childless_early, act)
rate_fl = compute_rate(fathers_late, act)
rate_cl = compute_rate(childless_late, act)

# Print daily averages for each panel
for label, rate in [("Fathers 03-07", rate_fe), ("Childless 03-07", rate_ce),
                     ("Fathers 20-24", rate_fl), ("Childless 20-24", rate_cl)]:
    print(f"\n  {label}:")
    for cat in CATEGORIES:
        avg = rate[:, cat_idx[cat]].mean()
        print(f"    {cat:15s}: {avg:.1f} min/hr avg")

# ══════════════════════════════════════════════════════════════════════════════
# MAKE THE FIGURE
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenerating chart...")
fig, axes = plt.subplots(2, 2, figsize=(18, 12), sharex=True, sharey=True)

plot_panel(axes[0, 0], rate_fe, "Fathers of kids <6, 2003–07", len(fathers_early))
plot_panel(axes[0, 1], rate_ce, "Childless men, 2003–07", len(childless_early))
plot_panel(axes[1, 0], rate_fl, "Fathers of kids <6, 2020–24", len(fathers_late))
plot_panel(axes[1, 1], rate_cl, "Childless men, 2020–24", len(childless_late))

# Shared y-label
fig.text(0.02, 0.5, "Minutes per hour", va="center", rotation=90,
         fontsize=13, color="#666666")

# Suptitle
fig.suptitle("How employed men spend their time, by fatherhood status and era",
             fontsize=20, fontweight="bold", y=0.98)

# Legend — shared across all panels
legend_cats_display = ["childcare", "screen_time", "work", "eating", "travel", "sleep", "other"]
handles = [mpatches.Patch(facecolor=COLORS[c], edgecolor="#AAAAAA",
                          linewidth=0.5, label=LABELS[c]) for c in legend_cats_display]
fig.legend(handles=handles, loc="upper right", fontsize=11,
           frameon=True, framealpha=0.85, edgecolor="#CCCCCC",
           fancybox=False, ncol=1, handlelength=1.2, handleheight=1.0,
           borderpad=0.6, labelspacing=0.4,
           bbox_to_anchor=(0.98, 0.95))

# Source
fig.text(0.04, 0.01,
         "Source: ATUS, employed men ages 25–54, weekdays. "
         "Fathers = own HH child <6. Childless = no own HH child <18.",
         fontsize=10, color="#999999")

fig.patch.set_facecolor(BG)
plt.tight_layout(rect=[0.04, 0.03, 0.98, 0.95])
plt.savefig(OUT / "levels_grid_fathers_childless.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
print("  ✓ levels_grid_fathers_childless.png")
plt.close()

print("\nDone!")
