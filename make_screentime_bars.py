#!/usr/bin/env python3
"""
4 stacked bar charts showing total daily time by category for:
  Fathers 2003–07, Childless men 2003–07,
  Fathers 2020–24, Childless men 2020–24.

All: employed men, ages 25–54, weekdays.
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
    (df["PESEX"] == 1)
].copy()
df["is_father"] = df["TUCASEID"].isin(parents_of_young)
df["is_childless"] = ~df["TUCASEID"].isin(has_any_child)
df = df[df["is_father"] | df["is_childless"]].copy()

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
# COMPUTE WEIGHTED DAILY TOTALS PER CATEGORY PER PERSON
# ══════════════════════════════════════════════════════════════════════════════

# Sum duration by person × category
dur_by_person_cat = act.groupby(["TUCASEID", "category"])["TUACTDUR24"].sum().reset_index()
dur_by_person_cat.columns = ["TUCASEID", "category", "minutes"]

# Pivot to wide: one row per person, one col per category
dur_wide = dur_by_person_cat.pivot_table(
    index="TUCASEID", columns="category", values="minutes", fill_value=0
).reset_index()

# Merge with respondent data
df = df.merge(dur_wide, on="TUCASEID", how="left")
for cat in CATEGORIES:
    if cat not in df.columns:
        df[cat] = 0
    df[cat] = df[cat].fillna(0)

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE WEIGHTED MEANS PER GROUP
# ══════════════════════════════════════════════════════════════════════════════

def weighted_means(sub):
    w = sub["TUFNWGTP"].values
    result = {}
    for cat in CATEGORIES:
        v = sub[cat].values
        result[cat] = np.average(v, weights=w)
    return result

group_defs = [
    ("Fathers\n2003–07",   (df["is_father"])    & (df["TUYEAR"] >= 2003) & (df["TUYEAR"] <= 2007)),
    ("Childless\n2003–07", (df["is_childless"]) & (df["TUYEAR"] >= 2003) & (df["TUYEAR"] <= 2007)),
    ("Fathers\n2020–24",   (df["is_father"])    & (df["TUYEAR"] >= 2020) & (df["TUYEAR"] <= 2024)),
    ("Childless\n2020–24", (df["is_childless"]) & (df["TUYEAR"] >= 2020) & (df["TUYEAR"] <= 2024)),
]

labels = []
all_means = []
ns = []
for label, mask in group_defs:
    sub = df[mask]
    labels.append(label)
    all_means.append(weighted_means(sub))
    ns.append(len(sub))

print("\nWeighted daily minutes by category:")
for lab, means, n in zip(labels, all_means, ns):
    print(f"\n  {lab.replace(chr(10), ' ')} (n={n:,}):")
    total = 0
    for cat in CATEGORIES:
        m = means[cat]
        total += m
        print(f"    {cat:15s}: {m:6.0f} min")
    print(f"    {'TOTAL':15s}: {total:6.0f} min")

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
# Stacking order: sleep on bottom, childcare on top (same as area charts)
STACK_ORDER = ["sleep", "other", "travel", "eating", "work", "screen_time", "childcare"]
BG = "#F5F0EB"

fig, ax = plt.subplots(figsize=(12, 8))
x = np.arange(len(labels))
bar_width = 0.55

# Build stacked bars
bottoms = np.zeros(len(labels))
bar_segments = {}  # cat -> bar container, for labeling

for cat in STACK_ORDER:
    heights = np.array([means[cat] for means in all_means])
    bars = ax.bar(x, heights, bar_width, bottom=bottoms,
                  color=COLORS[cat], edgecolor="white", linewidth=0.5, alpha=0.9)
    bar_segments[cat] = (bottoms.copy(), heights)
    bottoms += heights

# Label segments that are big enough (> 40 min)
for cat in STACK_ORDER:
    bot, h = bar_segments[cat]
    for i in range(len(labels)):
        if h[i] >= 40:
            mid_y = bot[i] + h[i] / 2
            ax.text(x[i], mid_y, f"{h[i]:.0f}",
                    ha="center", va="center", fontsize=11, fontweight="bold",
                    color="#444444")
        elif h[i] >= 20:
            mid_y = bot[i] + h[i] / 2
            ax.text(x[i], mid_y, f"{h[i]:.0f}",
                    ha="center", va="center", fontsize=9,
                    color="#555555")

# Sample size labels at top
for i in range(len(labels)):
    ax.text(x[i], bottoms[i] + 10, f"n={ns[i]:,}",
            ha="center", va="bottom", fontsize=9, color="#999999")

# Dividing line between eras
ax.axvline(1.5, color="#AAAAAA", linewidth=1, linestyle="--", alpha=0.6)

# Era labels
ax.annotate("2003–07", xy=(0.25, 1.02), xycoords="axes fraction",
            fontsize=12, color="#888888", ha="center", va="bottom")
ax.annotate("2020–24", xy=(0.75, 1.02), xycoords="axes fraction",
            fontsize=12, color="#888888", ha="center", va="bottom")

# Axes
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylabel("Minutes per day", fontsize=13, color="#666666")
ax.set_ylim(0, max(bottoms) * 1.08)
ax.yaxis.set_major_locator(mticker.MultipleLocator(120))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
ax.tick_params(axis="y", labelsize=10)

ax.set_title("How fathers and childless men spend their day",
             fontsize=20, fontweight="bold", loc="left", pad=20)

# Legend
legend_display = list(reversed(STACK_ORDER))  # top of stack first in legend
handles = [mpatches.Patch(facecolor=COLORS[c], edgecolor="#AAAAAA",
                          linewidth=0.5, label=LABELS[c]) for c in legend_display]
leg = ax.legend(handles=handles, loc="upper right", fontsize=10,
                frameon=True, framealpha=0.85, edgecolor="#CCCCCC",
                fancybox=False, ncol=1, handlelength=1.2, handleheight=1.0,
                borderpad=0.6, labelspacing=0.4)
leg.get_frame().set_facecolor(BG)

# Source
ax.text(0, -0.12,
        "Source: ATUS, employed men ages 25–54, weekdays.\n"
        "Fathers = own HH child <6. Childless = no own HH child <18.",
        transform=ax.transAxes, fontsize=9, color="#999999", va="top", linespacing=1.5)

# Style
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(0.5); ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#CCCCCC")
ax.grid(axis="y", alpha=0.2, linewidth=0.5)
ax.tick_params(axis="both", length=0)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)

plt.tight_layout()
plt.savefig(OUT / "daily_totals_bars.png", dpi=150, bbox_inches="tight", facecolor=BG)
print("\n  ✓ daily_totals_bars.png")
plt.close()
print("Done!")
