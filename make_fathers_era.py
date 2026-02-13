#!/usr/bin/env python3
"""
Fathers across eras: 2003–2007 vs 2020–2024.

Stacked area chart: positive = 2020–2024 fathers spend more,
negative = 2003–2007 fathers spend more.
Same group (fathers of young kids), different time periods.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from pathlib import Path

DATA = Path("/Users/andersknospe/Desktop/Claude/ATUS/multiyear_2003_2024")
OUT = Path("/Users/andersknospe/Desktop/Claude/ATUS/charts")

# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

print("Loading data...")
resp = pd.read_csv(DATA / "atusresp-0324/atusresp_0324.dat",
                   usecols=["TUCASEID", "TULINENO", "TUYEAR", "TUDIARYDAY", "TUFNWGTP"])
rost = pd.read_csv(DATA / "atusrost-0324/atusrost_0324.dat")
act = pd.read_csv(DATA / "atusact-0324/atusact_0324.dat")
cps = pd.read_csv(DATA / "atuscps-0324/atuscps_0324.dat",
                   usecols=["TUCASEID", "TULINENO", "PRTAGE", "PESEX", "PEMLR"])

parents_of_young = set(
    rost[(rost["TERRP"] == 22) & (rost["TEAGE"] < 6)]["TUCASEID"].unique()
)

df = resp.merge(cps, on=["TUCASEID", "TULINENO"], how="left")
df = df[
    (df["PRTAGE"] >= 25) & (df["PRTAGE"] <= 54) &
    (df["TUDIARYDAY"].isin([2, 3, 4, 5, 6])) &
    (df["PEMLR"].isin([1, 2])) &
    (df["TUCASEID"].isin(parents_of_young)) &
    (df["PESEX"] == 1)  # fathers only
].copy()

print(f"  Total fathers: {len(df):,}")

early = df[(df["TUYEAR"] >= 2003) & (df["TUYEAR"] <= 2007)]
late  = df[(df["TUYEAR"] >= 2020) & (df["TUYEAR"] <= 2024)]
print(f"  2003–2007: {len(early):,} fathers")
print(f"  2020–2024: {len(late):,} fathers")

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
# COMPUTE GROUP A MINUS GROUP B
# ══════════════════════════════════════════════════════════════════════════════

def time_to_diary_minute(time_str):
    parts = time_str.split(":")
    return (int(parts[0]) * 60 + int(parts[1]) - 240) % 1440


def compute_rate(subset_df, act_df):
    """Compute weighted activity rate (min/hr) by minute of day for a group."""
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
    return (w_arr / tw[:, None]) * 60


def compute_diff_two_groups(group_a, group_b, act_df, smooth_window=30):
    """Compute smoothed (A - B) difference in min/hr."""
    rate_a = compute_rate(group_a, act_df)
    rate_b = compute_rate(group_b, act_df)
    diff = rate_a - rate_b

    out = np.zeros_like(diff)
    ker = np.ones(smooth_window) / smooth_window
    for i in range(n_cats):
        out[:, i] = np.convolve(diff[:, i], ker, mode="same")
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
# Any category can go either direction across eras.
# Most interesting closest to zero line.
POS_ORDER = ["childcare", "screen_time", "work", "eating", "travel", "sleep", "other"]
NEG_ORDER = ["childcare", "screen_time", "work", "eating", "travel", "sleep", "other"]
BG = "#F5F0EB"


def make_chart(diff_smooth, title, source_text, filename,
               top_label, bottom_label, n_a, n_b):
    fig, ax = plt.subplots(figsize=(14, 9))
    x = np.arange(1440)

    # Positive stack (outward from zero)
    pos_cum = []
    run = np.zeros(1440)
    for cat in POS_ORDER:
        run = run + np.maximum(diff_smooth[:, cat_idx[cat]], 0)
        pos_cum.append((cat, run.copy()))
    for cat, top in reversed(pos_cum):
        ax.fill_between(x, 0, top, color=COLORS[cat], alpha=0.9,
                        linewidth=0.3, edgecolor=COLORS[cat])

    # Negative stack (outward from zero)
    neg_cum = []
    run = np.zeros(1440)
    for cat in NEG_ORDER:
        run = run + np.minimum(diff_smooth[:, cat_idx[cat]], 0)
        neg_cum.append((cat, run.copy()))
    for cat, bot in reversed(neg_cum):
        ax.fill_between(x, 0, bot, color=COLORS[cat], alpha=0.9,
                        linewidth=0.3, edgecolor=COLORS[cat])

    ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)

    # X axis
    ax.set_xticks([0, 240, 480, 720, 960, 1200])
    ax.set_xticklabels(["4AM", "8AM", "12PM", "4PM", "8PM", "12AM"],
                       fontsize=13, fontfamily="monospace")
    ax.set_xlim(0, 1439)

    # Y axis
    pos_top = pos_cum[-1][1]
    neg_bot = neg_cum[-1][1]
    y_lim = max(6, int(np.ceil(max(pos_top.max(), abs(neg_bot.min())) / 3) * 3) + 1)
    ax.set_ylim(-y_lim, y_lim)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(3))
    ax.yaxis.set_major_formatter(
        lambda v, _: f"+{v:.0f} min" if v > 0 else ("+0 min" if v == 0 else f"{v:.0f} min"))
    ax.tick_params(axis="y", labelsize=11)

    # Title
    ax.set_title(title, fontsize=22, fontweight="bold", loc="left", pad=25)
    ax.text(0.0, 1.025, f"±{y_lim} minutes per hour",
            transform=ax.transAxes, fontsize=11, color="#999999")

    # Y-axis side labels
    ax.text(-0.06, 0.78, f"{top_label}\nSPEND MORE",
            transform=ax.transAxes, fontsize=9, fontweight="bold",
            color="#666666", rotation=90, ha="center", va="center", linespacing=1.4)
    ax.text(-0.06, 0.22, f"{bottom_label}\nSPEND MORE",
            transform=ax.transAxes, fontsize=9, fontweight="bold",
            color="#666666", rotation=90, ha="center", va="center", linespacing=1.4)

    # Legend
    legend_cats = ["childcare", "eating", "travel", "sleep", "screen_time", "work", "other"]
    handles = [mpatches.Patch(facecolor=COLORS[c], edgecolor="#AAAAAA",
                              linewidth=0.5, label=LABELS[c]) for c in legend_cats]
    leg = ax.legend(handles=handles, loc="upper right", fontsize=10,
                    frameon=True, framealpha=0.85, edgecolor="#CCCCCC",
                    fancybox=False, ncol=1, handlelength=1.2, handleheight=1.0,
                    borderpad=0.6, labelspacing=0.4)
    leg.get_frame().set_facecolor(BG)

    # Source
    ax.text(0, -0.08, source_text, transform=ax.transAxes,
            fontsize=10, color="#999999", va="top", linespacing=1.5)

    # Style
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5); ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#CCCCCC")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="both", length=0)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)

    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  ✓ {filename}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# GENERATE CHARTS
# ══════════════════════════════════════════════════════════════════════════════

# Fathers: 2020-2024 minus 2003-2007
# Positive = today's fathers spend more, negative = early-2000s fathers spent more
print(f"\nComputing diff: 2020–2024 fathers minus 2003–2007 fathers...")
diff = compute_diff_two_groups(late, early, act, smooth_window=40)

for i, cat in enumerate(CATEGORIES):
    mx, mn = diff[:, i].max(), diff[:, i].min()
    peak = mx if abs(mx) > abs(mn) else mn
    if abs(peak) > 0.3:
        print(f"    {cat:15s}: {peak:+.1f} min/hr")

make_chart(
    diff,
    "How fathers' time use has changed: 2003–07 vs 2020–24",
    "Source: ATUS, employed fathers of kids <6, ages 25–54, weekdays.\n"
    "Positive = 2020–2024 fathers spend more; negative = 2003–2007 fathers spent more.",
    "fathers_era_comparison.png",
    "2020–24 FATHERS", "2003–07 FATHERS",
    len(late), len(early),
)

# Also do mothers for comparison
print("\n--- Now doing mothers ---")
df_m = resp.merge(cps, on=["TUCASEID", "TULINENO"], how="left")
df_m = df_m[
    (df_m["PRTAGE"] >= 25) & (df_m["PRTAGE"] <= 54) &
    (df_m["TUDIARYDAY"].isin([2, 3, 4, 5, 6])) &
    (df_m["PEMLR"].isin([1, 2])) &
    (df_m["TUCASEID"].isin(parents_of_young)) &
    (df_m["PESEX"] == 2)
].copy()

m_early = df_m[(df_m["TUYEAR"] >= 2003) & (df_m["TUYEAR"] <= 2007)]
m_late  = df_m[(df_m["TUYEAR"] >= 2020) & (df_m["TUYEAR"] <= 2024)]
print(f"  2003–2007: {len(m_early):,} mothers")
print(f"  2020–2024: {len(m_late):,} mothers")

diff_m = compute_diff_two_groups(m_late, m_early, act, smooth_window=40)

for i, cat in enumerate(CATEGORIES):
    mx, mn = diff_m[:, i].max(), diff_m[:, i].min()
    peak = mx if abs(mx) > abs(mn) else mn
    if abs(peak) > 0.3:
        print(f"    {cat:15s}: {peak:+.1f} min/hr")

make_chart(
    diff_m,
    "How mothers' time use has changed: 2003–07 vs 2020–24",
    "Source: ATUS, employed mothers of kids <6, ages 25–54, weekdays.\n"
    "Positive = 2020–2024 mothers spend more; negative = 2003–2007 mothers spent more.",
    "mothers_era_comparison.png",
    "2020–24 MOTHERS", "2003–07 MOTHERS",
    len(m_late), len(m_early),
)

print("\nDone!")
