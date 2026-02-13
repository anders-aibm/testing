#!/usr/bin/env python3
"""
Generate time-use comparison charts: parents vs non-parents of kids under 6.

Produces 6 charts:
  1. All parents vs non-parents (2003-2023)
  2. Fathers vs non-fathers (2003-2023)
  3. Mothers vs non-mothers (2003-2023)
  4. All parents vs non-parents (2020-2024)
  5. Fathers vs non-fathers (2020-2024)
  6. Mothers vs non-mothers (2020-2024)

Source: ATUS microdata, ages 25-54, weekdays, employed.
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
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

print("Loading data...")
resp = pd.read_csv(DATA / "atusresp-0324/atusresp_0324.dat",
                   usecols=["TUCASEID", "TULINENO", "TUYEAR", "TUDIARYDAY", "TUFNWGTP"])
rost = pd.read_csv(DATA / "atusrost-0324/atusrost_0324.dat")
act = pd.read_csv(DATA / "atusact-0324/atusact_0324.dat")
cps = pd.read_csv(DATA / "atuscps-0324/atuscps_0324.dat",
                   usecols=["TUCASEID", "TULINENO", "PRTAGE", "PESEX", "PEMLR"])
print(f"  {len(resp):,} respondents, {len(act):,} activities")

# ══════════════════════════════════════════════════════════════════════════════
# IDENTIFY GROUPS
# ══════════════════════════════════════════════════════════════════════════════

# Parents of own HH children under 6
parents_of_young = set(
    rost[(rost["TERRP"] == 22) & (rost["TEAGE"] < 6)]["TUCASEID"].unique()
)
# Anyone with own HH children under 18 (includes parents_of_young)
has_any_child = set(
    rost[(rost["TERRP"] == 22) & (rost["TEAGE"] < 18)]["TUCASEID"].unique()
)

# ══════════════════════════════════════════════════════════════════════════════
# BUILD FILTERED SAMPLE
# ══════════════════════════════════════════════════════════════════════════════

df = resp.merge(cps, on=["TUCASEID", "TULINENO"], how="left")
df = df[
    (df["PRTAGE"] >= 25) & (df["PRTAGE"] <= 54) &
    (df["TUDIARYDAY"].isin([2, 3, 4, 5, 6])) &
    (df["PEMLR"].isin([1, 2]))
].copy()
df["is_parent"] = df["TUCASEID"].isin(parents_of_young)
df["is_childless"] = ~df["TUCASEID"].isin(has_any_child)

# Keep only: parents of young kids OR truly childless (no own HH child <18)
df = df[df["is_parent"] | df["is_childless"]].copy()
print(f"  Filtered: {len(df):,} respondents "
      f"({df['is_parent'].sum():,} parents of <6, "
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
# COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def time_to_diary_minute(time_str):
    parts = time_str.split(":")
    return (int(parts[0]) * 60 + int(parts[1]) - 240) % 1440


def compute_diff(subset_df, act_df, smooth_window=30):
    """Compute smoothed parent-minus-nonparent difference in min/hr by minute of day."""
    ids = set(subset_df["TUCASEID"].values)
    asub = act_df[act_df["TUCASEID"].isin(ids)].copy()
    asub["start_min"] = asub["TUSTARTTIM"].apply(time_to_diary_minute)

    wmap = subset_df.set_index("TUCASEID")["TUFNWGTP"].to_dict()
    pmap = subset_df.set_index("TUCASEID")["is_parent"].to_dict()

    pw = np.zeros((1440, n_cats), dtype=np.float64)
    nw = np.zeros((1440, n_cats), dtype=np.float64)
    ptw = np.zeros(1440, dtype=np.float64)
    ntw = np.zeros(1440, dtype=np.float64)

    for caseid, start, dur, cat in asub[["TUCASEID", "start_min", "TUACTDUR24", "category"]].values:
        w = wmap.get(caseid, 0)
        if w is None or w <= 0:
            continue
        ci = cat_idx.get(cat, cat_idx["other"])
        ip = pmap.get(caseid, False)
        start, dur = int(start), int(dur)
        end = start + dur
        if end <= 1440:
            if ip: pw[start:end, ci] += w; ptw[start:end] += w
            else:  nw[start:end, ci] += w; ntw[start:end] += w
        else:
            if ip:
                pw[start:1440, ci] += w; ptw[start:1440] += w
                pw[0:end-1440, ci] += w; ptw[0:end-1440] += w
            else:
                nw[start:1440, ci] += w; ntw[start:1440] += w
                nw[0:end-1440, ci] += w; ntw[0:end-1440] += w

    ptw[ptw == 0] = 1; ntw[ntw == 0] = 1
    diff = (pw / ptw[:, None] - nw / ntw[:, None]) * 60

    out = np.zeros_like(diff)
    ker = np.ones(smooth_window) / smooth_window
    for i in range(n_cats):
        out[:, i] = np.convolve(diff[:, i], ker, mode="same")
    return out

# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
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
# Stacking order: from center line outward
POS_ORDER = ["childcare", "eating", "travel", "sleep", "other"]
NEG_ORDER = ["screen_time", "work", "sleep", "eating", "other"]
BG = "#F5F0EB"


def make_chart(diff_smooth, title, source_text, filename,
               parent_label="PARENTS", nonparent_label="NON-PARENTS"):
    fig, ax = plt.subplots(figsize=(14, 9))
    x = np.arange(1440)

    # ── Positive stack (outward from zero) ──
    pos_cum = []
    run = np.zeros(1440)
    for cat in POS_ORDER:
        run = run + np.maximum(diff_smooth[:, cat_idx[cat]], 0)
        pos_cum.append((cat, run.copy()))
    for cat, top in reversed(pos_cum):
        ax.fill_between(x, 0, top, color=COLORS[cat], alpha=0.9,
                        linewidth=0.3, edgecolor=COLORS[cat])

    # ── Negative stack (outward from zero) ──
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
    y_max = max(12, int(np.ceil(pos_top.max() / 3) * 3) + 1)
    y_min = min(-12, int(np.floor(neg_bot.min() / 3) * 3) - 1)
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(3))
    ax.yaxis.set_major_formatter(
        lambda v, _: f"+{v:.0f} min" if v > 0 else ("+0 min" if v == 0 else f"{v:.0f} min"))
    ax.tick_params(axis="y", labelsize=11)

    # Title
    ax.set_title(title, fontsize=22, fontweight="bold", loc="left", pad=25)
    ax.text(0.0, 1.025, f"+{y_max} minutes per hour",
            transform=ax.transAxes, fontsize=11, color="#999999")

    # Y-axis side labels
    ax.text(-0.06, 0.78, f"{parent_label} SPEND\nMORE TIME",
            transform=ax.transAxes, fontsize=9, fontweight="bold",
            color="#666666", rotation=90, ha="center", va="center", linespacing=1.4)
    ax.text(-0.06, 0.22, f"{nonparent_label} SPEND\nMORE TIME",
            transform=ax.transAxes, fontsize=9, fontweight="bold",
            color="#666666", rotation=90, ha="center", va="center", linespacing=1.4)

    # ── Legend (top-right corner) ──
    legend_cats = ["childcare", "eating", "travel", "sleep", "screen_time", "work", "other"]
    handles = [mpatches.Patch(facecolor=COLORS[c], edgecolor="#AAAAAA",
                              linewidth=0.5, label=LABELS[c])
               for c in legend_cats]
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
# GENERATE ALL 6 CHARTS
# ══════════════════════════════════════════════════════════════════════════════

configs = [
    # (year_range, sex_filter, title, source, filename, parent_label, nonparent_label)
    ((2003, 2023), None,
     "Parents swap out sleep and screen time for childcare",
     "Source: ATUS 2003–2023, ages 25–54, weekdays, employed.\n"
     "Parents of kids <6 vs. childless adults (no own HH children <18).",
     "parents_2003_2023.png", "PARENTS", "CHILDLESS"),

    ((2003, 2023), 1,
     "Fathers swap out sleep and screen time for childcare",
     "Source: ATUS 2003–2023, employed men ages 25–54, weekdays.\n"
     "Fathers of kids <6 vs. childless men (no own HH children <18).",
     "fathers_2003_2023.png", "FATHERS", "CHILDLESS MEN"),

    ((2003, 2023), 2,
     "Mothers swap out sleep and screen time for childcare",
     "Source: ATUS 2003–2023, employed women ages 25–54, weekdays.\n"
     "Mothers of kids <6 vs. childless women (no own HH children <18).",
     "mothers_2003_2023.png", "MOTHERS", "CHILDLESS WOMEN"),

    ((2020, 2024), None,
     "Parents swap out sleep and screen time for childcare",
     "Source: ATUS 2020–2024, ages 25–54, weekdays, employed.\n"
     "Parents of kids <6 vs. childless adults (no own HH children <18).",
     "parents_2020_2024.png", "PARENTS", "CHILDLESS"),

    ((2020, 2024), 1,
     "Fathers swap out sleep and screen time for childcare",
     "Source: ATUS 2020–2024, employed men ages 25–54, weekdays.\n"
     "Fathers of kids <6 vs. childless men (no own HH children <18).",
     "fathers_2020_2024.png", "FATHERS", "CHILDLESS MEN"),

    ((2020, 2024), 2,
     "Mothers swap out sleep and screen time for childcare",
     "Source: ATUS 2020–2024, employed women ages 25–54, weekdays.\n"
     "Mothers of kids <6 vs. childless women (no own HH children <18).",
     "mothers_2020_2024.png", "MOTHERS", "CHILDLESS WOMEN"),
]

for (yr_lo, yr_hi), sex, title, source, fname, plabel, nlabel in configs:
    subset = df[(df["TUYEAR"] >= yr_lo) & (df["TUYEAR"] <= yr_hi)]
    if sex is not None:
        subset = subset[subset["PESEX"] == sex]

    n_par = subset["is_parent"].sum()
    n_non = len(subset) - n_par
    smooth = 45 if (yr_hi - yr_lo) <= 5 else 30

    print(f"\n{fname}: {n_par:,} parents, {n_non:,} non-parents (smooth={smooth})")
    d = compute_diff(subset, act, smooth_window=smooth)
    make_chart(d, title, source, fname, plabel, nlabel)

print("\nAll charts saved to ATUS/charts/")
