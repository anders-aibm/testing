#!/usr/bin/env python3
"""
Screen time by who-is-present: fathers vs non-fathers.

Two area plots showing total screen time (minutes per hour) throughout the day,
filled by who was present: alone, with spouse/partner, with friends,
with own household child, or with other people.

Priority rule for overlapping presence: child > spouse > friends > other > alone.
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
who = pd.read_csv(DATA / "atuswho-0324/atuswho_0324.dat")
print(f"  {len(act):,} activities, {len(who):,} who records")

# ══════════════════════════════════════════════════════════════════════════════
# IDENTIFY PARENTS & FILTER
# ══════════════════════════════════════════════════════════════════════════════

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
    (df["PEMLR"].isin([1, 2]))
].copy()
df["is_parent"] = df["TUCASEID"].isin(parents_of_young)
df["is_childless"] = ~df["TUCASEID"].isin(has_any_child)

# Keep only: parents of young kids OR truly childless
df = df[df["is_parent"] | df["is_childless"]].copy()

# ══════════════════════════════════════════════════════════════════════════════
# CLASSIFY WHO-IS-PRESENT FOR EACH SCREEN TIME ACTIVITY
# ══════════════════════════════════════════════════════════════════════════════

print("Classifying screen time activities by who is present...")

# Get screen time activities (tier1 == 12)
screen_act = act[act["TRTIER1P"] == 12][
    ["TUCASEID", "TUACTIVITY_N", "TUSTARTTIM", "TUACTDUR24"]
].copy()

# Join who records
screen_who = screen_act.merge(
    who[["TUCASEID", "TUACTIVITY_N", "TUWHO_CODE"]],
    on=["TUCASEID", "TUACTIVITY_N"],
    how="left"
)

# For each activity, determine the priority who-category
# TUWHO_CODE: 18/19=alone, 20=spouse, 21=unmarried partner,
#             22=own HH child, 54=friends, everything else=other
def who_priority(code):
    """Return (priority, category). Lower number = higher priority."""
    if code == 22: return (0, "child")
    if code in [20, 21]: return (1, "spouse")
    if code == 54: return (2, "friends")
    if code in [18, 19, -1, -2, -3]: return (4, "alone")
    return (3, "other")

screen_who["_pri"], screen_who["_cat"] = zip(*screen_who["TUWHO_CODE"].map(who_priority))

# For each activity, take the highest-priority (lowest number) who category
best_who = screen_who.groupby(["TUCASEID", "TUACTIVITY_N"]).agg(
    TUSTARTTIM=("TUSTARTTIM", "first"),
    TUACTDUR24=("TUACTDUR24", "first"),
    who_cat=("_pri", "min"),       # keep the row index of min priority
).reset_index()

# We need the actual category name, not the priority number.
# Re-derive: merge back to get the category for the min-priority row
who_lookup = screen_who.drop_duplicates(["TUCASEID", "TUACTIVITY_N", "_pri"])[
    ["TUCASEID", "TUACTIVITY_N", "_pri", "_cat"]
]
best_who = best_who.merge(
    who_lookup.rename(columns={"_pri": "who_cat", "_cat": "who_category"}),
    on=["TUCASEID", "TUACTIVITY_N", "who_cat"],
    how="left"
)
# Fill any remaining NaN (shouldn't happen, but just in case)
best_who["who_category"] = best_who["who_category"].fillna("alone")

print(f"  Screen time activities with who classification: {len(best_who):,}")
print(f"  Who breakdown:")
print(best_who["who_category"].value_counts().to_string())

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE MINUTE-LEVEL SCREEN TIME BY WHO CATEGORY
# ══════════════════════════════════════════════════════════════════════════════

WHO_CATS = ["alone", "spouse", "friends", "child", "other"]
wcat_idx = {c: i for i, c in enumerate(WHO_CATS)}
n_wcats = len(WHO_CATS)

def time_to_diary_minute(time_str):
    parts = time_str.split(":")
    return (int(parts[0]) * 60 + int(parts[1]) - 240) % 1440


def compute_screen_by_who(subset_df, screen_df, smooth_window=30):
    """
    For a subset of respondents, compute screen time (min/hr) by minute of day,
    broken down by who-is-present category.
    Returns array of shape (1440, n_wcats).
    """
    ids = set(subset_df["TUCASEID"].values)
    sub = screen_df[screen_df["TUCASEID"].isin(ids)].copy()
    sub["start_min"] = sub["TUSTARTTIM"].apply(time_to_diary_minute)

    wmap = subset_df.set_index("TUCASEID")["TUFNWGTP"].to_dict()

    weighted = np.zeros((1440, n_wcats), dtype=np.float64)
    total_pop_weight = sum(wmap.get(cid, 0) for cid in ids)

    for _, row in sub.iterrows():
        w = wmap.get(row["TUCASEID"], 0)
        if w <= 0:
            continue
        wci = wcat_idx.get(row["who_category"], wcat_idx["other"])
        start = int(row["start_min"])
        dur = int(row["TUACTDUR24"])
        end = start + dur
        if end <= 1440:
            weighted[start:end, wci] += w
        else:
            weighted[start:1440, wci] += w
            weighted[0:end-1440, wci] += w

    rate = (weighted / total_pop_weight) * 60

    rate_smooth = np.zeros_like(rate)
    ker = np.ones(smooth_window) / smooth_window
    for i in range(n_wcats):
        rate_smooth[:, i] = np.convolve(rate[:, i], ker, mode="same")

    return rate_smooth


# ══════════════════════════════════════════════════════════════════════════════
# PLOT FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

COLORS_WHO = {
    "alone":   "#7B68AE",   # purple
    "spouse":  "#E8A848",   # orange
    "friends": "#5EA86A",   # green
    "child":   "#4AB8E8",   # blue
    "other":   "#C8C8C8",   # gray
}
LABELS_WHO = {
    "alone":   "Alone",
    "spouse":  "Spouse / Partner",
    "friends": "Friends",
    "child":   "Own HH child",
    "other":   "Other",
}
BG = "#F5F0EB"
STACK_ORDER = ["alone", "spouse", "friends", "child", "other"]


def plot_screen_panel(ax, rate_smooth, panel_title, subtitle):
    x = np.arange(1440)

    cumulative = np.zeros(1440)
    for cat in STACK_ORDER:
        ci = wcat_idx[cat]
        vals = rate_smooth[:, ci]
        ax.fill_between(x, cumulative, cumulative + vals,
                        color=COLORS_WHO[cat], alpha=0.9,
                        linewidth=0.3, edgecolor=COLORS_WHO[cat])
        cumulative += vals

    ax.plot(x, cumulative, color="#666666", linewidth=0.8, alpha=0.5)

    ax.set_xticks([0, 240, 480, 720, 960, 1200])
    ax.set_xticklabels(["4AM", "8AM", "12PM", "4PM", "8PM", "12AM"],
                       fontsize=12, fontfamily="monospace")
    ax.set_xlim(0, 1439)

    ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} min")
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Screen time (min / hr)", fontsize=11, color="#666666")

    ax.set_title(panel_title, fontsize=16, fontweight="bold", loc="left", pad=12)
    ax.text(0.0, 0.94, subtitle, transform=ax.transAxes, fontsize=9, color="#888888")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5); ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_linewidth(0.5); ax.spines["bottom"].set_color("#CCCCCC")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="both", length=0)
    ax.set_facecolor(BG)

    return cumulative.max()


def make_screen_chart(fathers_sub, nonfathers_sub, screen_df,
                      yr_label, source_text, filename, smooth_window=30):
    print(f"\n  Computing: {filename}")
    sf = compute_screen_by_who(fathers_sub, screen_df, smooth_window)
    snf = compute_screen_by_who(nonfathers_sub, screen_df, smooth_window)

    # Print summary
    for label, data in [("Fathers", sf), ("Non-fathers", snf)]:
        total_sum = data.sum()
        print(f"    {label}: peak={data.sum(axis=1).max():.1f} min/hr, "
              f"avg={data.sum(axis=1).mean():.1f} min/hr  |  "
              + "  ".join(f"{c}={data[:,wcat_idx[c]].sum()/total_sum*100:.0f}%"
                          for c in WHO_CATS))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    fig.patch.set_facecolor(BG)

    ym1 = plot_screen_panel(ax1, sf, "Fathers of kids under 6",
                            f"n = {len(fathers_sub):,}")
    ym2 = plot_screen_panel(ax2, snf, "Childless men",
                            f"n = {len(nonfathers_sub):,} (no own HH children <18)")

    y_max = int(np.ceil(max(ym1, ym2) / 5) * 5) + 2
    ax1.set_ylim(0, y_max); ax2.set_ylim(0, y_max)

    handles = [mpatches.Patch(facecolor=COLORS_WHO[c], edgecolor="#AAAAAA",
                              linewidth=0.5, label=LABELS_WHO[c])
               for c in STACK_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=11,
               frameon=True, framealpha=0.85, edgecolor="#CCCCCC", fancybox=False,
               bbox_to_anchor=(0.5, 0.97), handlelength=1.5, handleheight=1.0)

    fig.suptitle(f"Screen time throughout the day — who's present? ({yr_label})",
                 fontsize=20, fontweight="bold", y=1.02)

    fig.text(0.5, -0.02, source_text, ha="center", fontsize=10, color="#999999")

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(OUT / filename, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"    ✓ {filename}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# GENERATE CHARTS FOR BOTH PERIODS
# ══════════════════════════════════════════════════════════════════════════════

configs = [
    (2003, 2023, "2003–2023", 30, "screentime_who_2003_2023.png",
     "Source: ATUS 2003–2023, employed men ages 25–54, weekdays.\n"
     "Fathers of kids <6 vs. childless men (no own HH children <18). Leisure = ATUS tier 1 = 12."),

    (2020, 2024, "2020–2024", 45, "screentime_who_2020_2024.png",
     "Source: ATUS 2020–2024, employed men ages 25–54, weekdays.\n"
     "Fathers of kids <6 vs. childless men (no own HH children <18). Leisure = ATUS tier 1 = 12."),
]

for yr_lo, yr_hi, yr_label, smooth, fname, source in configs:
    men = df[(df["PESEX"] == 1) & (df["TUYEAR"] >= yr_lo) & (df["TUYEAR"] <= yr_hi)]
    f_sub = men[men["is_parent"]]
    nf_sub = men[men["is_childless"]]
    print(f"\n{yr_label}: {len(f_sub):,} fathers, {len(nf_sub):,} childless men")
    make_screen_chart(f_sub, nf_sub, best_who, yr_label, source, fname, smooth)

print("\nDone!")
