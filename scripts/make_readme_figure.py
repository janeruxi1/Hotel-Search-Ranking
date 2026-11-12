"""Draw the README's summary figure from the recorded results (no data needed).

    python scripts/make_readme_figure.py   ->  reports/figures/00_readme_summary.png
"""
import json
from pathlib import Path

# --- shared README figure style (same block in every repo) ---------------------------------
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29d"
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def save(fig, path):
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print("wrote", path.name)
# ---------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "reports" / "metrics"


def rec(name):
    return json.loads((M / f"{name}.json").read_text(encoding="utf-8"))


p2, p4, p5 = rec("02_position_effects"), rec("04_policy_evaluation"), rec("05_ab_test_design")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [0.9, 1.3, 0.9]})

ax = axes[0]
r = p2["raw_ratios"]
vals = [r["algorithm/click_bool"]["pos1_over_pos30"], r["random/click_bool"]["pos1_over_pos30"]]
bars = ax.bar(["Expedia's ranking\n(naive)", "Randomly ordered\nsearches"], [v["ratio"] for v in vals],
              color=[GREY, BLUE], width=0.55)
for b, v in zip(bars, vals):
    ax.errorbar(b.get_x() + b.get_width() / 2, v["ratio"], yerr=[[v["ratio"] - v["lo"]], [v["hi"] - v["ratio"]]],
                color=INK, capsize=4, lw=1.2)
    ax.text(b.get_x() + b.get_width() / 2, v["hi"] + 0.6, f"{v['ratio']:.1f}×", ha="center", fontsize=11)
ax.set_ylim(0, 21)
ax.set_ylabel("clicks at position 1 ÷ position 30")
ax.grid(axis="x", visible=False)
f = p2["naive_over_random_ratio"]["click_bool"]["pos1_over_pos30"]["factor"]
ax.set_title(f"1 · A naive reading overstates\nthe top slot {f:.1f}×")

ax = axes[1]
fr = p4["frontier_exploratory"]
ax.plot([100 * x["bookings"] for x in fr], [x["value"] for x in fr], color=BLUE, lw=2, alpha=0.6)
pol = p4["policies"]
names = {"B1_reviews_first": "Reviews first", "B2_cheapest_first": "Cheapest first\n(the proposal)",
         "M1_most_likely_booked": "Model: most likely booked", "M2_highest_expected_value": "Model: highest value",
         "logged_random_order": "Random order"}
offsets = {"B1_reviews_first": (-8, 8, "right"), "B2_cheapest_first": (10, -4, "left"),
           "M1_most_likely_booked": (-8, -16, "right"), "M2_highest_expected_value": (-8, 6, "right"),
           "logged_random_order": (10, -4, "left")}
for k, lab in names.items():
    v = pol[k]
    c = ORANGE if k == "B2_cheapest_first" else (GREY if k in ("logged_random_order", "B1_reviews_first") else BLUE)
    ax.plot(100 * v["bookings_per_search"], v["value_per_search_usd"], "o", ms=10, color=c, mec="white", mew=2)
    dx, dy, ha = offsets[k]
    ax.annotate(lab, (100 * v["bookings_per_search"], v["value_per_search_usd"]), (dx, dy),
                textcoords="offset points", ha=ha, fontsize=10)
b = next(x for x in fr if abs(x["lambda"] - 0.3) < 1e-9)
ax.plot(100 * b["bookings"], b["value"], "D", ms=9, color=BLUE, mec="white", mew=2)
ax.annotate("Blend (the test arm)", (100 * b["bookings"], b["value"]), (8, -4), textcoords="offset points",
            fontsize=10, fontweight="bold")
ax.set_xlabel("expected bookings per 100 searches")
ax.set_ylabel("expected booking value per search ($)")
ax.set_xlim(13.0, 15.9)
ax.set_title("2 · Cheapest first loses on both counts;\na model blend beats reviews first on both")

ax = axes[2]
vals = [p5["n_primary"], p5["n_per_arm"]]
bars = ax.bar(["To detect the\nbooking lift", "To protect booking\nvalue (2% guardrail)"], vals,
              color=[GREY, BLUE], width=0.55)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 15000, f"{v:,}", ha="center", fontsize=11)
ax.set_ylim(0, max(vals) * 1.2)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
ax.set_ylabel("clicked searches per arm")
ax.grid(axis="x", visible=False)
ax.set_title("3 · The A/B test is sized by\nthe guardrail, not the lift")

save(fig, ROOT / "reports" / "figures" / "00_readme_summary.png")


# ---- hero: which ranking deserves the A/B test? ------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4.8))
fr = p4["frontier_exploratory"]
ax.plot([100 * x["bookings"] for x in fr], [x["value"] for x in fr], color=BLUE, lw=2, alpha=0.5)
ax.text(100 * fr[3]["bookings"] - 0.95, fr[3]["value"] + 1.9, "blends of the two model rankings", color=MUTED,
        fontsize=10)
rb = pol["B1_reviews_first"]
ax.axhline(rb["value_per_search_usd"], color=GREY, lw=1, ls=(0, (3, 3)))
ax.axvline(100 * rb["bookings_per_search"], color=GREY, lw=1, ls=(0, (3, 3)))
ax.text(15.55, 49.6, "better than reviews first\non both counts", color=MUTED, fontsize=10)
style = {"B1_reviews_first": (GREY, "Reviews first (test arm 1)", (-10, -14, "right")),
         "B2_cheapest_first": (ORANGE, "Cheapest first: the proposal, rejected", (10, 0, "left")),
         "M1_most_likely_booked": (GREY, "Model: most likely booked", (-10, -14, "right")),
         "M2_highest_expected_value": (GREY, "Model: highest value", (-10, 8, "right")),
         "logged_random_order": (GREY, "Random order", (10, 0, "left"))}
for k, (c, lab, (dx, dy, ha)) in style.items():
    v = pol[k]
    ax.plot(100 * v["bookings_per_search"], v["value_per_search_usd"], "o", ms=10, color=c, mec="white", mew=2,
            zorder=3)
    ax.annotate(lab, (100 * v["bookings_per_search"], v["value_per_search_usd"]), (dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=10.5)
b = next(x for x in fr if abs(x["lambda"] - 0.3) < 1e-9)
ax.plot(100 * b["bookings"], b["value"], "D", ms=11, color=BLUE, mec="white", mew=2, zorder=4)
ax.annotate(f"Blend (test arm 2): {100 * b['bookings']:.2f} bookings, \\${b['value']:.2f}", (100 * b["bookings"], b["value"]),
            (10, 0), textcoords="offset points", va="center", fontsize=10.5, fontweight="bold")
ax.set_xlim(13.0, 16.9)
ax.set_xlabel("expected bookings per 100 searches (23,165 held-out random-order searches)")
ax.set_ylabel("expected booking value\nper search ($)")
ax.set_title("Don't test \"cheapest first\": it loses on bookings and on value. Test reviews first and a model\n"
             "blend that beats it on both")
save(fig, ROOT / "reports" / "figures" / "00_readme_hero.png")
