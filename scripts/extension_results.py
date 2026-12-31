"""Every number and figure for the dynamic pricing and study design extension.

    python scripts/extension_results.py             # print the numbers
    python scripts/extension_results.py --figures   # also write docs/figures/*.png (needs matplotlib)

All data is synthetic. Seeds are fixed, so the output is the same on every run.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pricing_audit import causal, demand, markdown, multiple   # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
pd.set_option("display.width", 160)


def header(text):
    print("\n" + text + "\n" + "-" * len(text))


def demand_results():
    header("1. Price elasticities, one panel (12 stores, 24 items, 56 days, seed 3)")
    panel = demand.demand_panel(seed=3)
    print("rows %d, mean units a day %.2f, share of zero days %.3f" % (len(panel), panel["units"].mean(), (panel["units"] == 0).mean()))
    one = demand.estimate_elasticities(panel)
    print(one.round(3).to_string())

    header("1b. Price elasticities over 20 panels (seeds 3 to 22)")
    fits = []
    for seed in range(3, 23):
        r = demand.estimate_elasticities(demand.demand_panel(seed=seed))
        r["covered"] = (r["ppml_low"] <= r["planted"]) & (r["planted"] <= r["ppml_high"])
        fits.append(r.reset_index())
    f = pd.concat(fits)
    g = f.groupby("category")
    summary = pd.DataFrame({"planted": g["planted"].first(), "ppml_mean": g["ppml"].mean(),
                            "ppml_bias": g["ppml"].mean() - g["planted"].first(), "ppml_sd": g["ppml"].std(),
                            "mean_se": g["ppml_se"].mean(), "covered_of_20": g["covered"].sum(),
                            "log_ols_mean": g["log_ols"].mean(), "log_ols_bias": g["log_ols"].mean() - g["planted"].first(),
                            "zero_share": g["zero_share"].mean()})
    print(summary.round(3).to_string())
    print("all categories: PPML intervals covered the planted value in %d of %d cases" % (f["covered"].sum(), len(f)))
    print("mean absolute bias: PPML %.3f, log OLS %.3f" % (summary["ppml_bias"].abs().mean(), summary["log_ols_bias"].abs().mean()))
    return one, summary


def markdown_results(estimates):
    header("2. Markdown policies, exact expected values (waste cost $0.30 a unit)")
    tables = {}
    for item in markdown.ITEMS:
        est = float(estimates.loc[item.category, "ppml"])
        rows = markdown.compare(item, assumed_elasticity=est)
        t = pd.DataFrame(rows).set_index("policy")
        tables[item.name] = t
        print("\n%s: %d units, %d days, list $%.2f, elasticity %.1f (estimated %.2f)" % (
            item.name, item.stock, item.days, item.list_price, item.elasticity, est))
        print(t[["revenue", "waste_units", "waste_share", "net", "share_of_optimal"]].round(3).to_string())

    header("2b. Cost of a wrong elasticity (net revenue as a share of the optimum)")
    rows = []
    for item in markdown.ITEMS:
        for r in markdown.misspecification(item):
            rows.append({"item": item.name, "factor": r["factor"], "share": r["share_of_optimal"]})
    print(pd.DataFrame(rows).pivot(index="item", columns="factor", values="share").round(3).to_string())

    header("2c. Monte Carlo check and overdispersed demand, strawberries (20,000 runs each)")
    straw = markdown.ITEMS[0]
    pol = markdown.solve(straw)[0]
    stair = markdown.fixed_rule(straw, markdown.RULES["30% then 50% over the last two days"])
    for name, p in (("optimal", pol), ("30% then 50%", stair)):
        exact = markdown.evaluate(straw, p)["net"]
        mc = markdown.simulate(straw, p, seed=1)
        od = markdown.simulate(straw, p, seed=1, overdispersion=0.3)
        print("%-13s exact %.2f  simulated %.2f (se %.2f)  with overdispersed demand %.2f (se %.2f), waste %.1f%%" % (
            name, exact, mc["net"], mc["net_se"], od["net"], od["net_se"], 100 * od["waste_share"]))

    header("2d. Waste frontier, greek yogurt (optimal policy as the disposal cost rises)")
    yog = markdown.ITEMS[4]
    costs = [0, 0.3, 1, 2, 3, 4, 6, 8, 12, 20]
    frontier = pd.DataFrame(markdown.waste_frontier(yog, costs))
    print(frontier.round(3).to_string(index=False))
    return tables, frontier


def causal_results():
    header("3. Difference-in-differences, 12 stores (6 treated), 24 items, 70 days, event on day 35 (seed 5)")
    panel = causal.price_panel(seed=5)
    post = panel["event_week"] >= 0
    planted = causal._effect(panel.loc[post & panel["treated"], "event_week"].to_numpy(), causal.EFFECT_PATH).mean()
    d = causal.did(panel)
    print("planted average effect over the post period %.4f" % planted)
    print("estimate %.4f (%.2f%%), store-clustered se %.4f, 95%% CI %.4f to %.4f, cluster p %.2g, randomization p %.4f (%d assignments, exact %s)"
          % (d["estimate"], 100 * d["percent"], d["se"], d["ci_low"], d["ci_high"], d["p_cluster"], d["p_randomization"],
             d["ri_assignments"], d["ri_exact"]))
    print("simple 2x2 difference of store means %.6f, regression %.6f" % (d["simple_did"], d["estimate"]))
    table, pre = causal.event_study(panel)
    table["planted"] = causal._effect(table["event_week"].to_numpy(), causal.EFFECT_PATH)
    table["covers"] = (table["ci_low"] <= table["planted"]) & (table["planted"] <= table["ci_high"])
    print(table.round(4).to_string(index=False))
    print("pre-event coefficients jointly zero: F = %.2f on %d and %d df, p = %.3f" % (pre["F"], pre["pre_weeks"], d["stores"] - 1, pre["p"]))
    placebo = causal.did(causal.price_panel(seed=5, path={0: 0.0}))
    print("same panel without the effect: estimate %.4f, 95%% CI %.4f to %.4f, randomization p %.3f"
          % (placebo["estimate"], placebo["ci_low"], placebo["ci_high"], placebo["p_randomization"]))
    return table


def power_results():
    header("4. Power of the randomization test (alpha 0.05, 1,000 simulated studies per cell, 8 weeks, half treated)")
    stores, effects = (8, 12, 20, 30), (0.005, 0.01, 0.02)
    grid = pd.DataFrame({e: [causal.did_power(n, e, runs=1000, seed=10) for n in stores] for e in effects}, index=stores)
    grid.index.name = "stores"
    print(grid.round(3).to_string())
    print("false positive rate with no effect, 12 stores: %.3f" % causal.did_power(12, 0.0, runs=1000, seed=10))
    print("smallest possible p-value: " + ", ".join("%d stores %.4f" % (n, causal.smallest_p_value(n)) for n in (6, 8, 12)))
    print("power with 6 stores and a 5%% effect: %.3f" % causal.did_power(6, 0.05, runs=200, seed=10))
    items = pd.Series({n: causal.did_power(12, 0.01, n_items=n, runs=1000, seed=10) for n in (6, 24, 96)}, name="power")
    print("12 stores, 1% effect, by items per store:")
    print(items.round(3).to_string())
    no_shock = causal.did_power(12, 0.01, runs=1000, seed=10, store_week_sd=0.0)
    print("12 stores, 1%% effect, 24 items, no store-week shocks: %.3f" % no_shock)
    return grid


def fdr_results():
    header("5. Loyalty tests on 24 items, 6 targeted with a 1% loyalty price (200 audits of 200 shoppers, alpha 0.05)")
    res = multiple.fdr_experiment(runs=200)
    print(res.round(3).to_string())
    print("Benjamini-Hochberg bound q * m0 / m = %.4f" % (0.05 * 18 / 24))


def figures(estimates, frontier_rows, yog_table, es_table, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "normal",
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "legend.frameon": False, "legend.labelcolor": INK2, "savefig.dpi": 160})

    def elasticity(ax):
        cats = list(estimates.sort_values("planted").index)
        x = np.arange(len(cats))
        e = estimates.loc[cats]
        ax.scatter(x, e["planted"], marker="_", s=420, color=INK, linewidths=2, label="planted", zorder=3)
        ax.errorbar(x - 0.12, e["ppml"], yerr=[e["ppml"] - e["ppml_low"], e["ppml_high"] - e["ppml"]], fmt="o", ms=6,
                    color=BLUE, lw=2, capsize=0, label="PPML, 95% CI", zorder=4)
        ax.scatter(x + 0.12, e["log_ols"], marker="s", s=36, color=ORANGE, label="log OLS (zero days dropped)", zorder=4)
        ax.set_xticks(x, cats)
        ax.set_ylabel("price elasticity")
        ax.set_title("Elasticity by category, one synthetic panel")
        ax.legend(loc="lower right", fontsize=8.5)

    def frontier(ax):
        f = pd.DataFrame(frontier_rows)
        ax.plot(100 * f["waste_share"], f["revenue"], color=BLUE, lw=2, marker="o", ms=5, zorder=3)
        ax.annotate("optimal policy as disposal\ncost rises from \\$0 to \\$20", (100 * f["waste_share"].iloc[3], f["revenue"].iloc[3]),
                    xytext=(9, -26), textcoords="offset points", fontsize=8.5, color=INK2)
        for name, short in (("no markdown", "no markdown"), ("30% off on the last day", "30% last day"),
                            ("50% off on the last day", "50% last day"), ("30% then 50% over the last two days", "30% then 50%")):
            r = yog_table.loc[name]
            ax.scatter(100 * r["waste_share"], r["revenue"], color=ORANGE, s=48, zorder=4, edgecolor="white", linewidth=1.5)
            ax.annotate(short, (100 * r["waste_share"], r["revenue"]), xytext=(6, -3), textcoords="offset points",
                        fontsize=8.5, color=INK2)
        ax.set_xlabel("expected share of stock thrown away (%)")
        ax.set_ylabel("expected revenue ($)")
        ax.set_title("Greek yogurt (elasticity -0.8): revenue against waste")

    def event(ax):
        t = es_table
        ax.axhline(0, color=AXIS, lw=1)
        ax.axvline(-0.5, color=AXIS, lw=1, ls=":")
        weeks = np.arange(t["event_week"].min(), t["event_week"].max() + 1)
        ax.step(weeks, 100 * causal._effect(weeks, causal.EFFECT_PATH), where="mid", color=INK2, lw=1.5, ls="--", label="planted")
        ax.errorbar(t["event_week"], 100 * t["coef"], yerr=[100 * (t["coef"] - t["ci_low"]), 100 * (t["ci_high"] - t["coef"])],
                    fmt="o", ms=6, color=BLUE, lw=2, capsize=0, label="estimate, 95% CI")
        ax.scatter([-1], [0], s=40, facecolor="white", edgecolor=BLUE, linewidth=1.5, zorder=5)
        ax.set_xlabel("weeks since the shelf-label rollout (week -1 is the reference)")
        ax.set_ylabel("effect on shelf price (%)")
        ax.set_title("Event study, 6 treated and 6 control stores")
        ax.legend(loc="upper left", fontsize=8.5)

    def power(ax):
        for e, color in zip(grid.columns, (BLUE, ORANGE, AQUA)):
            ax.plot(grid.index, grid[e], color=color, lw=2, marker="o", ms=5)
            ax.annotate("%.1f%% effect" % (100 * e), (grid.index[-1], grid[e].iloc[-1]), xytext=(6, -3 if e != 0.005 else -8),
                        textcoords="offset points", fontsize=8.5, color=INK2)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
        ax.text(22.5, 0.765, "80% power", fontsize=8.5, color=INK2)
        ax.set_xlim(7, 36)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(list(grid.index))
        ax.set_xlabel("stores in the study (half treated)")
        ax.set_ylabel("power at the 5% level")
        ax.set_title("How many stores a real study needs")

    os.makedirs(OUT, exist_ok=True)
    for name, fn, size in (("elasticity", elasticity, (6.4, 4)), ("markdown-frontier", frontier, (6.4, 4)),
                           ("event-study", event, (6.4, 4)), ("power", power, (6.4, 4))):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        fn(ax)
        fig.savefig(os.path.join(OUT, name + ".png"), facecolor="white")
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    for ax, fn in zip(axes.ravel(), (elasticity, frontier, event, power)):
        fn(ax)
    fig.savefig(os.path.join(OUT, "overview.png"), facecolor="white")
    plt.close(fig)
    print("\nfigures written to docs/figures/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    one, _ = demand_results()
    tables, frontier = markdown_results(one)
    es = causal_results()
    grid = power_results()
    fdr_results()
    if a.figures:
        figures(one, frontier, tables[markdown.ITEMS[4].name], es, grid)


if __name__ == "__main__":
    main()
