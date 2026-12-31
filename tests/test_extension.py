"""Tests for the dynamic pricing and study design extension. None of them needs a database.
Every method is checked against a known answer: a planted effect, a closed form, an
independent implementation or a brute-force search."""

import itertools
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy.stats import poisson
from statsmodels.stats.multitest import multipletests

from pricing_audit import causal, cli, demand, markdown, multiple, simulate


# ------------------------------------------------------------------------- demand
@pytest.fixture(scope="module")
def small_panel():
    return demand.demand_panel(n_stores=8, days=42, seed=11)


def test_demand_panel_is_repeatable_and_complete(small_panel):
    again = demand.demand_panel(n_stores=8, days=42, seed=11)
    pd.testing.assert_frame_equal(small_panel, again)
    assert len(small_panel) == 8 * len(simulate.ITEMS) * 42
    assert (small_panel["units"] >= 0).all()
    assert (small_panel["price"] <= small_panel["list_price"] + 0.005).all()
    assert small_panel["price"].lt(small_panel["list_price"] - 0.005).mean() > 0.1   # prices do move


def test_ppml_recovers_the_planted_elasticities(small_panel):
    est = demand.estimate_elasticities(small_panel)
    z = (est["ppml"] - est["planted"]) / est["ppml_se"]
    assert (z.abs() < 4).all()
    assert (est["ppml"] - est["planted"]).abs().mean() < 0.15


def test_no_price_response_means_no_elasticity():
    flat = {c: 0.0 for c in demand.ELASTICITY}
    est = demand.estimate_elasticities(demand.demand_panel(n_stores=8, days=42, seed=12, elasticity=flat))
    assert ((est["ppml"] / est["ppml_se"]).abs() < 4).all()


# ----------------------------------------------------------------------- markdown
TINY = markdown.Item("test item", "produce", 4.0, stock=3, days=2, base=1.5, decay=0.7, elasticity=-2.0, waste_cost=0.5)
TINY_LADDER = (0.0, 0.3, 0.6)


def test_transitions_are_probability_distributions():
    sales, P = markdown._transitions(2.7, 12)
    assert np.allclose(P.sum(axis=1), 1)
    assert np.all(np.triu(P, 1) == 0)                       # stock never goes up
    assert np.all(sales <= np.arange(13) + 1e-12) and np.all(sales <= 2.7 + 1e-12)
    assert markdown._transitions(2.7, 40)[0][40] == pytest.approx(2.7, abs=1e-9)   # with ample stock, sales equal demand


def test_dynamic_program_matches_brute_force():
    """Enumerate every policy that never raises a price and check that none beats the DP."""
    policy, V = markdown.solve(TINY, TINY_LADDER)
    J, X = len(TINY_LADDER), TINY.stock + 1
    states = [(x, k) for x in range(X) for k in range(J)]
    best = -math.inf
    for first in range(J):
        for second in itertools.product(*[range(k, J) for _, k in states]):
            table = np.zeros((2, X, J), dtype=int)
            table[0] = first
            for (x, k), j in zip(states, second):
                table[1, x, k] = j
            best = max(best, markdown.evaluate(TINY, table, TINY_LADDER)["net"])
    assert V[0, TINY.stock, 0] == pytest.approx(best, abs=1e-9)
    assert markdown.evaluate(TINY, policy, TINY_LADDER)["net"] == pytest.approx(best, abs=1e-9)


def test_one_day_problem_has_a_closed_form():
    item = replace(TINY, days=1, stock=5)
    def value(d):
        mean = item.base * (1 - d) ** item.elasticity
        sold = sum(min(s, item.stock) * poisson.pmf(s, mean) for s in range(200))
        return item.list_price * (1 - d) * sold - item.waste_cost * (item.stock - sold)
    best = max(markdown.LADDER, key=value)
    policy, V = markdown.solve(item)
    assert markdown.LADDER[policy[0, item.stock, 0]] == best
    assert V[0, item.stock, 0] == pytest.approx(value(best), rel=1e-9)


@pytest.mark.parametrize("item", markdown.ITEMS, ids=lambda i: i.name)
def test_optimal_policy_beats_every_fixed_rule(item):
    rows = {r["policy"]: r for r in markdown.compare(item)}
    best = rows["optimal (dynamic programming)"]["net"]
    assert all(r["net"] <= best + 1e-9 for r in rows.values())


def test_inelastic_demand_is_never_marked_down():
    item = replace(markdown.ITEMS[0], elasticity=0.0)
    policy, _ = markdown.solve(item)
    assert (policy[:, :, 0] == 0).all()


def test_fixed_rules_cut_on_schedule_and_never_raise_prices():
    item = markdown.ITEMS[0]
    table = markdown.fixed_rule(item, {2: 0.3, 1: 0.5})
    assert (table[:2, :, 0] == 0).all()
    assert (table[2, :, 0] == markdown.LADDER.index(0.3)).all() and (table[3, :, 0] == markdown.LADDER.index(0.5)).all()
    assert (table >= np.arange(len(markdown.LADDER))[None, None, :]).all()


def test_simulation_agrees_with_exact_evaluation():
    item = markdown.ITEMS[0]
    for table in (markdown.solve(item)[0], markdown.fixed_rule(item, {1: 0.5})):
        exact = markdown.evaluate(item, table)
        mc = markdown.simulate(item, table, runs=20000, seed=3)
        assert abs(mc["net"] - exact["net"]) < 4 * mc["net_se"]
        assert mc["waste_units"] == pytest.approx(exact["waste_units"], abs=0.15)


def test_pricing_waste_higher_never_increases_waste():
    rows = markdown.waste_frontier(markdown.ITEMS[4], [0, 0.5, 1, 2, 4, 8])
    waste = [r["waste_units"] for r in rows]
    revenue = [r["revenue"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(waste, waste[1:]))
    assert all(b <= a + 1e-9 for a, b in zip(revenue, revenue[1:]))
    assert waste[-1] < 0.2 * waste[0]


def test_the_true_elasticity_is_the_best_assumption():
    for r in markdown.misspecification(markdown.ITEMS[0]):
        assert r["share_of_optimal"] <= 1 + 1e-12


# ---------------------------------------------------------------- event study / DiD
@pytest.fixture(scope="module")
def panel():
    return causal.price_panel(seed=5)


def test_did_equals_the_two_by_two_difference_and_finds_the_effect(panel):
    d = causal.did(panel)
    assert d["estimate"] == pytest.approx(d["simple_did"], abs=1e-12)
    post = panel["event_week"] >= 0
    planted = causal._effect(panel.loc[post & panel["treated"], "event_week"].to_numpy(), causal.EFFECT_PATH).mean()
    assert d["ci_low"] < planted < d["ci_high"]
    assert d["ri_exact"] and d["ri_assignments"] == math.comb(12, 6)
    assert d["p_randomization"] == pytest.approx(causal.smallest_p_value(12))


def test_did_matches_a_dummy_variable_regression():
    small = causal.price_panel(weeks=4, event_week=2, seed=6)
    small = small[small["upc"].isin(small["upc"].unique()[:6])].reset_index(drop=True)
    d = causal.did(small)
    small["tp"] = (small["treated"] & (small["event_week"] >= 0)).astype(float)
    small["cell"] = small["store_id"] + small["upc"]
    ref = smf.ols("ln_price ~ tp + C(cell) + C(day)", small).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(small["store_id"])[0]})
    assert d["estimate"] == pytest.approx(ref.params["tp"], abs=1e-10)
    assert d["se"] == pytest.approx(ref.bse["tp"], rel=0.03)


def test_no_effect_means_no_finding(panel):
    d = causal.did(causal.price_panel(seed=5, path={0: 0.0}))
    assert d["ci_low"] < 0 < d["ci_high"] and d["p_randomization"] > 0.05


def test_event_study_recovers_the_effect_path_and_flat_pre_trends(panel):
    table, pre = causal.event_study(panel)
    assert -1 not in set(table["event_week"])
    planted = causal._effect(table["event_week"].to_numpy(), causal.EFFECT_PATH)
    assert ((table["ci_low"] <= planted) & (planted <= table["ci_high"])).all()
    assert pre["p"] > 0.05


def test_unbalanced_panels_are_refused(panel):
    with pytest.raises(ValueError):
        causal.did(panel.iloc[1:])


def test_randomization_test_has_the_right_size_and_limits():
    assert causal.did_power(12, 0.0, runs=400, seed=1) <= 0.08
    assert causal.smallest_p_value(6) == pytest.approx(0.1)
    assert causal.did_power(6, 0.05, runs=50, seed=1) == 0.0      # 6 stores can never reach p < 0.05


def test_power_grows_with_stores_and_effect():
    a = causal.did_power(8, 0.01, runs=300, seed=2)
    b = causal.did_power(20, 0.01, runs=300, seed=2)
    c = causal.did_power(20, 0.02, runs=300, seed=2)
    assert a < b < c and c > 0.95


def test_sampled_assignments_are_used_for_many_stores():
    A, exact = causal._assignments(30, 15, draws=500, seed=0)
    assert not exact and A.shape == (500, 30) and (A.sum(axis=1) == 15).all()


# ------------------------------------------------------------------ many products
def test_benjamini_hochberg_by_hand_and_against_statsmodels():
    reject, adj = multiple.benjamini_hochberg([0.01, 0.04, 0.03, 0.2], q=0.05)
    assert reject.tolist() == [True, False, False, False]
    assert np.allclose(adj, [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = np.concatenate([rng.uniform(size=40), rng.uniform(0, 0.01, size=10)])
        ref_reject, ref_adj, _, _ = multipletests(p, alpha=0.1, method="fdr_bh")
        reject, adj = multiple.benjamini_hochberg(p, q=0.1)
        assert (reject == ref_reject).all() and np.allclose(adj, ref_adj)


@pytest.fixture(scope="module")
def targeted_frame():
    return simulate.frame_from_records(simulate.generate(n_shoppers=200, loyalty_effect=-0.01,
                                                         loyalty_items=multiple.TARGETED, seed=21))


def test_targeted_loyalty_price_reaches_only_the_chosen_items():
    recs = simulate.generate(n_shoppers=30, seed=3, loyalty_effect=-0.05, loyalty_items={0, 6})
    app = pd.DataFrame([r for r in recs if r["type"] == "app"]).pivot_table(
        index=["ts", "store_id", "upc"], columns="user_context", values="price").reset_index()
    targeted = app["upc"].isin([simulate._upc(0), simulate._upc(6)])
    assert (app.loc[targeted, "loyalty"] < app.loc[targeted, "guest"]).all()
    assert (app.loc[~targeted, "loyalty"] == app.loc[~targeted, "guest"]).all()
    default = simulate.generate(n_shoppers=30, seed=3)
    assert default == simulate.generate(n_shoppers=30, seed=3, loyalty_items=range(len(simulate.ITEMS)))


def test_per_item_tests_match_a_dummy_regression_and_find_the_targets(targeted_frame):
    res = multiple.per_item_loyalty_tests(targeted_frame).set_index("upc")
    target = simulate._upc(multiple.TARGETED[0])
    from pricing_audit.analysis import prepare
    g = prepare(targeted_frame)
    g = g[(g["upc"] == target) & (g["markup"] <= 0.04)]
    ref = smf.ols("markup ~ loyalty + evening + C(store_id)", g).fit(cov_type="HC1")
    assert res.loc[target, "coef"] == pytest.approx(ref.params["loyalty"], abs=1e-10)
    assert res.loc[target, "se"] == pytest.approx(ref.bse["loyalty"], rel=1e-6)
    truth = res.index.isin([simulate._upc(i) for i in multiple.TARGETED])
    found = multiple.benjamini_hochberg(res["p_value"], 0.05)[0]
    assert (found & truth).sum() == len(multiple.TARGETED)
    assert (found & ~truth).sum() <= 1


def test_fdr_experiment_reports_each_rule():
    res = multiple.fdr_experiment(runs=4, n_shoppers=80)
    assert list(res.index) == ["unadjusted", "Bonferroni", "Benjamini-Hochberg"]
    assert res.loc["Bonferroni", "findings"] <= res.loc["Benjamini-Hochberg", "findings"] <= res.loc["unadjusted", "findings"]


# ------------------------------------------------------------------------ command line
@pytest.mark.parametrize("args", [["markdown"], ["did"], ["did-power", "--stores", "8", "--runs", "20"]])
def test_extension_commands_run(args, capsys):
    assert cli.main(args) == 0
    assert capsys.readouterr().out.strip()
