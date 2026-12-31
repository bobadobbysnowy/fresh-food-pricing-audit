"""Event study and difference-in-differences around a price change, with randomization
inference and a simulation-based power analysis. All data here is synthetic.

The setting: a chain puts electronic shelf labels in some of its stores on one day, and
the audit asks whether shelf prices in those stores then rose relative to the others.
Log shelf prices of item i in store s on day t follow

    ln p_sit = a_si + g_t + u_s,week + tau_s,t + e_sit,

with a store-item level a_si, a chain-wide day effect g_t (drift and promotions), a
store-week shock u (which makes days within a store correlated), the effect tau in
treated stores after the event, and day-level noise e (promotions, misread tags).

Because u is shared by every item in a store for a week, a store, not a store-item,
is the independent unit. Standard errors are clustered by store, and the main test is
randomization inference: under the sharp null of no effect anywhere, every way of
choosing the treated stores was equally likely, so the observed estimate is compared
with its distribution over all such choices. That test is exact with few stores, where
clustered standard errors are not.
"""

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats

from .simulate import world

EVENT_WEEK = 5
EFFECT_PATH = {0: 0.02, 1: 0.04}          # by week since the event; later weeks keep the last value


def _effect(event_weeks, path):
    keys = sorted(path)
    out = np.zeros(len(event_weeks))
    for k in keys:
        out[event_weeks >= k] = path[k]
    return out


def _panel_array(rng, n_stores, n_treated, n_items, weeks, event_week, path, store_week_sd, noise_sd, levels=None):
    days = 7 * weeks
    week = np.arange(days) // 7
    treated = np.zeros(n_stores, dtype=bool)
    treated[rng.choice(n_stores, n_treated, replace=False)] = True
    if levels is None:
        levels = np.log(rng.uniform(0.7, 12, n_items))[None, :] + rng.normal(0, 0.04, (n_stores, 1))
    a = levels + rng.normal(0, 0.02, (n_stores, n_items))
    g = 0.0005 * np.arange(days) + rng.normal(0, 0.01, days)
    u = rng.normal(0, store_week_sd, (n_stores, weeks))[:, week]
    tau = treated[:, None] * _effect(week - event_week, path)[None, :]
    y = a[:, :, None] + g[None, None, :] + (u + tau)[:, None, :] + rng.normal(0, noise_sd, (n_stores, n_items, days))
    return y, treated


def price_panel(n_stores=12, n_treated=6, weeks=10, event_week=EVENT_WEEK, path=None, store_week_sd=0.01,
                noise_sd=0.03, seed=5) -> pd.DataFrame:
    """Daily log shelf prices for every store and item, with a planted effect path in the treated stores."""
    path = EFFECT_PATH if path is None else path
    rng = np.random.default_rng(seed)
    stores, products = world(n_stores, seed)
    levels = np.log([[p["base"] * s["level"] for p in products] for s in stores])
    y, treated = _panel_array(rng, n_stores, n_treated, len(products), weeks, event_week, path, store_week_sd, noise_sd, levels)
    S, I, D = y.shape
    s, i, t = np.meshgrid(np.arange(S), np.arange(I), np.arange(D), indexing="ij")
    week = t.ravel() // 7
    return pd.DataFrame({"store_id": np.array([x["store_id"] for x in stores])[s.ravel()],
                         "upc": np.array([p["upc"] for p in products])[i.ravel()],
                         "day": t.ravel(), "week": week, "event_week": week - event_week,
                         "treated": treated[s.ravel()], "ln_price": y.ravel()})


def _two_way_demean(v, cell, day):
    """Remove store-item and day means from a balanced panel (exact for balanced data)."""
    v = np.asarray(v, dtype=float)
    return (v - pd.Series(v).groupby(cell).transform("mean").to_numpy()
            - pd.Series(v).groupby(day).transform("mean").to_numpy() + v.mean())


def _cluster_ols(y, X, groups, absorbed):
    """OLS without intercept on demeaned data, with store-clustered errors and the usual small-sample factor."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    G = len(np.unique(groups))
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        sg = X[groups == g].T @ e[groups == g]
        meat += np.outer(sg, sg)
    n, k = X.shape
    c = G / (G - 1) * (n - 1) / (n - k - absorbed)
    return beta, c * XtX_inv @ meat @ XtX_inv, G


def _check_balanced(panel):
    counts = panel.groupby(["store_id", "upc"]).size()
    if counts.nunique() != 1 or len(panel) != len(counts) * panel["day"].nunique():
        raise ValueError("The panel must be balanced: every store-item observed on every day.")


def _assignments(n, k, max_enumerate=20000, draws=2000, seed=0):
    """All ways to choose k treated stores of n if there are few enough, else a random sample of them."""
    if math.comb(n, k) <= max_enumerate:
        out = np.zeros((math.comb(n, k), n), dtype=bool)
        for r, c in enumerate(itertools.combinations(range(n), k)):
            out[r, list(c)] = True
        return out, True
    rng = np.random.default_rng(seed)
    out = np.zeros((draws, n), dtype=bool)
    for r in range(draws):
        out[r, rng.choice(n, k, replace=False)] = True
    return out, False


def _ri_pvalue(store_change, treated, **kw):
    """Two-sided randomization p-value of the difference in mean pre-to-post change, treated minus control."""
    A, exact = _assignments(len(treated), int(treated.sum()), **kw)
    k = treated.sum()
    stat = lambda m: (m @ store_change) / k - ((~m) @ store_change) / (len(treated) - k)
    obs = stat(treated[None, :])[0]
    dist = stat(A)
    p = np.mean(np.abs(dist) >= abs(obs) - 1e-12)
    if not exact:   # count the observed assignment once so the sampled test stays valid
        p = (np.sum(np.abs(dist) >= abs(obs) - 1e-12) + 1) / (len(dist) + 1)
    return float(p), exact, len(A)


def did(panel: pd.DataFrame, event_week=0) -> dict:
    """Two-way fixed effects difference-in-differences: ln price on treated x post, with
    store-item and day effects. On a balanced panel with one event date this equals the
    difference in mean pre-to-post change between treated and control stores."""
    _check_balanced(panel)
    post = (panel["event_week"] >= event_week).to_numpy()
    tp = (panel["treated"].to_numpy() & post).astype(float)
    cell, day = (panel["store_id"] + ":" + panel["upc"]).to_numpy(), panel["day"].to_numpy()
    y = _two_way_demean(panel["ln_price"], cell, day)
    x = _two_way_demean(tp, cell, day)[:, None]
    groups = pd.factorize(panel["store_id"])[0]
    beta, V, G = _cluster_ols(y, x, groups, absorbed=panel["day"].nunique())
    se = math.sqrt(V[0, 0])
    tcrit = stats.t.ppf(0.975, G - 1)
    by_store = panel.assign(post=post).groupby(["store_id", "post"])["ln_price"].mean().unstack()
    change = (by_store[True] - by_store[False]).to_numpy()
    treated = panel.groupby("store_id")["treated"].first().to_numpy()
    p_ri, exact, n_assign = _ri_pvalue(change, treated)
    b = float(beta[0])
    return {"estimate": b, "percent": math.expm1(b), "se": se, "ci_low": b - tcrit * se, "ci_high": b + tcrit * se,
            "p_cluster": float(2 * stats.t.sf(abs(b) / se, G - 1)), "p_randomization": p_ri, "ri_exact": exact,
            "ri_assignments": n_assign, "stores": G, "treated_stores": int(treated.sum()), "rows": len(panel),
            "simple_did": float(change[treated].mean() - change[~treated].mean())}


def event_study(panel: pd.DataFrame, reference=-1) -> tuple[pd.DataFrame, dict]:
    """Effect by week relative to the event (week -1 is the reference), with store-clustered
    95% intervals, and an F test that all pre-event coefficients are zero."""
    _check_balanced(panel)
    weeks = sorted(w for w in panel["event_week"].unique() if w != reference)
    cell, day = (panel["store_id"] + ":" + panel["upc"]).to_numpy(), panel["day"].to_numpy()
    tr = panel["treated"].to_numpy()
    X = np.column_stack([_two_way_demean((tr & (panel["event_week"].to_numpy() == w)).astype(float), cell, day)
                         for w in weeks])
    y = _two_way_demean(panel["ln_price"], cell, day)
    groups = pd.factorize(panel["store_id"])[0]
    beta, V, G = _cluster_ols(y, X, groups, absorbed=panel["day"].nunique())
    se = np.sqrt(np.diag(V))
    tcrit = stats.t.ppf(0.975, G - 1)
    table = pd.DataFrame({"event_week": weeks, "coef": beta, "se": se, "ci_low": beta - tcrit * se, "ci_high": beta + tcrit * se})
    pre = [n for n, w in enumerate(weeks) if w < 0]
    b, Vp = beta[pre], V[np.ix_(pre, pre)]
    F = float(b @ np.linalg.solve(Vp, b)) / len(pre)
    return table, {"pre_weeks": len(pre), "F": F, "p": float(stats.f.sf(F, len(pre), G - 1))}


def did_power(n_stores, effect, n_items=24, weeks=8, runs=300, alpha=0.05, store_week_sd=0.01, noise_sd=0.03, seed=0) -> float:
    """Share of simulated studies in which the randomization test rejects at `alpha`.

    Half the stores are treated, half the weeks come after the event, and the effect is
    a step of `effect` in log price. Each run draws a new world and a new treated set.
    """
    rng = np.random.default_rng(seed)
    k = n_stores // 2
    A, exact = _assignments(n_stores, k, seed=seed)
    half = weeks // 2
    post = (np.arange(7 * weeks) // 7) >= half
    hits = 0
    for _ in range(runs):
        y, treated = _panel_array(rng, n_stores, k, n_items, weeks, half, {0: effect}, store_week_sd, noise_sd)
        change = y[:, :, post].mean(axis=(1, 2)) - y[:, :, ~post].mean(axis=(1, 2))
        stat = lambda m: (m @ change) / k - ((~m) @ change) / (n_stores - k)
        obs = stat(treated[None, :])[0]
        dist = np.abs(stat(A))
        p = np.mean(dist >= abs(obs) - 1e-12) if exact else (np.sum(dist >= abs(obs) - 1e-12) + 1) / (len(dist) + 1)
        hits += p < alpha
    return hits / runs


def smallest_p_value(n_stores, n_treated=None) -> float:
    """The smallest two-sided randomization p-value any study of this size can reach."""
    n_treated = n_stores // 2 if n_treated is None else n_treated
    m = math.comb(n_stores, n_treated)
    return (2 if 2 * n_treated == n_stores else 1) / m
