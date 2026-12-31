"""Testing many products at once: a loyalty-price test for each item, and control of the
false discovery rate with the Benjamini-Hochberg procedure.

An audit that asks "which of these 24 items are priced differently for loyalty
members?" runs 24 tests. At the 5% level, about one in twenty items with no effect
shows a significant result by chance. Bonferroni (reject when p < alpha / m) keeps the
chance of even one false finding below alpha but loses power. Benjamini-Hochberg keeps
the expected share of false findings among all findings below q.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .analysis import prepare
from .simulate import ITEMS, _upc, frame_from_records, generate


def benjamini_hochberg(p, q=0.05):
    """Step-up procedure. Returns (reject, adjusted p-values), in the input order.

    Sort the m p-values, find the largest rank i with p_(i) <= q i / m, and reject the
    i smallest. The adjusted p-value of rank i is min over j >= i of m p_(j) / j, capped at 1.
    """
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    out = np.empty(m)
    out[order] = adjusted
    return out <= q, out


def per_item_loyalty_tests(df: pd.DataFrame, max_markup=0.04) -> pd.DataFrame:
    """For each item: markup ~ loyalty + evening with store effects, heteroskedasticity-consistent (HC1) errors.

    Lines charged more than `max_markup` above the tag are left out: they are scanning
    errors, reported separately by `analysis.discrepancies`, and a handful of them in one
    group would otherwise dominate an item's test. Store effects are removed by
    subtracting store means within the item, which gives the same coefficients as store
    dummies.
    """
    d = prepare(df)
    if max_markup is not None:
        d = d[d["markup"] <= max_markup]
    names = {_upc(i): n for i, (n, _, _) in enumerate(ITEMS)}
    rows = []
    for upc, g in d.groupby("upc"):
        cols = ["markup", "loyalty", "evening"]
        w = g[cols] - g.groupby("store_id")[cols].transform("mean")
        y, X = w["markup"].to_numpy(), w[["loyalty", "evening"]].to_numpy()
        n, k = len(y), X.shape[1] + g["store_id"].nunique()
        XtX_inv = np.linalg.inv(X.T @ X)
        b = XtX_inv @ X.T @ y
        e = y - X @ b
        V = XtX_inv @ (X.T * e ** 2) @ X @ XtX_inv * n / (n - k)
        se = float(np.sqrt(V[0, 0]))
        rows.append({"upc": upc, "name": names.get(upc, upc), "lines": n, "coef": float(b[0]), "se": se,
                     "p_value": float(2 * stats.t.sf(abs(b[0]) / se, n - k))})
    return pd.DataFrame(rows)


def decisions(p, truth, alpha=0.05):
    """Findings, false findings and true findings for three rules at level alpha."""
    p, truth = np.asarray(p), np.asarray(truth, dtype=bool)
    rules = {"unadjusted": p < alpha, "Bonferroni": p < alpha / len(p), "Benjamini-Hochberg": benjamini_hochberg(p, alpha)[0]}
    return {name: {"found": int(r.sum()), "false": int((r & ~truth).sum()), "true": int((r & truth).sum())} for name, r in rules.items()}


TARGETED = (0, 4, 6, 11, 16, 17)   # strawberries, blueberries, salmon, greek yogurt, rotisserie chicken, sushi


def fdr_experiment(runs=100, n_shoppers=200, effect=-0.01, max_markup=0.04, targeted=TARGETED, alpha=0.05, seed=100) -> pd.DataFrame:
    """Repeat the 24-item audit on fresh synthetic data where only `targeted` items carry a
    loyalty price, and report each rule's false discovery rate, family-wise error rate
    and power."""
    truth = np.array([_upc(i) for i in range(len(ITEMS))])
    is_true = np.isin(truth, [_upc(i) for i in targeted])
    tally = {name: [] for name in ("unadjusted", "Bonferroni", "Benjamini-Hochberg")}
    for r in range(runs):
        res = per_item_loyalty_tests(frame_from_records(generate(n_shoppers=n_shoppers, loyalty_effect=effect,
                                                                 loyalty_items=targeted, seed=seed + r)), max_markup)
        res = res.set_index("upc").loc[truth]
        for name, v in decisions(res["p_value"], is_true, alpha).items():
            tally[name].append(v)
    m1 = int(is_true.sum())
    rows = []
    for name, vs in tally.items():
        found = np.array([v["found"] for v in vs])
        false = np.array([v["false"] for v in vs])
        true = np.array([v["true"] for v in vs])
        rows.append({"rule": name, "findings": found.mean(), "false_findings": false.mean(),
                     "fdr": float(np.mean(false / np.maximum(found, 1))), "fwer": float(np.mean(false > 0)),
                     "power": float(true.mean() / m1)})
    return pd.DataFrame(rows).set_index("rule")
