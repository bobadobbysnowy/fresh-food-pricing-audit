"""Demand for perishables: a synthetic sales panel with price elasticities planted by
category, and their estimation. No real stores or sales.

Daily units sold of item i in store s on day t follow

    E[units] = exp(a_si + d_t + e_c * ln price_sit),

with e_c the elasticity of the item's category, a_si a store-item level and d_t a day
effect (weekday pattern plus a chain-wide shock). Units are Poisson around a gamma
multiplier, so they are overdispersed and often zero for slow items. Prices move with
weekly promotions and same-day clearance markdowns, drawn independently of demand.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from .simulate import world

ELASTICITY = {"produce": -1.8, "seafood": -2.2, "meat": -1.4, "dairy": -0.8, "bakery": -2.0, "prepared": -2.6}
WEEKDAY = [0.0, -0.10, -0.08, -0.05, 0.05, 0.25, 0.20]   # log demand by weekday, Monday first
OVERDISPERSION = 0.2                                       # variance of the gamma multiplier


def demand_panel(n_stores=12, days=56, seed=3, elasticity=None, overdispersion=OVERDISPERSION):
    """One row per store, item and day: price, units sold and the planted elasticity."""
    elasticity = elasticity or ELASTICITY
    rng = np.random.default_rng(seed)
    stores, products = world(n_stores, seed)
    n_s, n_p = len(stores), len(products)
    store_size = rng.normal(0, 0.25, n_s)
    item_rate = np.log(rng.uniform(0.5, 8, n_p))                    # units a day at list price in an average store
    day_effect = np.array([WEEKDAY[t % 7] for t in range(days)]) + rng.normal(0, 0.08, days)
    level = np.array([s["level"] for s in stores])
    base = np.array([p["base"] for p in products])
    e = np.array([elasticity[p["category"]] for p in products])

    weeks = days // 7 + 1
    promo = np.where(rng.random((n_s, n_p, weeks)) < 0.2, rng.choice([0.1, 0.2, 0.3], (n_s, n_p, weeks)), 0.0)
    clearance = np.where(rng.random((n_s, n_p, days)) < 0.08, rng.choice([0.2, 0.3, 0.4, 0.5], (n_s, n_p, days)), 0.0)
    list_price = level[:, None] * base[None, :]
    week_of = np.arange(days) // 7
    discount = 1 - (1 - promo[:, :, week_of]) * (1 - clearance)
    price = np.round(list_price[:, :, None] * (1 - discount), 2)

    log_mean = (store_size[:, None, None] + item_rate[None, :, None] + day_effect[None, None, :]
                + e[None, :, None] * np.log(price / list_price[:, :, None]))
    shape = 1 / overdispersion if overdispersion > 0 else None
    mult = rng.gamma(shape, 1 / shape, log_mean.shape) if shape else 1.0
    units = rng.poisson(np.exp(log_mean) * mult)

    s_idx, p_idx, t_idx = np.meshgrid(np.arange(n_s), np.arange(n_p), np.arange(days), indexing="ij")
    return pd.DataFrame({
        "store_id": np.array([s["store_id"] for s in stores])[s_idx.ravel()],
        "upc": np.array([p["upc"] for p in products])[p_idx.ravel()],
        "name": np.array([p["name"] for p in products])[p_idx.ravel()],
        "category": np.array([p["category"] for p in products])[p_idx.ravel()],
        "day": t_idx.ravel(), "weekday": t_idx.ravel() % 7,
        "list_price": np.repeat(list_price.ravel(), days), "price": price.ravel(),
        "units": units.ravel(), "true_elasticity": e[p_idx.ravel()],
    })


def _fit_terms(model, categories):
    ci = model.conf_int()
    out = {}
    for c in categories:
        term = "lnp:C(category)[%s]" % c
        out[c] = (float(model.params[term]), float(model.bse[term]), float(ci.loc[term, 0]), float(ci.loc[term, 1]))
    return out


def estimate_elasticities(panel: pd.DataFrame) -> pd.DataFrame:
    """Elasticity by category from a log-log demand model with store-item and day effects.

    The main estimate is Poisson pseudo-maximum likelihood (PPML): ln E[units] is linear
    in ln price, so the price coefficient is the elasticity, and days with zero sales are
    kept. It is consistent under any variance pattern, so the overdispersion does not
    bias it. For comparison, OLS of ln units on ln price drops the zero days; that
    selection and the retransformation of logs both bias it. Standard errors are
    clustered by store-item.
    """
    d = panel.copy()
    d["lnp"] = np.log(d["price"])
    d["cell"] = d["store_id"] + ":" + d["upc"]
    cats = sorted(d["category"].unique())
    rhs = "lnp:C(category) + C(cell) + C(day)"
    groups = pd.factorize(d["cell"])[0]
    ppml = smf.glm("units ~ " + rhs, d, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": groups})
    pos = d[d["units"] > 0]
    ols = smf.ols("np.log(units) ~ " + rhs, pos).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(pos["cell"])[0]})
    a, b = _fit_terms(ppml, cats), _fit_terms(ols, cats)
    truth = d.groupby("category")["true_elasticity"].first()
    zero = d.groupby("category")["units"].apply(lambda u: float((u == 0).mean()))
    items = d.groupby("category")["upc"].nunique()
    rows = [{"category": c, "items": int(items[c]), "zero_share": zero[c], "planted": float(truth[c]),
             "ppml": a[c][0], "ppml_se": a[c][1], "ppml_low": a[c][2], "ppml_high": a[c][3],
             "log_ols": b[c][0], "log_ols_se": b[c][1]} for c in cats]
    return pd.DataFrame(rows).set_index("category")

