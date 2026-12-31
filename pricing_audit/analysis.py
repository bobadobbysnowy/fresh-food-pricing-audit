"""The statistical tests: personalized pricing (mixed-effects regression), price breaks
(change-point detection), shelf-versus-register discrepancies, and statistical power."""

import math

import numpy as np
import pandas as pd
import ruptures as rpt
import statsmodels.formula.api as smf

from .db import execute_query

MIN_OCR_CONF = 0.8


def load_frame(conn, min_ocr_conf: float = MIN_OCR_CONF) -> pd.DataFrame:
    rows = execute_query(conn, "SELECT * FROM v_receipt_vs_shelf WHERE ocr_conf >= %s", (min_ocr_conf,))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    for c in ("price_paid", "shelf_price", "ocr_conf", "tag_conf"):
        df[c] = df[c].astype(float)
    return df


def prepare(df: pd.DataFrame, min_ocr_conf: float = MIN_OCR_CONF) -> pd.DataFrame:
    """Keep confident reads and add the model columns. markup = ln(price paid / shelf price)."""
    d = df[(df["ocr_conf"] >= min_ocr_conf) & (df["shelf_price"] > 0) & (df["price_paid"] > 0)].copy()
    d["markup"] = np.log(d["price_paid"] / d["shelf_price"])
    d["hour"] = d["ts"].dt.hour + d["ts"].dt.minute / 60
    d["evening"] = (d["ts"].dt.hour >= 18).astype(float)
    d["loyalty"] = d["loyalty_flag"].astype(float)
    return d


def personalized_pricing_test(df: pd.DataFrame) -> dict:
    """Mixed-effects regression: markup ~ loyalty + evening, with a random intercept for each store.

    Using the markup over the shelf tag removes each product's price level, and the
    store intercept absorbs store-wide habits, so the loyalty coefficient measures how
    differently loyalty members are charged for the same tagged item.
    """
    d = prepare(df)
    d["markup_pct"] = 100 * d["markup"]          # percent scale keeps the variance search well conditioned
    model = smf.mixedlm("markup_pct ~ loyalty + evening", d, groups=d["store_id"]).fit(reml=False, method=["nm", "lbfgs"])
    out = {"n": int(len(d)), "stores": int(d["store_id"].nunique()), "converged": bool(model.converged),
           "store_sd": float(np.sqrt(max(model.cov_re.iloc[0, 0], 0.0))) / 100}
    ci = model.conf_int() / 100
    for term in ("loyalty", "evening"):
        b = float(model.params[term]) / 100
        out[term] = {"coef": b, "se": float(model.bse[term]) / 100, "p_value": float(model.pvalues[term]),
                     "ci_low": float(ci.loc[term, 0]), "ci_high": float(ci.loc[term, 1]),
                     "percent": math.expm1(b), "percent_ci": (math.expm1(ci.loc[term, 0]), math.expm1(ci.loc[term, 1]))}
    return out


def discrepancies(df: pd.DataFrame, cents: float = 0.01) -> pd.DataFrame:
    """Share of lines charged above or below the shelf tag, by loyalty status."""
    d = prepare(df)
    d["group"] = np.where(d["loyalty_flag"], "loyalty", "non-loyalty")
    diff = d["price_paid"] - d["shelf_price"]
    d["above"], d["below"] = diff > cents, diff < -cents
    g = d.groupby("group")
    return pd.DataFrame({"lines": g.size(), "charged_above_tag": g["above"].mean(), "charged_below_tag": g["below"].mean(),
                         "mean_markup": g["markup"].mean().map(math.expm1)})


def daily_shelf_prices(conn, min_ocr_conf: float = MIN_OCR_CONF) -> pd.DataFrame:
    rows = execute_query(conn, "SELECT store_id, upc, date_trunc('day', ts AT TIME ZONE 'UTC') AS day, "
                               "percentile_cont(0.5) WITHIN GROUP (ORDER BY price_numeric) AS price "
                               "FROM shelf_observation WHERE ocr_conf >= %s AND price_numeric IS NOT NULL "
                               "GROUP BY store_id, upc, date_trunc('day', ts AT TIME ZONE 'UTC') ORDER BY 1, 2, 3", (min_ocr_conf,))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["day"] = pd.to_datetime(df["day"], utc=True)
        df["price"] = df["price"].astype(float)
    return df


def detect_breaks(series: pd.Series, min_jump: float = 0.05, min_size: int = 3) -> list[dict]:
    """Change points in one daily price series (PELT, least squares cost).

    The penalty scales with the noise, estimated from day-to-day changes, so a
    quiet series and a noisy one are judged alike. Breaks smaller than `min_jump`
    (as a share of the price) are dropped.
    """
    s = series.dropna()
    if len(s) < 2 * min_size + 1:
        return []
    x = s.to_numpy(dtype=float)
    sigma = max(np.median(np.abs(np.diff(x))) / 0.6745, 0.01 * np.median(x))
    pen = 3 * math.log(len(x)) * sigma ** 2
    bkps = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x.reshape(-1, 1)).predict(pen=pen)[:-1]
    out, edges = [], [0] + bkps + [len(x)]
    for i, b in enumerate(bkps):
        before, after = np.median(x[edges[i]:b]), np.median(x[b:edges[i + 2]])
        jump = after / before - 1
        if abs(jump) >= min_jump:
            out.append({"date": s.index[b], "before": float(before), "after": float(after), "jump": float(jump)})
    return out


def scan_breaks(daily: pd.DataFrame, **kw) -> pd.DataFrame:
    rows = []
    for (store, upc), g in daily.groupby(["store_id", "upc"]):
        for b in detect_breaks(g.set_index("day")["price"], **kw):
            rows.append(dict(store_id=store, upc=upc, **b))
    return pd.DataFrame(rows, columns=["store_id", "upc", "date", "before", "after", "jump"])


def power(effect: float, n_shoppers: int, runs: int = 40, seed: int = 0, alpha: float = 0.05) -> float:
    """Share of simulated studies of this size in which the loyalty effect is detected at `alpha`.

    Uses OLS with store fixed effects, which tests the same coefficient as the mixed
    model and is fast enough to repeat many times.
    """
    from .simulate import frame_from_records, generate

    hits = 0
    for r in range(runs):
        d = prepare(frame_from_records(generate(n_shoppers=n_shoppers, loyalty_effect=effect, seed=seed + r)))
        fit = smf.ols("markup ~ loyalty + evening + C(store_id)", d).fit()
        hits += fit.pvalues["loyalty"] < alpha and np.sign(fit.params["loyalty"]) == np.sign(effect)
    return hits / runs
