"""A synthetic shopping world with pricing effects planted on purpose. No real stores or shoppers.

Shoppers wear camera glasses that read shelf tags (sometimes misread when OCR
confidence is low), then pay at the register within 15 minutes. Planted effects:

- loyalty members are charged LOYALTY_EFFECT less than the shelf tag (personalized price),
- every item rings up EVENING_EFFECT less after 6 PM (unadvertised evening markdown),
- one product in one store gets a permanent BREAK_SIZE shelf price rise on BREAK_DAY,
- each store's register runs slightly above or below its tags (a store-level offset),
- a small share of lines are scanning overcharges,
- some items run week-long shelf promotions.
"""

import datetime as dt
import math

import numpy as np
import pandas as pd

LOYALTY_EFFECT = -0.03
EVENING_EFFECT = -0.05
BREAK_DAY, BREAK_SIZE = 30, 0.12
BREAK_STORE, BREAK_UPC_INDEX = "S03", 4
OVERCHARGE_RATE = 0.015
START = dt.datetime(2026, 9, 1, tzinfo=dt.timezone.utc)

ITEMS = [("strawberries 1 lb", "produce", 3.99), ("bananas per lb", "produce", 0.69), ("baby spinach 5 oz", "produce", 3.49),
         ("avocados each", "produce", 1.49), ("blueberries 6 oz", "produce", 4.29), ("roma tomatoes per lb", "produce", 1.79),
         ("salmon fillet per lb", "seafood", 11.99), ("shrimp 1 lb", "seafood", 9.99), ("chicken breast per lb", "meat", 4.99),
         ("ground beef 1 lb", "meat", 6.49), ("whole milk gallon", "dairy", 3.89), ("greek yogurt 32 oz", "dairy", 5.49),
         ("cheddar 8 oz", "dairy", 3.99), ("eggs dozen", "dairy", 3.29), ("sourdough loaf", "bakery", 4.99),
         ("croissants 4 ct", "bakery", 5.99), ("rotisserie chicken", "prepared", 7.99), ("sushi roll", "prepared", 8.49),
         ("fresh salsa 16 oz", "prepared", 4.49), ("cut fruit cup", "prepared", 3.99), ("broccoli crowns per lb", "produce", 1.99),
         ("gala apples per lb", "produce", 1.69), ("lemons each", "produce", 0.79), ("cucumbers each", "produce", 0.89)]


def _upc(i):
    body = "0%010d" % (4100000000 + i * 7919)
    odd = sum(int(d) for d in body[0::2])
    even = sum(int(d) for d in body[1::2])
    return body + str((10 - (odd * 3 + even) % 10) % 10)


def world(n_stores=12, seed=0):
    rng = np.random.default_rng(seed)
    stores = [{"store_id": "S%02d" % (i + 1), "chain": "FreshCo" if i % 2 == 0 else "GreenMart",
               "city": ["Newark", "Jersey City", "Hoboken", "Brooklyn"][i % 4], "level": float(rng.normal(1, 0.04)),
               "register_bias": float(rng.normal(0, 0.01))}
              for i in range(n_stores)]
    products = [{"upc": _upc(i), "name": n, "category": c, "base": p} for i, (n, c, p) in enumerate(ITEMS)]
    return stores, products


def shelf_price(store, product, day, promo):
    p = product["base"] * store["level"]
    if store["store_id"] == BREAK_STORE and product["upc"] == _upc(BREAK_UPC_INDEX) and day >= BREAK_DAY:
        p *= 1 + BREAK_SIZE
    if promo.get((store["store_id"], product["upc"], day // 7)):
        p *= 0.8
    return round(p, 2)


def generate(n_shoppers=400, days=60, n_stores=12, loyalty_share=0.45, loyalty_effect=LOYALTY_EFFECT, seed=1, loyalty_items=None):
    """Return a list of records ready for etl.load_records, oldest first.

    `loyalty_items`, a set of indexes into ITEMS, limits the loyalty price to those
    items (a targeted discount); by default it applies to every item.
    """
    targeted = set(range(len(ITEMS))) if loyalty_items is None else set(loyalty_items)
    rng = np.random.default_rng(seed)
    stores, products = world(n_stores, seed)
    promo = {(s["store_id"], p["upc"], w): True for s in stores for p in products for w in range(days // 7 + 1)
             if rng.random() < 0.03 and not (s["store_id"] == BREAK_STORE and p["upc"] == _upc(BREAK_UPC_INDEX))}
    recs = [dict(type="store", **{k: s[k] for k in ("store_id", "chain", "city")}) for s in stores]
    recs += [dict(type="product", **{k: p[k] for k in ("upc", "name", "category")}) for p in products]
    shoppers = [{"shopper_id": "U%04d" % i, "loyalty_flag": bool(rng.random() < loyalty_share),
                 "home": stores[int(rng.integers(len(stores)))]} for i in range(n_shoppers)]
    recs += [{"type": "shopper", "shopper_id": s["shopper_id"], "loyalty_flag": s["loyalty_flag"]} for s in shoppers]
    by_store = {s["store_id"]: s for s in stores}
    events = []
    receipt_no = 0
    for sh in shoppers:
        for _ in range(rng.poisson(days / 10)):
            store = sh["home"] if rng.random() < 0.85 else stores[int(rng.integers(len(stores)))]
            day = int(rng.integers(days))
            hour = int(rng.choice(np.arange(8, 22), p=np.array([2, 3, 4, 5, 6, 5, 4, 5, 7, 9, 10, 9, 6, 3]) / 78))
            start = START + dt.timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 45)))
            receipt_no += 1
            rid = "R%06d" % receipt_no
            items = rng.choice(len(products), size=int(rng.integers(3, 9)), replace=False)
            for line, k in enumerate(items, start=1):
                prod = products[int(k)]
                loyal = sh["loyalty_flag"] and int(k) in targeted
                price = shelf_price(store, prod, day, promo)
                seen = start + dt.timedelta(seconds=int(rng.integers(0, 600)))
                ocr = float(min(1.0, rng.beta(9, 1.2)))
                read = price
                if ocr < 0.75 and rng.random() < 0.5:   # misread: a digit off
                    read = round(price + float(rng.choice([-1, 1])) * float(rng.choice([0.1, 1.0])), 2)
                    read = max(read, 0.01)
                events.append({"type": "shelf", "ts": seen.isoformat(), "store_id": store["store_id"], "upc": prod["upc"],
                               "price_numeric": read, "currency": "USD", "price_text": "$%.2f" % read,
                               "tag_conf": round(float(min(1.0, rng.beta(12, 1))), 3), "ocr_conf": round(ocr, 3),
                               "frame_uri": "s3://glasses-frames/%s/%s/%d.jpg" % (sh["shopper_id"], rid, line),
                               "capture_mode": "glasses"})
                factor = math.exp((loyalty_effect if loyal else 0) + (EVENING_EFFECT if hour >= 18 else 0)
                                  + store["register_bias"])
                paid = round(price * factor, 2)
                if rng.random() < OVERCHARGE_RATE:
                    paid = round(price * float(rng.uniform(1.05, 1.3)), 2)
                events.append({"type": "receipt", "receipt_id": rid, "line_no": line,
                               "ts": (start + dt.timedelta(minutes=12)).isoformat(), "store_id": store["store_id"],
                               "upc": prod["upc"], "shopper_id": sh["shopper_id"], "price_paid": paid})
    for day in range(0, days, 7):   # weekly app price pulls for both contexts
        ts = (START + dt.timedelta(days=day, hours=6)).isoformat()
        for s in stores:
            for n, p in enumerate(products):
                price = shelf_price(by_store[s["store_id"]], p, day, promo)
                events.append({"type": "app", "ts": ts, "store_id": s["store_id"], "upc": p["upc"], "price": price, "user_context": "guest"})
                events.append({"type": "app", "ts": ts, "store_id": s["store_id"], "upc": p["upc"],
                               "price": round(price * math.exp(loyalty_effect if n in targeted else 0), 2), "user_context": "loyalty"})
    events.sort(key=lambda e: e["ts"])
    return recs + events


def frame_from_records(records, tolerance_minutes=15) -> pd.DataFrame:
    """The same nearest-within-15-minutes join as the database view, done in pandas."""
    shelf = pd.DataFrame([r for r in records if r["type"] == "shelf"])
    rec = pd.DataFrame([r for r in records if r["type"] == "receipt"])
    shoppers = {r["shopper_id"]: r["loyalty_flag"] for r in records if r["type"] == "shopper"}
    for d in (shelf, rec):
        d["ts"] = pd.to_datetime(d["ts"], utc=True)
    shelf = shelf.sort_values("ts")
    rec = rec.sort_values("ts")
    out = pd.merge_asof(rec, shelf[["ts", "store_id", "upc", "price_numeric", "ocr_conf", "tag_conf", "frame_uri"]],
                        on="ts", by=["store_id", "upc"], direction="nearest",
                        tolerance=pd.Timedelta(minutes=tolerance_minutes))
    out = out.dropna(subset=["price_numeric"]).rename(columns={"price_numeric": "shelf_price"})
    out["loyalty_flag"] = out["shopper_id"].map(shoppers).fillna(False).astype(bool)
    return out.reset_index(drop=True)
