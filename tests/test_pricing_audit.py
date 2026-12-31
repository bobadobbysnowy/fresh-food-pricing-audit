"""Tests. Database tests need PostgreSQL: set DATABASE_URL to a server where the user may
create databases. Each run works in its own throwaway database."""

import math
import os
import uuid

import numpy as np
import pandas as pd
import psycopg2
import pytest

from pricing_audit import analysis, db, etl, simulate


@pytest.fixture(scope="module")
def records():
    return simulate.generate(n_shoppers=150, seed=4)


# ---------------------------------------------------------------- no database needed
def test_simulation_is_repeatable(records):
    assert simulate.generate(n_shoppers=150, seed=4) == records
    kinds = {r["type"] for r in records}
    assert kinds == {"store", "product", "shopper", "shelf", "receipt", "app"}


def test_upcs_have_valid_check_digits():
    for i in range(len(simulate.ITEMS)):
        u = simulate._upc(i)
        assert len(u) == 12 and u.isdigit()
        assert (sum(int(d) for d in u[0::2]) * 3 + sum(int(d) for d in u[1::2])) % 10 == 0


def test_mixed_model_recovers_the_planted_effects(records):
    res = analysis.personalized_pricing_test(simulate.frame_from_records(records))
    loy, eve = res["loyalty"], res["evening"]
    assert loy["ci_low"] < simulate.LOYALTY_EFFECT < loy["ci_high"] and loy["p_value"] < 1e-6
    assert eve["ci_low"] < simulate.EVENING_EFFECT < eve["ci_high"]
    assert res["converged"]


def test_no_effect_means_no_finding():
    res = analysis.personalized_pricing_test(simulate.frame_from_records(simulate.generate(n_shoppers=150, loyalty_effect=0.0, seed=9)))
    assert res["loyalty"]["ci_low"] < 0 < res["loyalty"]["ci_high"]


def test_low_confidence_reads_are_excluded(records):
    df = simulate.frame_from_records(records)
    d = analysis.prepare(df)
    assert d["ocr_conf"].min() >= analysis.MIN_OCR_CONF
    assert len(d) < len(df)


def test_change_point_finds_a_planted_break():
    days = pd.date_range("2026-09-01", periods=60, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    prices = pd.Series(4.0 + rng.normal(0, 0.02, 60), index=days)
    prices.iloc[30:] *= 1.12
    found = analysis.detect_breaks(prices)
    assert len(found) == 1
    assert found[0]["date"] == days[30] and found[0]["jump"] == pytest.approx(0.12, abs=0.02)
    assert analysis.detect_breaks(pd.Series(4.0 + rng.normal(0, 0.02, 60), index=days)) == []


def test_power_grows_with_sample_size():
    small = analysis.power(-0.01, n_shoppers=15, runs=12, seed=100)
    large = analysis.power(-0.01, n_shoppers=150, runs=12, seed=100)
    assert large > small and large >= 0.75


# ---------------------------------------------------------------- database
@pytest.fixture(scope="module")
def conn():
    base = os.environ.get("DATABASE_URL", db.DEFAULT_URL)
    name = "pa_test_%s" % uuid.uuid4().hex[:8]
    try:
        admin = psycopg2.connect(base)
    except psycopg2.OperationalError as exc:
        if os.environ.get("PRICING_REQUIRE_DB"):
            raise
        pytest.skip("PostgreSQL not reachable (%s); set DATABASE_URL" % exc)
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute("CREATE DATABASE %s" % name)
    url = base.rsplit("/", 1)[0] + "/" + name
    c = db.connect(url)
    db.init_schema(c)
    yield c
    c.close()
    with admin.cursor() as cur:
        cur.execute("DROP DATABASE %s" % name)
    admin.close()


def count(conn, table):
    return db.execute_query(conn, "SELECT COUNT(*) AS n FROM %s" % table)[0]["n"]


def test_loading_twice_changes_nothing(conn, records):
    first = etl.load_records(conn, records)
    sizes = {t: count(conn, t) for t in ("store", "product", "shopper", "shelf_observation", "app_price", "receipt_line")}
    second = etl.load_records(conn, records)
    assert first["receipt"] == sizes["receipt_line"] > 0
    assert second.get("shelf", 0) == 0 and second.get("receipt", 0) == 0 and second.get("app", 0) == 0
    assert sizes == {t: count(conn, t) for t in sizes}


def test_product_name_learned_later_fills_but_never_overwrites(conn):
    etl.upsert_product(conn, "012345678905")
    etl.upsert_product(conn, "012345678905", name="first name")
    etl.upsert_product(conn, "012345678905", name="second name")
    conn.commit()
    assert db.execute_query(conn, "SELECT name FROM product WHERE upc = '012345678905'")[0]["name"] == "first name"


@pytest.mark.parametrize("bad", [
    {"price_numeric": -1}, {"ocr_conf": 1.5}, {"store_id": "NOPE"}, {"capture_mode": "drone"},
])
def test_constraints_reject_bad_observations(conn, records, bad):
    r = dict(next(x for x in records if x["type"] == "shelf"), frame_uri="s3://x/bad.jpg", **bad)
    if bad.get("store_id") == "NOPE":
        with pytest.raises(psycopg2.Error):
            db.execute_nonquery(conn, "INSERT INTO shelf_observation (ts, store_id, upc, frame_uri) VALUES (%s,%s,%s,%s)",
                                (r["ts"], "NOPE", r["upc"], r["frame_uri"]))
    else:
        with pytest.raises(psycopg2.Error):
            etl.insert_shelf_observation(conn, r)
    conn.rollback()


def test_view_matches_the_pandas_join(conn, records):
    sql_df = analysis.load_frame(conn, min_ocr_conf=0.0)
    pd_df = simulate.frame_from_records(records)
    assert len(sql_df) == len(pd_df)
    assert sql_df["shelf_price"].sum() == pytest.approx(pd_df["shelf_price"].sum(), rel=1e-9)
    assert (sql_df["seconds_apart"].astype(float) <= 900).all()


def test_join_window_is_15_minutes(conn):
    etl.load_records(conn, [
        {"type": "store", "store_id": "W1"}, {"type": "product", "upc": "000000000017"},
        {"type": "shelf", "ts": "2026-10-01T10:00:00+00:00", "store_id": "W1", "upc": "000000000017", "price_numeric": 2.0,
         "ocr_conf": 0.99, "tag_conf": 0.99, "frame_uri": "f1"},
        {"type": "receipt", "receipt_id": "W-A", "line_no": 1, "ts": "2026-10-01T10:14:00+00:00", "store_id": "W1",
         "upc": "000000000017", "price_paid": 2.0},
        {"type": "receipt", "receipt_id": "W-B", "line_no": 1, "ts": "2026-10-01T10:16:00+00:00", "store_id": "W1",
         "upc": "000000000017", "price_paid": 2.0},
    ])
    rows = db.execute_query(conn, "SELECT r.receipt_id FROM v_receipt_vs_shelf v JOIN receipt_line r USING (line_id) WHERE v.store_id = 'W1'")
    assert [r["receipt_id"] for r in rows] == ["W-A"]


def test_analysis_on_the_database(conn):
    res = analysis.personalized_pricing_test(analysis.load_frame(conn))
    assert res["loyalty"]["ci_low"] < simulate.LOYALTY_EFFECT < res["loyalty"]["ci_high"]
    daily = analysis.daily_shelf_prices(conn)
    breaks = analysis.scan_breaks(daily)
    planted = breaks[(breaks["store_id"] == simulate.BREAK_STORE) & (breaks["upc"] == simulate._upc(simulate.BREAK_UPC_INDEX))]
    assert len(planted) >= 1
    assert planted["jump"].iloc[0] == pytest.approx(simulate.BREAK_SIZE, abs=0.03)
    # the break is dated on the first day the new price was seen
    series = daily[(daily["store_id"] == simulate.BREAK_STORE) & (daily["upc"] == simulate._upc(simulate.BREAK_UPC_INDEX))]
    first_seen = series[series["day"] >= pd.Timestamp(simulate.START) + pd.Timedelta(days=simulate.BREAK_DAY)]["day"].min()
    assert planted["date"].iloc[0] == first_seen
