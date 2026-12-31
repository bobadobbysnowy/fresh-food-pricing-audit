"""Idempotent loading: running the same batch twice leaves the database unchanged.

Stores, products and shoppers are upserted; observations, app pulls and receipt
lines are inserted with ON CONFLICT DO NOTHING on their natural keys.
"""

import json

from .db import execute_nonquery


def upsert_store(conn, store_id: str, chain: str | None = None, city: str | None = None) -> None:
    execute_nonquery(conn, "INSERT INTO store (store_id, chain, city) VALUES (%s, %s, %s) "
                           "ON CONFLICT (store_id) DO UPDATE SET chain = COALESCE(store.chain, EXCLUDED.chain), "
                           "city = COALESCE(store.city, EXCLUDED.city)", (store_id, chain, city))


def upsert_product(conn, upc: str, name: str | None = None, category: str | None = None) -> None:
    """Only the UPC is required; a name or category learned later fills a gap but never overwrites."""
    execute_nonquery(conn, "INSERT INTO product (upc, name, category) VALUES (%s, %s, %s) "
                           "ON CONFLICT (upc) DO UPDATE SET name = COALESCE(product.name, EXCLUDED.name), "
                           "category = COALESCE(product.category, EXCLUDED.category)", (upc, name, category))


def upsert_shopper(conn, shopper_id: str, loyalty_flag: bool = False) -> None:
    execute_nonquery(conn, "INSERT INTO shopper (shopper_id, loyalty_flag) VALUES (%s, %s) "
                           "ON CONFLICT (shopper_id) DO UPDATE SET loyalty_flag = EXCLUDED.loyalty_flag", (shopper_id, loyalty_flag))


def _ensure(conn, r: dict, known: dict | None) -> None:
    """Make sure the store and product exist, skipping ones already seen in this batch."""
    if known is None or r["store_id"] not in known["stores"]:
        upsert_store(conn, r["store_id"])
        if known is not None:
            known["stores"].add(r["store_id"])
    if known is None or r["upc"] not in known["products"]:
        upsert_product(conn, r["upc"])
        if known is not None:
            known["products"].add(r["upc"])


def insert_shelf_observation(conn, r: dict, known: dict | None = None) -> int:
    _ensure(conn, r, known)
    return execute_nonquery(conn, "INSERT INTO shelf_observation (ts, store_id, upc, price_numeric, currency, price_text, "
                                  "tag_conf, ocr_conf, frame_uri, capture_mode) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                                  "ON CONFLICT ON CONSTRAINT uq_shelf_frame DO NOTHING",
                            (r["ts"], r["store_id"], r["upc"], r.get("price_numeric"), r.get("currency", "USD"),
                             r.get("price_text"), r.get("tag_conf"), r.get("ocr_conf"), r["frame_uri"], r.get("capture_mode", "glasses")))


def insert_app_price(conn, r: dict, known: dict | None = None) -> int:
    _ensure(conn, r, known)
    return execute_nonquery(conn, "INSERT INTO app_price (ts, store_id, upc, price, user_context) VALUES (%s,%s,%s,%s,%s) "
                                  "ON CONFLICT ON CONSTRAINT uq_app_pull DO NOTHING",
                            (r["ts"], r["store_id"], r["upc"], r["price"], r["user_context"]))


def insert_receipt_line(conn, r: dict, known: dict | None = None) -> int:
    _ensure(conn, r, known)
    return execute_nonquery(conn, "INSERT INTO receipt_line (receipt_id, line_no, ts, store_id, upc, shopper_id, price_paid) "
                                  "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT ON CONSTRAINT uq_receipt_line DO NOTHING",
                            (r["receipt_id"], r["line_no"], r["ts"], r["store_id"], r["upc"], r.get("shopper_id"), r["price_paid"]))


HANDLERS = {
    "store": lambda c, r, k: upsert_store(c, r["store_id"], r.get("chain"), r.get("city")) or k["stores"].add(r["store_id"]) or 0,
    "product": lambda c, r, k: upsert_product(c, r["upc"], r.get("name"), r.get("category")) or k["products"].add(r["upc"]) or 0,
    "shopper": lambda c, r, k: upsert_shopper(c, r["shopper_id"], bool(r.get("loyalty_flag"))) or 0,
    "shelf": insert_shelf_observation,
    "app": insert_app_price,
    "receipt": insert_receipt_line,
}


def load_records(conn, records) -> dict:
    """Load an iterable of {"type": ..., ...} records in one transaction. Returns new rows per type."""
    counts, known = {}, {"stores": set(), "products": set()}
    try:
        for r in records:
            kind = r.get("type")
            if kind not in HANDLERS:
                raise ValueError("unknown record type: %r" % kind)
            counts[kind] = counts.get(kind, 0) + (HANDLERS[kind](conn, r, known) or 0)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return counts


def load_jsonl(conn, path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return load_records(conn, (json.loads(line) for line in f if line.strip()))
