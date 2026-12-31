-- Fresh-food pricing audit, PostgreSQL 13+
-- What the shelf tag showed (captured by camera glasses and read by OCR), what the
-- app showed, and what the receipt charged, with keys that make every load repeatable.

DROP VIEW IF EXISTS v_receipt_vs_shelf;
DROP TABLE IF EXISTS receipt_line, app_price, shelf_observation, shopper, product, store CASCADE;

CREATE TABLE store (
  store_id  TEXT PRIMARY KEY,
  chain     TEXT,
  city      TEXT
);

CREATE TABLE product (
  upc       TEXT PRIMARY KEY CHECK (upc ~ '^[0-9]{8,14}$'),
  name      TEXT,
  category  TEXT
);

CREATE TABLE shopper (
  shopper_id    TEXT PRIMARY KEY,
  loyalty_flag  BOOLEAN NOT NULL DEFAULT FALSE
);

-- One shelf tag seen in one camera frame. frame_uri points to the image, so every
-- number can be traced back to the picture it was read from.
CREATE TABLE shelf_observation (
  obs_id         BIGSERIAL PRIMARY KEY,
  ts             TIMESTAMPTZ NOT NULL,
  store_id       TEXT NOT NULL REFERENCES store (store_id),
  upc            TEXT NOT NULL REFERENCES product (upc),
  price_numeric  NUMERIC(10, 2) CHECK (price_numeric >= 0),
  currency       CHAR(3) NOT NULL DEFAULT 'USD',
  price_text     TEXT,
  tag_conf       REAL CHECK (tag_conf BETWEEN 0 AND 1),
  ocr_conf       REAL CHECK (ocr_conf BETWEEN 0 AND 1),
  frame_uri      TEXT NOT NULL,
  capture_mode   TEXT NOT NULL DEFAULT 'glasses' CHECK (capture_mode IN ('glasses', 'phone', 'manual')),
  CONSTRAINT uq_shelf_frame UNIQUE (store_id, upc, ts, frame_uri)
);
CREATE INDEX ix_shelf_lookup ON shelf_observation (store_id, upc, ts);

CREATE TABLE app_price (
  pull_id       BIGSERIAL PRIMARY KEY,
  ts            TIMESTAMPTZ NOT NULL,
  store_id      TEXT NOT NULL REFERENCES store (store_id),
  upc           TEXT NOT NULL REFERENCES product (upc),
  price         NUMERIC(10, 2) NOT NULL CHECK (price >= 0),
  user_context  TEXT NOT NULL CHECK (user_context IN ('guest', 'loyalty')),
  CONSTRAINT uq_app_pull UNIQUE (store_id, upc, ts, user_context)
);

CREATE TABLE receipt_line (
  line_id     BIGSERIAL PRIMARY KEY,
  receipt_id  TEXT NOT NULL,
  line_no     INT NOT NULL CHECK (line_no > 0),
  ts          TIMESTAMPTZ NOT NULL,
  store_id    TEXT NOT NULL REFERENCES store (store_id),
  upc         TEXT NOT NULL REFERENCES product (upc),
  shopper_id  TEXT REFERENCES shopper (shopper_id),
  price_paid  NUMERIC(10, 2) NOT NULL CHECK (price_paid >= 0),
  CONSTRAINT uq_receipt_line UNIQUE (receipt_id, line_no)
);
CREATE INDEX ix_receipt_lookup ON receipt_line (store_id, upc, ts);

-- Each receipt line next to the nearest shelf reading of the same item in the same
-- store within 15 minutes, as in the original design.
CREATE VIEW v_receipt_vs_shelf AS
SELECT r.line_id, r.ts, r.store_id, r.upc, r.shopper_id, COALESCE(sh.loyalty_flag, FALSE) AS loyalty_flag,
       r.price_paid, s.price_numeric AS shelf_price, s.ocr_conf, s.tag_conf, s.frame_uri,
       ABS(EXTRACT(EPOCH FROM (r.ts - s.ts))) AS seconds_apart
FROM receipt_line r
LEFT JOIN shopper sh ON sh.shopper_id = r.shopper_id
JOIN LATERAL (
  SELECT so.price_numeric, so.ocr_conf, so.tag_conf, so.frame_uri, so.ts
  FROM shelf_observation so
  WHERE so.store_id = r.store_id AND so.upc = r.upc
    AND so.ts BETWEEN r.ts - INTERVAL '15 minutes' AND r.ts + INTERVAL '15 minutes'
    AND so.price_numeric IS NOT NULL
  ORDER BY ABS(EXTRACT(EPOCH FROM (r.ts - so.ts))), so.obs_id
  LIMIT 1
) s ON TRUE;
