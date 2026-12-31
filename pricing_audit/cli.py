"""Command line: pricing-audit init | simulate | load | analyze | power."""

import argparse
import json
import sys

from . import analysis, db, etl, simulate


def main(argv=None):
    p = argparse.ArgumentParser(prog="pricing-audit", description="Shelf, app and receipt price audit on PostgreSQL.")
    p.add_argument("--db", help="PostgreSQL URL (default: $DATABASE_URL)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create the tables and view (drops existing data)")
    s = sub.add_parser("simulate", help="write a synthetic batch as JSON lines")
    s.add_argument("--shoppers", type=int, default=400)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", default="sim.jsonl")
    ld = sub.add_parser("load", help="load a JSON lines batch (safe to repeat)")
    ld.add_argument("path")
    sub.add_parser("analyze", help="run the personalized pricing test, discrepancies and price breaks")
    pw = sub.add_parser("power", help="power of the loyalty test by study size")
    pw.add_argument("--effect", type=float, default=-0.01)
    pw.add_argument("--shoppers", type=int, nargs="+", default=[25, 50, 100, 200])
    pw.add_argument("--runs", type=int, default=40)
    a = p.parse_args(argv)

    if a.cmd == "simulate":
        recs = simulate.generate(n_shoppers=a.shoppers, seed=a.seed)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print("Wrote %d records to %s" % (len(recs), a.out))
        return 0
    if a.cmd == "power":
        for n in a.shoppers:
            print("%5d shoppers: power %.2f" % (n, analysis.power(a.effect, n, a.runs)))
        return 0
    conn = db.connect(a.db)
    try:
        if a.cmd == "init":
            db.init_schema(conn)
            print("Schema created.")
        elif a.cmd == "load":
            print(etl.load_jsonl(conn, a.path))
        elif a.cmd == "analyze":
            df = analysis.load_frame(conn)
            res = analysis.personalized_pricing_test(df)
            for term in ("loyalty", "evening"):
                t = res[term]
                print("%-8s %+.2f%% (95%% CI %+.2f%% to %+.2f%%), p = %.2g" % (term, 100 * t["percent"], 100 * t["percent_ci"][0],
                                                                         100 * t["percent_ci"][1], t["p_value"]))
            print("lines used: %d in %d stores\n" % (res["n"], res["stores"]))
            print(analysis.discrepancies(df).round(4).to_string(), "\n")
            breaks = analysis.scan_breaks(analysis.daily_shelf_prices(conn))
            breaks["date"] = breaks["date"].dt.date
            print(breaks.round({"before": 2, "after": 2, "jump": 3}).to_string(index=False))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
