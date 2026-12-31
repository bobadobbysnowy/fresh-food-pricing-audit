"""Command line: pricing-audit init | simulate | load | analyze | power, plus the database-free
extension commands demand | markdown | did | did-power | fdr."""

import argparse
import json
import sys

from . import analysis, causal, db, demand, etl, markdown, multiple, simulate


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
    dm = sub.add_parser("demand", help="estimate price elasticities on a synthetic sales panel")
    dm.add_argument("--seed", type=int, default=3)
    sub.add_parser("markdown", help="compare markdown policies for items near their sell-by date")
    dd = sub.add_parser("did", help="difference-in-differences and event study on a synthetic price panel")
    dd.add_argument("--seed", type=int, default=5)
    dp = sub.add_parser("did-power", help="power of the randomization test by number of stores")
    dp.add_argument("--effect", type=float, default=0.01)
    dp.add_argument("--stores", type=int, nargs="+", default=[8, 12, 20, 30])
    dp.add_argument("--runs", type=int, default=500)
    fd = sub.add_parser("fdr", help="per-item loyalty tests with Benjamini-Hochberg control")
    fd.add_argument("--runs", type=int, default=50)
    a = p.parse_args(argv)

    if a.cmd in EXTENSION:
        EXTENSION[a.cmd](a)
        return 0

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


def _demand(a):
    print(demand.estimate_elasticities(demand.demand_panel(seed=a.seed)).round(3).to_string())


def _markdown(a):
    for item in markdown.ITEMS:
        print("\n%s: %d units, %d days" % (item.name, item.stock, item.days))
        rows = markdown.compare(item)
        for r in rows:
            print("  %-38s revenue %8.2f  waste %5.1f%%  net %8.2f  (%.3f of optimal)" % (
                r["policy"], r["revenue"], 100 * r["waste_share"], r["net"], r["share_of_optimal"]))


def _did(a):
    panel = causal.price_panel(seed=a.seed)
    d = causal.did(panel)
    print("effect %+.2f%% (95%% CI %+.2f%% to %+.2f%%), randomization p = %.4f over %d assignments" % (
        100 * d["estimate"], 100 * d["ci_low"], 100 * d["ci_high"], d["p_randomization"], d["ri_assignments"]))
    table, pre = causal.event_study(panel)
    print(table.round(4).to_string(index=False))
    print("pre-event coefficients jointly zero: p = %.3f" % pre["p"])


def _did_power(a):
    for n in a.stores:
        print("%3d stores: power %.3f" % (n, causal.did_power(n, a.effect, runs=a.runs)))


def _fdr(a):
    print(multiple.fdr_experiment(runs=a.runs).round(3).to_string())


EXTENSION = {"demand": _demand, "markdown": _markdown, "did": _did, "did-power": _did_power, "fdr": _fdr}


if __name__ == "__main__":
    sys.exit(main())
