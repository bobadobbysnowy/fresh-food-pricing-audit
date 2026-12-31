"""Markdown pricing for items near their sell-by date, solved by dynamic programming.

A store has `stock` units of a perishable item and `days` days to sell them. Each
morning it picks a discount from a fixed ladder; discounts may deepen but never come
back up. Demand on day t at discount d is Poisson with mean

    base * decay**t * (1 - d) ** elasticity,

so it falls as the item ages and rises when it is marked down. Units left after the
last day are thrown away at `waste_cost` each. The purchase cost is already spent, so
the store maximizes expected revenue minus disposal cost.

The state is (day, units left, current discount). Every policy here, the optimal one
and the fixed rules, is a table policy[t, x, k] giving the discount index to use on
day t with x units left after discount index k, so all of them can be evaluated exactly
by the same backward recursion and simulated by the same loop.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import poisson

LADDER = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


@dataclass(frozen=True)
class Item:
    name: str
    category: str
    list_price: float
    stock: int
    days: int
    base: float          # expected units a day at list price on the first day
    decay: float         # demand multiplier per day of age
    elasticity: float
    waste_cost: float = 0.30


ITEMS = [
    Item("strawberries 1 lb", "produce", 3.99, 60, 4, 12, 0.85, -1.8),
    Item("salmon fillet per lb", "seafood", 11.99, 40, 3, 10, 0.80, -2.2),
    Item("sourdough loaf", "bakery", 4.99, 30, 2, 14, 0.60, -2.0),
    Item("sushi roll", "prepared", 8.49, 25, 2, 12, 0.40, -2.6),
    Item("greek yogurt 32 oz", "dairy", 5.49, 40, 7, 5, 0.95, -0.8),
]


def _transitions(mean, stock):
    """Expected units sold from each inventory level, and the matrix P[x, x'] of next inventory."""
    x = np.arange(stock + 1)
    pmf = poisson.pmf(np.arange(stock + 1), mean)
    sales = np.array([np.sum(np.arange(n) * pmf[:n]) + n * poisson.sf(n - 1, mean) for n in x])
    P = np.zeros((stock + 1, stock + 1))
    for n in x:
        P[n, n - np.arange(n)] = pmf[:n]
        P[n, 0] += poisson.sf(n - 1, mean) if n > 0 else 1.0
    return sales, P


def _model(item, ladder):
    prices = item.list_price * (1 - np.asarray(ladder))
    means = np.array([[item.base * item.decay ** t * (1 - d) ** item.elasticity for d in ladder] for t in range(item.days)])
    trans = [[_transitions(means[t, j], item.stock) for j in range(len(ladder))] for t in range(item.days)]
    return prices, means, trans


def solve(item: Item, ladder=LADDER):
    """Optimal markdown policy. Returns (policy table, value table V[t, x, k])."""
    prices, _, trans = _model(item, ladder)
    J, X, T = len(ladder), item.stock + 1, item.days
    V = np.zeros((T + 1, X, J))
    V[T] = -item.waste_cost * np.arange(X)[:, None]
    policy = np.zeros((T, X, J), dtype=int)
    for t in range(T - 1, -1, -1):
        q = np.empty((X, J))
        for j in range(J):
            sales, P = trans[t][j]
            q[:, j] = prices[j] * sales + P @ V[t + 1][:, j]
        for k in range(J):
            choice = k + np.argmax(q[:, k:] + 1e-9 * (np.arange(J - k) == 0), axis=1)   # ties keep the current price
            policy[t, :, k] = choice
            V[t, :, k] = q[np.arange(X), choice]
    return policy, V


def evaluate(item: Item, policy, ladder=LADDER) -> dict:
    """Exact expected revenue, units wasted and net revenue of a policy table, from the start state."""
    prices, _, trans = _model(item, ladder)
    J, X, T = len(ladder), item.stock + 1, item.days
    rev = np.zeros((X, J))
    waste = np.tile(np.arange(X, dtype=float)[:, None], (1, J))
    for t in range(T - 1, -1, -1):
        new_rev, new_waste = np.empty((X, J)), np.empty((X, J))
        for k in range(J):
            for x in range(X):
                j = policy[t, x, k]
                sales, P = trans[t][j]
                new_rev[x, k] = prices[j] * sales[x] + P[x] @ rev[:, j]
                new_waste[x, k] = P[x] @ waste[:, j]
        rev, waste = new_rev, new_waste
    r, w = float(rev[item.stock, 0]), float(waste[item.stock, 0])
    return {"revenue": r, "waste_units": w, "waste_share": w / item.stock, "net": r - item.waste_cost * w}


def fixed_rule(item: Item, schedule: dict, ladder=LADDER):
    """Policy table for a calendar rule such as {last day: 30%}; keys count back from the last day (1 = last)."""
    J, X, T = len(ladder), item.stock + 1, item.days
    policy = np.zeros((T, X, J), dtype=int)
    for t in range(T):
        target = ladder.index(schedule.get(T - t, 0.0))
        policy[t] = np.maximum(np.arange(J)[None, :], target)   # never raise a price already cut
    return policy


RULES = {"no markdown": {}, "30% off on the last day": {1: 0.3}, "50% off on the last day": {1: 0.5},
         "30% then 50% over the last two days": {2: 0.3, 1: 0.5}}


def compare(item: Item, assumed_elasticity=None, ladder=LADDER) -> list[dict]:
    """Every fixed rule and the optimal policy, evaluated exactly under the item's true demand.

    With `assumed_elasticity`, the optimal policy is also solved for that elasticity (for
    example an estimate) and then evaluated under the true one.
    """
    rows = [dict(policy=name, **evaluate(item, fixed_rule(item, rule, ladder), ladder)) for name, rule in RULES.items()]
    rows.append(dict(policy="optimal (dynamic programming)", **evaluate(item, solve(item, ladder)[0], ladder)))
    if assumed_elasticity is not None:
        plug = solve(replace(item, elasticity=assumed_elasticity), ladder)[0]
        rows.append(dict(policy="optimal for elasticity %.2f" % assumed_elasticity, **evaluate(item, plug, ladder)))
    best = rows[len(RULES)]["net"]
    for r in rows:
        r["share_of_optimal"] = r["net"] / best
    return rows


def simulate(item: Item, policy, runs=20000, seed=0, overdispersion=0.0, ladder=LADDER) -> dict:
    """Monte Carlo of a policy. With `overdispersion` > 0, demand is Poisson around a gamma
    multiplier with that variance, which the policy did not plan for."""
    rng = np.random.default_rng(seed)
    prices, means, _ = _model(item, ladder)
    x = np.full(runs, item.stock)
    k = np.zeros(runs, dtype=int)
    revenue = np.zeros(runs)
    for t in range(item.days):
        j = policy[t, x, k]
        lam = means[t, j]
        if overdispersion > 0:
            lam = lam * rng.gamma(1 / overdispersion, overdispersion, runs)
        sold = np.minimum(rng.poisson(lam), x)
        revenue += prices[j] * sold
        x, k = x - sold, j
    net = revenue - item.waste_cost * x
    return {"revenue": revenue.mean(), "revenue_se": revenue.std(ddof=1) / np.sqrt(runs), "waste_units": x.mean(),
            "waste_share": x.mean() / item.stock, "net": net.mean(), "net_se": net.std(ddof=1) / np.sqrt(runs)}


def waste_frontier(item: Item, waste_costs, ladder=LADDER) -> list[dict]:
    """Optimal policies for a range of disposal costs: as waste is priced higher, the
    policy trades revenue for less waste. Revenue and waste are evaluated exactly."""
    rows = []
    for c in waste_costs:
        it = replace(item, waste_cost=float(c))
        ev = evaluate(it, solve(it, ladder)[0], ladder)
        rows.append({"waste_cost": float(c), "revenue": ev["revenue"], "waste_units": ev["waste_units"],
                     "waste_share": ev["waste_share"]})
    return rows


def misspecification(item: Item, factors=(0.5, 0.75, 1.25, 1.5), ladder=LADDER) -> list[dict]:
    """Net revenue, as a share of the optimum, of a policy planned with the elasticity
    scaled by each factor and run under the true one."""
    best = evaluate(item, solve(item, ladder)[0], ladder)["net"]
    rows = []
    for f in factors:
        pol = solve(replace(item, elasticity=item.elasticity * f), ladder)[0]
        rows.append({"factor": f, "assumed": item.elasticity * f, "share_of_optimal": evaluate(item, pol, ladder)["net"] / best})
    return rows
