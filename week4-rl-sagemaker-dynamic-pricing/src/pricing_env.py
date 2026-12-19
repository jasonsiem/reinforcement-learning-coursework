"""
Dynamic pricing environment for one seasonal product (Gym-style reset/step API).

Business setting
----------------
An online gift retailer buys its Christmas stock once, before the season. For the
13 weeks from September to early December it can change the web price every
Monday. Unsold units after the season are cleared at a fraction of cost.
The pricing team has to trade off margin now against the risk of being left with
stock (or of selling out too early and missing the November peak).

MDP
---
  state  s_t = (week t, inventory left, site-traffic level)
           week       0..T-1
           inventory  units on hand (the agent sees it as a ratio to the demand
                      still expected at list price for the rest of the season)
           traffic    low / normal / high (from web analytics, Markov chain)
  action a_t = one of 9 price levels: 0.6x ... 1.4x the list price
  reward r_t = revenue this week = price x units sold
               + salvage value of leftover units after the last week
               - optional price-change penalty (reward shaping, see train.py)
  demand  D_t ~ NegativeBinomial(mean = base[t] * traffic[t] * (price / list)^elasticity, k)
          units sold = min(D_t, inventory)

All demand parameters come from data/processed/demand_params.json, which
prepare_data.py fits from the UCI Online Retail transactions.
The module uses only NumPy so it runs in any SageMaker framework container.
"""
import json

import numpy as np


class PricingEnv:
    def __init__(self, params, seed=None, elasticity=None, demand_scale=1.0):
        if isinstance(params, str):
            with open(params) as f:
                params = json.load(f)
        self.p = params
        self.list_price = float(params["list_price"])
        self.salvage = float(params["salvage_value"])
        self.unit_cost = float(params["unit_cost"])
        self.base = np.asarray(params["base_weekly_demand"], float) * demand_scale
        self.T = len(self.base)
        self.mults = np.asarray(params["price_multipliers"], float)
        self.prices = self.list_price * self.mults
        self.n_actions = len(self.mults)
        self.elasticity = float(params["elasticity"] if elasticity is None else elasticity)
        self.k = float(params["nb_shape_k"])
        self.traffic_mult = np.asarray(params["traffic_multipliers"], float)
        self.P = np.asarray(params["traffic_transition"], float)
        self.cumP = np.cumsum(self.P, axis=1)
        self.n_traffic = len(self.traffic_mult)
        self.inv_ratio_range = params["initial_inventory_ratio"]
        # expected demand at list price, normal traffic, from week t to the end
        self.remaining_base = np.cumsum(self.base[::-1])[::-1]
        self.expected_season_demand = float(self.base.sum())
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ API
    def reset(self, initial_inventory=None, traffic=None):
        if initial_inventory is None:
            lo, hi = self.inv_ratio_range
            initial_inventory = round(self.rng.uniform(lo, hi) * self.expected_season_demand)
        self.t = 0
        self.inventory = int(initial_inventory)
        self.initial_inventory = int(initial_inventory)
        self.traffic = int(self.rng.choice(self.n_traffic, p=[0.25, 0.5, 0.25]) if traffic is None else traffic)
        self.last_action = None
        return self.state()

    def state(self):
        return (self.t, self.inventory, self.traffic)

    def mean_demand(self, t, traffic, action):
        return self.base[t] * self.traffic_mult[traffic] * self.mults[action] ** self.elasticity

    def step(self, action):
        mu = self.mean_demand(self.t, self.traffic, action)
        lam = mu * self.rng.gamma(self.k, 1.0 / self.k)        # gamma-Poisson = negative binomial
        demand = int(self.rng.poisson(lam))
        sold = min(demand, self.inventory)
        revenue = sold * self.prices[action]
        self.inventory -= sold
        self.t += 1
        done = self.t >= self.T or self.inventory == 0
        salvage = self.inventory * self.salvage if done else 0.0
        info = {"demand": demand, "sold": sold, "revenue": revenue, "salvage": salvage,
                "price": self.prices[action], "lost_sales": demand - sold}
        self.last_action = action
        if not done:
            self.traffic = int(np.searchsorted(self.cumP[self.traffic], self.rng.random(), side="right"))
            self.traffic = min(self.traffic, self.n_traffic - 1)
        return self.state(), revenue + salvage, done, info

    # ---------------------------------------------------------- features
    def inventory_ratio(self, t, inventory):
        """Stock on hand / demand still expected at list price. 1.0 = on track."""
        return inventory / max(self.remaining_base[min(t, self.T - 1)], 1.0)


# ======================================================================
# State discretisation for the Q-table
# ======================================================================
def ratio_edges(n_buckets, max_ratio=2.0):
    """Bucket edges for the inventory ratio: dense around 1.0, where decisions matter."""
    # quantile-like spacing: sqrt warp gives more resolution below ~1.2
    u = np.linspace(0, 1, n_buckets)[1:]
    return (u ** 1.3) * max_ratio


class Discretiser:
    """Maps (week, inventory, traffic) to a Q-table index.
    with_price=True adds the current price level (needed when the reward
    penalises price changes, so the state stays Markov)."""

    def __init__(self, env, n_buckets, with_price=False):
        self.env = env
        self.n_buckets = n_buckets
        self.with_price = with_price
        self.edges = ratio_edges(n_buckets)
        self.shape = (env.T, n_buckets, env.n_traffic) + ((env.n_actions + 1,) if with_price else ())

    def index(self, t, inv, traffic, last_action=None):
        r = self.env.inventory_ratio(t, inv)
        b = int(np.searchsorted(self.edges, r, side="right"))
        idx = (min(t, self.env.T - 1), min(b, self.n_buckets - 1), traffic)
        if self.with_price:
            idx += (self.env.n_actions if last_action is None else int(last_action),)
        return idx

    def __call__(self, state):
        t, inv, traffic = state
        return self.index(t, inv, traffic, self.env.last_action)


# ======================================================================
# Policies used as baselines and for evaluation
# ======================================================================
class QPolicy:
    def __init__(self, q_table, discretiser):
        self.Q, self.d = q_table, discretiser

    def __call__(self, env, state):
        t, inv, traffic = state
        # use the price of the env being evaluated (not the one the discretiser was built with)
        return int(np.argmax(self.Q[self.d.index(t, inv, traffic, env.last_action)]))


class StaticPolicy:
    def __init__(self, action):
        self.action = action

    def __call__(self, env, state):
        return self.action


class MarkdownRulePolicy:
    """What many retailers do today: start at list price and review weekly.
    Cut 10% if stock is >15% ahead of plan, raise 10% if >15% behind."""

    def __init__(self, list_action=4):
        self.list_action = list_action

    def __call__(self, env, state):
        t, inv, _ = state
        if t == 0 or env.last_action is None:
            return self.list_action
        r = env.inventory_ratio(t, inv)
        a = env.last_action
        if r > 1.15:
            a -= 1
        elif r < 0.85:
            a += 1
        return int(np.clip(a, 0, env.n_actions - 1))


class DPPolicy:
    """Near-optimal benchmark: backward induction on the true demand model
    (inventory on a grid of `unit` units). Only possible because we built the
    simulator; a real retailer never knows the demand curve this exactly."""

    def __init__(self, env, unit=10, max_ratio=1.7):
        self.unit = unit
        n = int(np.ceil(max_ratio * env.expected_season_demand / unit)) + 1
        self.n = n
        T, A, R = env.T, env.n_actions, env.n_traffic
        V = np.zeros((T + 1, n, R))
        V[T] = (np.arange(n) * unit * env.salvage)[:, None]
        self.pi = np.zeros((T, n, R), dtype=np.int16)
        x = np.arange(n)
        for t in range(T - 1, -1, -1):
            EV = V[t + 1] @ env.P.T                 # EV[x, r] = sum_r' P[r, r'] V[t+1, x, r']
            for r in range(R):
                best = np.full(n, -np.inf)
                for a in range(A):
                    mu = env.mean_demand(t, r, a)
                    pmf = nb_grid_pmf(mu, env.k, unit, n)    # pmf[d] = P(demand in grid cell d)
                    # With x cells on hand: sold = min(d, x), next stock = x - min(d, x)
                    p_ge = 1.0 - np.concatenate([[0.0], np.cumsum(pmf)])[:n]          # P(D >= x)
                    sold_lt = np.concatenate([[0.0], np.cumsum(pmf * x)])[:n]         # sum_{d<x} pmf[d] d
                    ev_lt = np.convolve(pmf, EV[:, r])[:n] - pmf * EV[0, r]           # sum_{d<x} pmf[d] EV[x-d]
                    exp_units = (sold_lt + p_ge * x) * unit
                    q = env.prices[a] * exp_units + ev_lt + p_ge * EV[0, r]
                    better = q > best
                    best[better] = q[better]
                    self.pi[t, better, r] = a
                V[t, :, r] = best
        self.V = V

    def __call__(self, env, state):
        t, inv, r = state
        x = min(int(round(inv / self.unit)), self.n - 1)
        return int(self.pi[t, x, r])


def nb_grid_pmf(mu, k, unit, n):
    """Negative-binomial pmf of demand, aggregated into grid cells of `unit` units."""
    # recursion pmf[i] / pmf[i-1] = (k + i - 1) / i * (1 - p), done in log space
    m = n * unit
    p = k / (k + mu)
    i = np.arange(1, m)
    logpmf = k * np.log(p) + np.concatenate([[0.0], np.cumsum(np.log((k + i - 1) / i) + np.log1p(-p))])
    pmf_units = np.exp(logpmf)
    cells = pmf_units.reshape(n, unit).sum(axis=1)
    cells[-1] += max(0.0, 1.0 - cells.sum())
    return cells


# ======================================================================
# Evaluation
# ======================================================================
def run_season(env, policy, initial_inventory=None, traffic=None):
    s = env.reset(initial_inventory, traffic)
    revenue = salvage = 0.0
    sold = lost = changes = 0
    prices = []
    prev = None
    done = False
    while not done:
        a = policy(env, s)
        if prev is not None and a != prev:
            changes += 1
        prev = a
        s, r, done, info = env.step(a)
        revenue += info["revenue"]
        salvage += info["salvage"]
        sold += info["sold"]
        lost += info["lost_sales"]
        prices.append(info["price"])
    I0 = env.initial_inventory
    return {
        "revenue": revenue, "salvage": salvage, "total": revenue + salvage,
        "gross_profit": revenue + salvage - I0 * env.unit_cost,
        "sell_through": sold / I0, "leftover": env.inventory, "lost_sales": lost,
        "price_changes": changes, "avg_price": float(np.mean(prices)),
        "weeks": len(prices), "initial_inventory": I0, "prices": prices,
    }


def evaluate(env, policy, scenarios):
    """scenarios: list of (seed, initial_inventory, traffic). Same scenarios -> fair comparison."""
    out = []
    for seed, inv, tr in scenarios:
        env.rng = np.random.default_rng(seed)
        out.append(run_season(env, policy, inv, tr))
    keys = [k for k in out[0] if k != "prices"]
    return {k: float(np.mean([o[k] for o in out])) for k in keys}, out


def make_scenarios(env, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = env.inv_ratio_range
    return [(int(rng.integers(1 << 31)), int(round(rng.uniform(lo, hi) * env.expected_season_demand)),
             int(rng.choice(env.n_traffic, p=[0.25, 0.5, 0.25]))) for _ in range(n)]
