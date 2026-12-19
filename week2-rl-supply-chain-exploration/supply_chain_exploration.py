"""
Week 2 Assignment - Exploration vs. Exploitation in a Pharmaceutical Supply Chain
==================================================================================

Scenario
--------
A regional distribution center (DC) supplies one hospital and one retail
pharmacy with a temperature-sensitive medication. Every week an RL agent decides
  * how much to ship to each site (5 shipment plans), and
  * which route to use (Standard ground vs. Express courier),
so 5 x 2 = 10 discrete actions (the same Discrete(10) action space as the
assignment template). It must avoid stockouts (patients go without medication)
and overstocking (holding cost and expiry), while keeping distribution cost low.

The script trains tabular Q-learning with six exploration strategies:
    * epsilon-greedy, fixed epsilon (0.01, 0.10, 0.30)
    * epsilon-greedy with epsilon decaying over time (1.0 -> 0.01)
    * Softmax / Boltzmann exploration (fixed tau and decaying tau)
    * Upper Confidence Bound (UCB1-style bonus)
Each strategy is trained over several random seeds; the learned greedy policies
are then tested on the same stream of demand scenarios (common random numbers)
and compared with simple baselines.

The environment follows the Gym/Gymnasium API (reset / step, discrete spaces).
If `gymnasium` is installed it is used as the base class; otherwise a tiny
stand-in for `spaces.Discrete` is used so the script runs with only NumPy and
Matplotlib.

Run:
    python supply_chain_exploration.py                 # full experiment (~2-4 min)
    python supply_chain_exploration.py --seeds 3 --episodes 1000   # quick run

Outputs (written to ./outputs):
    training_curves.csv, test_results.csv, results.json, learned_policy.csv,
    learning_curves.png, supply_chain_metrics.png, test_comparison.png,
    exploration_tradeoff.png, exploration_behaviour.png, console_output.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Optional Gymnasium support (falls back to a minimal Discrete space)
# ---------------------------------------------------------------------------
try:
    import gymnasium as gym
    from gymnasium import spaces

    BaseEnv = gym.Env
    GYM_BACKEND = f"gymnasium {gym.__version__}"
except ImportError:  # pragma: no cover - depends on local install
    BaseEnv = object
    GYM_BACKEND = "built-in Discrete space (gymnasium not installed)"

    class _Discrete:
        def __init__(self, n: int):
            self.n = n
            self._rng = np.random.default_rng()

        def seed(self, seed=None):
            self._rng = np.random.default_rng(seed)

        def sample(self) -> int:
            return int(self._rng.integers(self.n))

    class spaces:  # type: ignore[no-redef]
        Discrete = _Discrete


# ---------------------------------------------------------------------------
# 1. ENVIRONMENT
# ---------------------------------------------------------------------------
SITES = ["Hospital", "Pharmacy"]

# Shipment plans: units sent to (Hospital, Pharmacy) this week.
PLANS = [(0, 0), (15, 0), (0, 10), (15, 10), (30, 20)]
PLAN_NAMES = ["Hold", "Hosp 15", "Pharm 10", "Both std", "Both large"]
ROUTES = ["Standard", "Express"]
ACTION_NAMES = [("Hold (no shipment)" if p == "Hold" else f"{p} / {r}")
                for r in ROUTES for p in PLAN_NAMES]  # a = route*5 + plan; Hold/S == Hold/E

# Route economics. Fixed cost is charged per destination that receives goods.
ROUTE_UNIT_COST = [2.0, 4.0]          # $ per unit shipped
ROUTE_FIXED_COST = [40.0, 100.0]      # $ per destination (truck / courier booking)
ROUTE_ON_TIME = {                     # P(on time) by demand regime
    "Normal": [0.75, 0.97],
    "Surge": [0.55, 0.95],            # ground network congested during a surge
}

# Demand: weekly Poisson demand per site, by regime (Normal vs. flu-season Surge).
REGIMES = ["Normal", "Surge"]
DEMAND_MEAN = {"Normal": (12.0, 8.0), "Surge": (20.0, 14.0)}
P_TO_SURGE, P_TO_NORMAL = 0.10, 0.25  # weekly regime-switch probabilities

CAPACITY = 60                          # max units each site can store
INV_BINS = [10, 20, 30, 45]            # inventory level bins -> 5 levels per site
INV_LABELS = ["0-9", "10-19", "20-29", "30-44", "45-60"]

# Economics of the reward function ($)
REVENUE_PER_UNIT = 8.0     # service revenue / reimbursement per unit dispensed
STOCKOUT_PENALTY = 25.0    # per unit of unmet demand (patient without medication)
HOLDING_COST = 0.5         # per unit of end-of-week inventory
EXPIRY_COST = 10.0         # per unit that cannot be stored (overstock -> wasted)
LATE_PENALTY = 30.0        # SLA penalty per late shipment
REWARD_SCALE = 100.0       # reward = profit / 100 (keeps Q-values ~O(10))

EPISODE_WEEKS = 26         # one episode = half a year of weekly decisions


def inv_level(units: int) -> int:
    for i, edge in enumerate(INV_BINS):
        if units < edge:
            return i
    return len(INV_BINS)


N_LEVELS = len(INV_BINS) + 1
N_STATES = N_LEVELS * N_LEVELS * len(REGIMES)   # 5 x 5 x 2 = 50
N_ACTIONS = len(PLANS) * len(ROUTES)              # 10


def encode_state(inv_h: int, inv_p: int, regime: int) -> int:
    return (regime * N_LEVELS + inv_level(inv_h)) * N_LEVELS + inv_level(inv_p)


def decode_state(s: int):
    regime, rest = divmod(s, N_LEVELS * N_LEVELS)
    lh, lp = divmod(rest, N_LEVELS)
    return lh, lp, regime


class PharmaSupplyChainEnv(BaseEnv):
    """Weekly distribution decisions for one DC -> {hospital, pharmacy}.

    Observation: discrete index of (hospital stock level, pharmacy stock level,
    demand regime) -> 50 states. Action: shipment plan x route -> 10 actions.

    Order of events in a week:
      1. Agent ships according to the plan via the chosen route.
      2. On-time shipments arrive BEFORE demand; late ones arrive AFTER demand
         (so they cannot prevent this week's stockout).
      3. Poisson demand is served from stock; unmet demand is lost.
      4. Stock above capacity expires; holding cost is charged; regime may switch.
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = None):
        super().__init__()
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Discrete(N_STATES)
        self.rng = np.random.default_rng(seed)
        self.inv = [0, 0]
        self.regime = 0
        self.t = 0
        self.scenario = None

    # Pre-drawn random numbers for one episode (lets us test every policy on the
    # *same* demand / delay sequence: common random numbers).
    def draw_scenario(self, rng: np.random.Generator) -> dict:
        return {
            "init": (int(rng.integers(10, 41)), int(rng.integers(5, 31))),
            "regime_u": rng.random(EPISODE_WEEKS),
            "delay_u": rng.random((EPISODE_WEEKS, 2)),
            "poisson": {r: rng.poisson(DEMAND_MEAN[r], size=(EPISODE_WEEKS, 2))
                        for r in REGIMES},
        }

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.scenario = (options or {}).get("scenario") or self.draw_scenario(self.rng)
        self.inv = list(self.scenario["init"])
        self.regime = 0
        self.t = 0
        return encode_state(self.inv[0], self.inv[1], self.regime), {}

    def step(self, action: int):
        sc, t = self.scenario, self.t
        plan, route = PLANS[action % len(PLANS)], action // len(PLANS)
        regime_name = REGIMES[self.regime]

        ship_cost, late_shipments, shipments = 0.0, 0, 0
        late_units = [0, 0]
        for i in range(2):
            q = plan[i]
            if q == 0:
                continue
            shipments += 1
            ship_cost += ROUTE_FIXED_COST[route] + ROUTE_UNIT_COST[route] * q
            if sc["delay_u"][t, i] < ROUTE_ON_TIME[regime_name][route]:
                self.inv[i] += q                 # on time: available for demand
            else:
                late_units[i] = q                # late: arrives after demand
                late_shipments += 1

        demand = sc["poisson"][regime_name][t]
        served, unmet, expired, total_demand = 0, 0, 0, 0
        for i in range(2):
            d = int(demand[i])
            total_demand += d
            s = min(self.inv[i], d)
            served += s
            unmet += d - s
            self.inv[i] = self.inv[i] - s + late_units[i]
            if self.inv[i] > CAPACITY:
                expired += self.inv[i] - CAPACITY
                self.inv[i] = CAPACITY
        holding = HOLDING_COST * (self.inv[0] + self.inv[1])

        profit = (REVENUE_PER_UNIT * served - ship_cost - STOCKOUT_PENALTY * unmet
                  - holding - EXPIRY_COST * expired - LATE_PENALTY * late_shipments)
        reward = profit / REWARD_SCALE

        # Demand regime evolves as a two-state Markov chain.
        u = sc["regime_u"][t]
        if self.regime == 0 and u < P_TO_SURGE:
            self.regime = 1
        elif self.regime == 1 and u < P_TO_NORMAL:
            self.regime = 0

        self.t += 1
        terminated = False
        truncated = self.t >= EPISODE_WEEKS
        info = {
            "ship_cost": ship_cost, "demand": total_demand, "served": served,
            "unmet": unmet, "expired": expired, "holding": holding,
            "shipments": shipments, "late": late_shipments, "profit": profit,
            "stockout_week": unmet > 0,
            "total_cost": ship_cost + holding + EXPIRY_COST * expired
                          + STOCKOUT_PENALTY * unmet + LATE_PENALTY * late_shipments,
        }
        return (encode_state(self.inv[0], self.inv[1], self.regime), reward,
                terminated, truncated, info)


# ---------------------------------------------------------------------------
# 2. EXPLORATION STRATEGIES
# ---------------------------------------------------------------------------
class Strategy:
    """Base class: chooses an action given Q-values for the current state."""

    name = "base"
    family = "base"

    def start_episode(self, episode: int, n_episodes: int):
        pass

    def select(self, q_row: np.ndarray, s: int, counts: np.ndarray, rng) -> int:
        raise NotImplementedError

    def param_text(self) -> str:
        return ""


def argmax_random_tie(q_row: np.ndarray, rng) -> int:
    best = np.flatnonzero(q_row == q_row.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


class EpsilonGreedy(Strategy):
    family = "Epsilon-greedy"

    def __init__(self, epsilon: float):
        self.epsilon = epsilon
        self.name = f"e-greedy (e={epsilon:g})"

    def select(self, q_row, s, counts, rng):
        if rng.random() < self.epsilon:
            return int(rng.integers(len(q_row)))          # explore
        return argmax_random_tie(q_row, rng)               # exploit

    def param_text(self):
        return f"epsilon={self.epsilon:g}"


class DecayingEpsilonGreedy(EpsilonGreedy):
    def __init__(self, eps_start=1.0, eps_end=0.01, decay_frac=0.6):
        super().__init__(eps_start)
        self.eps_start, self.eps_end, self.decay_frac = eps_start, eps_end, decay_frac
        self.name = "e-greedy (decay 1->0.01)"

    def start_episode(self, episode, n_episodes):
        # exponential decay reaching eps_end after decay_frac of training
        k = min(1.0, episode / (self.decay_frac * n_episodes))
        self.epsilon = self.eps_start * (self.eps_end / self.eps_start) ** k

    def param_text(self):
        return f"epsilon {self.eps_start:g}->{self.eps_end:g} over {self.decay_frac:.0%} of episodes"


class Softmax(Strategy):
    family = "Softmax"

    def __init__(self, tau: float, tau_end: float | None = None, decay_frac=0.6):
        self.tau0, self.tau_end, self.decay_frac = tau, tau_end, decay_frac
        self.tau = tau
        self.name = (f"Softmax (tau={tau:g})" if tau_end is None
                     else f"Softmax (decay {tau:g}->{tau_end:g})")

    def start_episode(self, episode, n_episodes):
        if self.tau_end is not None:
            k = min(1.0, episode / (self.decay_frac * n_episodes))
            self.tau = self.tau0 * (self.tau_end / self.tau0) ** k

    def select(self, q_row, s, counts, rng):
        z = (q_row - q_row.max()) / self.tau               # subtract max: numerically stable
        p = np.exp(z)
        p /= p.sum()
        return int(rng.choice(len(q_row), p=p))

    def param_text(self):
        return (f"tau={self.tau0:g}" if self.tau_end is None
                else f"tau {self.tau0:g}->{self.tau_end:g} over {self.decay_frac:.0%} of episodes")


class UCB(Strategy):
    family = "UCB"

    def __init__(self, c: float):
        self.c = c
        self.name = f"UCB (c={c:g})"

    def select(self, q_row, s, counts, rng):
        n_sa = counts[s]
        untried = np.flatnonzero(n_sa == 0)
        if len(untried):                                   # try every action once
            return int(rng.choice(untried))
        bonus = self.c * np.sqrt(math.log(n_sa.sum()) / n_sa)
        return argmax_random_tie(q_row + bonus, rng)

    def param_text(self):
        return f"c={self.c:g}"


def make_strategies():
    return [
        EpsilonGreedy(0.01),
        EpsilonGreedy(0.10),
        EpsilonGreedy(0.30),
        DecayingEpsilonGreedy(1.0, 0.01, 0.6),
        Softmax(0.5),
        Softmax(2.0, 0.02, 0.6),
        UCB(0.5),
        UCB(2.0),
    ]


# ---------------------------------------------------------------------------
# 3. Q-LEARNING
# ---------------------------------------------------------------------------
def q_update(Q, s, a, r, s2, done, alpha, gamma):
    """Bellman update: Q(s,a) <- Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)]."""
    target = r if done else r + gamma * Q[s2].max()
    Q[s, a] += alpha * (target - Q[s, a])


EP_METRICS = ["reward", "ship_cost", "total_cost", "stockout_rate", "stockout_weeks",
              "on_time_rate", "expired", "explore_frac", "coverage"]


def train(strategy: Strategy, n_episodes: int, alpha: float, gamma: float, seed: int):
    """Train one Q-learning agent. Returns Q-table and per-episode metric arrays."""
    rng = np.random.default_rng(seed)               # agent's own randomness
    scen_rng = np.random.default_rng(10_000 + seed) # demand stream: same for every strategy
    env = PharmaSupplyChainEnv()
    Q = np.zeros((N_STATES, N_ACTIONS))
    counts = np.zeros((N_STATES, N_ACTIONS))
    log = {m: np.zeros(n_episodes) for m in EP_METRICS}

    for ep in range(n_episodes):
        strategy.start_episode(ep, n_episodes)
        s, _ = env.reset(options={"scenario": env.draw_scenario(scen_rng)})
        tot = dict(reward=0.0, ship=0.0, cost=0.0, demand=0, unmet=0, so_weeks=0,
                   shipments=0, late=0, expired=0, explore=0)
        done = False
        while not done:
            a = strategy.select(Q[s], s, counts, rng)
            if Q[s, a] < Q[s].max():
                tot["explore"] += 1                       # non-greedy action taken
            s2, r, term, trunc, info = env.step(a)
            done = term or trunc
            counts[s, a] += 1
            q_update(Q, s, a, r, s2, term, alpha, gamma)  # bootstrap on truncation
            s = s2
            tot["reward"] += r
            tot["ship"] += info["ship_cost"]
            tot["cost"] += info["total_cost"]
            tot["demand"] += info["demand"]
            tot["unmet"] += info["unmet"]
            tot["so_weeks"] += info["stockout_week"]
            tot["shipments"] += info["shipments"]
            tot["late"] += info["late"]
            tot["expired"] += info["expired"]

        log["reward"][ep] = tot["reward"]
        log["ship_cost"][ep] = tot["ship"]
        log["total_cost"][ep] = tot["cost"]
        log["stockout_rate"][ep] = tot["unmet"] / max(1, tot["demand"])
        log["stockout_weeks"][ep] = tot["so_weeks"] / EPISODE_WEEKS
        log["on_time_rate"][ep] = 1 - tot["late"] / max(1, tot["shipments"])
        log["expired"][ep] = tot["expired"]
        log["explore_frac"][ep] = tot["explore"] / EPISODE_WEEKS
        log["coverage"][ep] = (counts > 0).mean()
    return Q, counts, log


# ---------------------------------------------------------------------------
# 4. EVALUATION AND BASELINES
# ---------------------------------------------------------------------------
def greedy_policy(Q):
    return np.argmax(Q, axis=1)


def base_stock_policy():
    """Rule of thumb: top up any site below its reorder level, always Standard route."""
    pol = np.zeros(N_STATES, dtype=int)
    for s in range(N_STATES):
        lh, lp, regime = decode_state(s)
        need_h, need_p = lh <= 1, lp <= 1            # below 20 units
        if regime == 1 and (need_h or need_p):
            plan = 4
        elif need_h and need_p:
            plan = 3
        elif need_h:
            plan = 1
        elif need_p:
            plan = 2
        else:
            plan = 0
        pol[s] = plan                                  # route 0 = Standard
    return pol


def evaluate(policy, scenarios, rng_seed=0, random_policy=False):
    env = PharmaSupplyChainEnv()
    rng = np.random.default_rng(rng_seed)
    agg = dict(profit=0.0, ship=0.0, cost=0.0, demand=0, unmet=0, so_weeks=0,
               shipments=0, late=0, expired=0, express=0, steps=0)
    for sc in scenarios:
        s, _ = env.reset(options={"scenario": sc})
        done = False
        while not done:
            a = int(rng.integers(N_ACTIONS)) if random_policy else int(policy[s])
            s, r, term, trunc, info = env.step(a)
            done = term or trunc
            agg["profit"] += info["profit"]
            agg["ship"] += info["ship_cost"]
            agg["cost"] += info["total_cost"]
            agg["demand"] += info["demand"]
            agg["unmet"] += info["unmet"]
            agg["so_weeks"] += info["stockout_week"]
            agg["shipments"] += info["shipments"]
            agg["late"] += info["late"]
            agg["expired"] += info["expired"]
            agg["express"] += (a // len(PLANS) == 1) and info["shipments"] > 0
            agg["steps"] += 1
    n = len(scenarios)
    return {
        "profit_per_episode": agg["profit"] / n,
        "distribution_cost": agg["ship"] / n,
        "total_cost": agg["cost"] / n,
        "stockout_rate": agg["unmet"] / agg["demand"],
        "fill_rate": 1 - agg["unmet"] / agg["demand"],
        "stockout_weeks": agg["so_weeks"] / agg["steps"],
        "on_time_rate": 1 - agg["late"] / max(1, agg["shipments"]),
        "expired_units": agg["expired"] / n,
        "express_share": agg["express"] / max(1, agg["steps"]),
        "cost_per_unit_served": agg["cost"] / max(1, agg["demand"] - agg["unmet"]),
    }


# ---------------------------------------------------------------------------
# 5. PLOTTING
# ---------------------------------------------------------------------------
FAMILY_COLORS = {
    "e-greedy (e=0.01)": "#9ecae1",
    "e-greedy (e=0.1)": "#4292c6",
    "e-greedy (e=0.3)": "#08306b",
    "e-greedy (decay 1->0.01)": "#e6550d",
    "Softmax (tau=0.5)": "#a1d99b",
    "Softmax (decay 2->0.02)": "#238b45",
    "UCB (c=0.5)": "#bcbddc",
    "UCB (c=2)": "#6a51a3",
}


def smooth(x, w):
    if w <= 1:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    return np.concatenate([np.full(w - 1, np.nan), out])


def plot_learning_curves(curves, names, out, window):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for n in names:
        m = curves[n]["reward"]          # (seeds, episodes)
        mu = smooth(m.mean(0), window)
        sd = smooth(m.std(0) / np.sqrt(m.shape[0]), window)
        x = np.arange(1, len(mu) + 1)
        ax.plot(x, mu, label=n, color=FAMILY_COLORS.get(n), lw=1.8)
        ax.fill_between(x, mu - sd, mu + sd, color=FAMILY_COLORS.get(n), alpha=0.15)
    ax.set_xlabel("Training episode (26 weeks each)")
    ax.set_ylabel(f"Episode reward (profit / $100), {window}-ep moving avg")
    ax.set_title("Learning curves by exploration strategy (mean +/- s.e. over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_metrics(curves, names, out, window):
    panels = [("ship_cost", "Distribution (shipping) cost / episode ($)", 1),
              ("stockout_rate", "Stockout rate (% of demand unmet)", 100),
              ("on_time_rate", "On-time delivery rate (%)", 100),
              ("explore_frac", "Share of non-greedy (exploratory) actions (%)", 100)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, title, mult) in zip(axes.flat, panels):
        for n in names:
            mu = smooth(curves[n][key].mean(0), window) * mult
            ax.plot(mu, label=n, color=FAMILY_COLORS.get(n), lw=1.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training episode")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Supply-chain metrics during training (moving average, mean over seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_test(test_rows, out):
    names = [r["policy"] for r in test_rows]
    keys = [("total_cost", "Total cost / episode ($)", 1),
            ("distribution_cost", "Distribution cost / episode ($)", 1),
            ("stockout_rate", "Stockout rate (%)", 100),
            ("on_time_rate", "On-time delivery (%)", 100)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 6), sharey=True)
    colors = [FAMILY_COLORS.get(n, "#999999") for n in names]
    y = np.arange(len(names))
    for ax, (k, title, mult) in zip(axes, keys):
        vals = np.array([r[k] for r in test_rows]) * mult
        errs = np.array([r.get(k + "_sd", 0.0) for r in test_rows]) * mult
        ax.barh(y, vals, xerr=errs, color=colors, alpha=0.9, capsize=3)
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e, yi, f"  {v:,.0f}" if mult == 1 else f"  {v:.1f}", va="center", fontsize=7)
        ax.set_xlim(0, (vals + errs).max() * 1.18)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Test performance of learned greedy policies (exploration off, "
                 "same demand scenarios; error bar = s.d. across seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tradeoff(summary, names, out):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for n in names:
        x = summary[n]["train_avg_total_cost"]
        y = summary[n]["test_total_cost"]
        ax.scatter(x, y, s=120, color=FAMILY_COLORS.get(n), edgecolor="k", zorder=3)
        ax.annotate(n, (x, y), textcoords="offset points", xytext=(7, 4), fontsize=8)
    ax.set_xlabel("Avg total cost per episode DURING training ($)  <- cheaper learning")
    ax.set_ylabel("Total cost per episode of FINAL policy ($)  <- better policy")
    ax.set_title("Exploration trade-off: cost of learning vs. quality of what is learned")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_behaviour(curves, names, out, window):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in names:
        axes[0].plot(curves[n]["coverage"].mean(0) * 100, label=n,
                     color=FAMILY_COLORS.get(n), lw=1.5)
        axes[1].plot(np.cumsum(curves[n]["total_cost"].mean(0)) / 1e6, label=n,
                     color=FAMILY_COLORS.get(n), lw=1.5)
    axes[0].set_title("State-action coverage (% of Q-table entries tried)")
    axes[1].set_title("Cumulative total cost incurred while learning ($M)")
    for ax in axes:
        ax.set_xlabel("Training episode")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------
class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--test-episodes", type=int, default=1000)
    ap.add_argument("--window", type=int, default=100, help="moving-average window")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.out, "console_output.txt"))
    t0 = time.time()

    print("=" * 78)
    print("Q-LEARNING EXPLORATION STRATEGIES - PHARMACEUTICAL SUPPLY CHAIN")
    print("=" * 78)
    print(f"Environment backend : {GYM_BACKEND}")
    print(f"States x actions    : {N_STATES} x {N_ACTIONS} "
          f"(hospital level x pharmacy level x regime) x (plan x route)")
    print(f"Episodes x seeds    : {args.episodes} x {args.seeds}  ({EPISODE_WEEKS} weeks/episode)")
    print(f"alpha={args.alpha}, gamma={args.gamma}, Q initialised to zeros\n")

    strategies_proto = make_strategies()
    names = [s.name for s in strategies_proto]
    curves = {n: {m: np.zeros((args.seeds, args.episodes)) for m in EP_METRICS} for n in names}
    q_tables = {n: [] for n in names}

    # Fixed test set: 1,000 demand/delay scenarios never seen in training.
    test_env = PharmaSupplyChainEnv()
    test_rng = np.random.default_rng(999_999)
    test_scen = [test_env.draw_scenario(test_rng) for _ in range(args.test_episodes)]

    per_seed_test = {n: [] for n in names}
    for si, proto in enumerate(strategies_proto):
        t1 = time.time()
        for seed in range(args.seeds):
            strat = make_strategies()[si]          # fresh strategy object per seed
            Q, counts, log = train(strat, args.episodes, args.alpha, args.gamma, seed)
            for m in EP_METRICS:
                curves[proto.name][m][seed] = log[m]
            q_tables[proto.name].append(Q)
            per_seed_test[proto.name].append(evaluate(greedy_policy(Q), test_scen))
        print(f"  trained {proto.name:<26} [{proto.param_text()}]  ({time.time() - t1:5.1f}s)")

    # ---- summarise -------------------------------------------------------
    metric_keys = list(per_seed_test[names[0]][0].keys())
    test_rows, summary = [], {}
    last = max(1, args.episodes // 10)
    for n in names:
        row = {"policy": n}
        for k in metric_keys:
            vals = np.array([d[k] for d in per_seed_test[n]])
            row[k] = float(vals.mean())
            row[k + "_sd"] = float(vals.std())
        test_rows.append(row)
        c = curves[n]
        summary[n] = {
            "test_total_cost": row["total_cost"],
            "test_profit": row["profit_per_episode"],
            "train_avg_total_cost": float(c["total_cost"].mean()),
            "train_avg_reward": float(c["reward"].mean()),
            "train_cum_cost_musd": float(c["total_cost"].mean(0).sum() / 1e6),
            "final_10pct_reward": float(c["reward"][:, -last:].mean()),
            "final_coverage": float(c["coverage"][:, -1].mean()),
            "explore_frac_first_10pct": float(c["explore_frac"][:, :last].mean()),
            "explore_frac_last_10pct": float(c["explore_frac"][:, -last:].mean()),
            "episodes_to_90pct": None,
        }
        # episodes until the smoothed reward first reaches 90% of the way from its
        # start value to the best final value across strategies (computed below)

    baselines = [
        ("Random actions", evaluate(None, test_scen, random_policy=True)),
        ("Base-stock rule (Standard route)", evaluate(base_stock_policy(), test_scen)),
    ]
    for bname, res in baselines:
        test_rows.append({"policy": bname, **res, **{k + "_sd": 0.0 for k in res}})

    # speed of learning
    target_ref = max(summary[n]["final_10pct_reward"] for n in names)
    for n in names:
        mu = smooth(curves[n]["reward"].mean(0), args.window)
        start = np.nanmin(mu[: args.window * 2])
        thresh = start + 0.9 * (target_ref - start)
        hit = np.flatnonzero(mu >= thresh)
        summary[n]["episodes_to_90pct"] = int(hit[0]) + 1 if len(hit) else None

    # ---- print -----------------------------------------------------------
    print("\nTRAINING (mean over seeds)")
    print(f"{'Strategy':<27}{'avg reward':>11}{'last10% rwd':>12}{'train cost$':>12}"
          f"{'explore% early/late':>21}{'coverage':>10}{'ep->90%':>9}")
    for n in names:
        s = summary[n]
        e90 = s["episodes_to_90pct"]
        print(f"{n:<27}{s['train_avg_reward']:>11.2f}{s['final_10pct_reward']:>12.2f}"
              f"{s['train_avg_total_cost']:>12,.0f}"
              f"{100 * s['explore_frac_first_10pct']:>11.1f} / {100 * s['explore_frac_last_10pct']:<7.1f}"
              f"{100 * s['final_coverage']:>9.1f}%{(str(e90) if e90 else 'never'):>9}")

    print(f"\nTEST: greedy policy, {args.test_episodes} unseen scenarios (mean +/- s.d. over seeds)")
    hdr = (f"{'Policy':<34}{'profit$':>9}{'total cost$':>13}{'dist cost$':>11}"
           f"{'stockout%':>10}{'fill%':>7}{'on-time%':>9}{'express%':>9}{'expired':>8}")
    print(hdr)
    for r in sorted(test_rows, key=lambda r: r["total_cost"]):
        print(f"{r['policy']:<34}{r['profit_per_episode']:>9,.0f}"
              f"{r['total_cost']:>8,.0f}+/-{r['total_cost_sd']:<4.0f}"
              f"{r['distribution_cost']:>9,.0f}{100 * r['stockout_rate']:>10.2f}"
              f"{100 * r['fill_rate']:>7.1f}{100 * r['on_time_rate']:>9.1f}"
              f"{100 * r['express_share']:>9.1f}{r['expired_units']:>8.1f}")

    # Learned policy of the best strategy (seed-majority vote per state)
    best = min(names, key=lambda n: summary[n]["test_total_cost"])
    votes = np.zeros((N_STATES, N_ACTIONS), dtype=int)
    for Q in q_tables[best]:
        votes[np.arange(N_STATES), greedy_policy(Q)] += 1
    pol = votes.argmax(1)
    print(f"\nLEARNED POLICY - {best} (majority vote over seeds)")
    print("Rows = hospital stock, columns = pharmacy stock; cell = plan/route (S=Standard, E=Express)")
    short = ["Hold", "H15", "P10", "Both", "Large"]
    policy_rows = []
    for regime in range(2):
        print(f"  Regime: {REGIMES[regime]}")
        print("   Hosp\\Pharm " + "".join(f"{l:>12}" for l in INV_LABELS))
        for lh in range(N_LEVELS):
            cells = []
            for lp in range(N_LEVELS):
                s = (regime * N_LEVELS + lh) * N_LEVELS + lp
                a = pol[s]
                cells.append("Hold" if a % 5 == 0 else f"{short[a % 5]}/{'SE'[a // 5]}")
                policy_rows.append({"regime": REGIMES[regime], "hospital_stock": INV_LABELS[lh],
                                    "pharmacy_stock": INV_LABELS[lp], "action": ACTION_NAMES[a],
                                    "seed_agreement": f"{votes[s, a]}/{args.seeds}",
                                    "base_stock_action": ACTION_NAMES[base_stock_policy()[s]]})
            print(f"   {INV_LABELS[lh]:>9}  " + "".join(f"{c:>12}" for c in cells))

    # ---- files -----------------------------------------------------------
    with open(os.path.join(args.out, "test_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
        w.writeheader()
        w.writerows(test_rows)
    with open(os.path.join(args.out, "learned_policy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(policy_rows[0].keys()))
        w.writeheader()
        w.writerows(policy_rows)
    with open(os.path.join(args.out, "training_curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "episode"] + [f"{m}_mean" for m in EP_METRICS])
        for n in names:
            means = [curves[n][m].mean(0) for m in EP_METRICS]
            for ep in range(args.episodes):
                w.writerow([n, ep + 1] + [f"{v[ep]:.5f}" for v in means])

    # downsampled curves for the slide deck
    step = max(1, args.episodes // 30)
    deck_curves = {}
    for n in names:
        deck_curves[n] = {}
        for m in ["reward", "ship_cost", "stockout_rate", "on_time_rate", "explore_frac", "total_cost"]:
            mu = smooth(curves[n][m].mean(0), args.window)
            idx = list(range(args.window - 1, args.episodes, step))
            deck_curves[n][m] = [round(float(mu[i]), 4) for i in idx]
        deck_curves[n]["episodes"] = [i + 1 for i in idx]

    results = {
        "config": {**vars(args), "states": N_STATES, "actions": N_ACTIONS,
                   "episode_weeks": EPISODE_WEEKS, "plans": PLANS, "routes": ROUTES,
                   "route_unit_cost": ROUTE_UNIT_COST, "route_fixed_cost": ROUTE_FIXED_COST,
                   "route_on_time": ROUTE_ON_TIME, "demand_mean": DEMAND_MEAN,
                   "economics": {"revenue_per_unit": REVENUE_PER_UNIT,
                                 "stockout_penalty": STOCKOUT_PENALTY,
                                 "holding_cost": HOLDING_COST, "expiry_cost": EXPIRY_COST,
                                 "late_penalty": LATE_PENALTY, "reward_scale": REWARD_SCALE},
                   "strategies": {s.name: s.param_text() for s in strategies_proto}},
        "summary": summary,
        "test": test_rows,
        "best_strategy": best,
        "deck_curves": deck_curves,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)

    plot_learning_curves(curves, names, os.path.join(args.out, "learning_curves.png"), args.window)
    plot_metrics(curves, names, os.path.join(args.out, "supply_chain_metrics.png"), args.window)
    plot_test(test_rows, os.path.join(args.out, "test_comparison.png"))
    plot_tradeoff(summary, names, os.path.join(args.out, "exploration_tradeoff.png"))
    plot_behaviour(curves, names, os.path.join(args.out, "exploration_behaviour.png"), args.window)

    print(f"\nBest strategy on test cost: {best}")
    print(f"Outputs written to {args.out}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
