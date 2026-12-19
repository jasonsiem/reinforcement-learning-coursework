"""
Week 5: A basic Multi-Agent System (MAS) for drone delivery, trained with Hierarchical RL.

Scenario
    A fleet of 4 delivery drones serves a 12 x 12 city grid with no-fly zones and two
    charging pads. Customers publish delivery orders (pickup cell -> drop-off cell, with a
    pickup window and a delivery deadline) on an open order board. Demand comes in waves:
    quiet periods, normal periods and lunch-rush periods. Drones must decide which orders to
    take, when to recharge, and how to fly there through gusty wind without draining the
    battery.

Environment
    `DroneDeliveryEnv` is a Gymnasium environment (registered as "DroneDelivery-v0") with a
    multi-agent, PettingZoo-style parallel API: `step()` takes a dict {drone_id: action} and
    returns dicts of observations / rewards / terminations / truncations. Primitive actions are
    N, S, E, W, HOVER, INTERACT (pick up / drop off) and CHARGE.

Hierarchical RL (three levels, trained bottom-up as in h-DQN, Kulkarni et al., 2016)
    Level 1  StrategySelector  - learns WHEN to cooperate or compete. Every 20 steps it reads
                                 fleet state (order backlog, recent demand, mean battery) and picks
                                 a team mode.
                                 Tabular SMDP Q-learning.
    Level 2  OptionPolicy      - each drone, when idle, picks an option: serve one of up to 4
                                 candidate orders, recharge, or wait. Linear SMDP Q-learning over
                                 options (Sutton, Precup & Singh, 1999); one shared-weight policy
                                 per mode, executed independently by every drone.
    Level 3  NavController     - flies the drone to the option's sub-goal with primitive moves.
                                 Goal-conditioned tabular Q-learning, all goals updated from
                                 every transition (Kaelbling, 1993).

Strategies (how agents interact)
    Cooperative  - drones share an order "claims board" (an order claimed by one drone is
                   invisible to the others), share positions, and are rewarded partly on team
                   reward. Cost: every claim needs a short consensus round (SYNC_STEPS hover).
    Competitive  - no information sharing. Every drone sees every open order, is rewarded only
                   on its own deliveries and energy, and the first drone to arrive gets the
                   parcel. Drones that lose a race have wasted the trip.

Usage
    python mas_drone_hrl.py              # train all levels, evaluate, write outputs/ + charts
    python mas_drone_hrl.py --quick      # small smoke-test run
    python mas_drone_hrl.py --demo       # load trained models and watch one episode in the terminal
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CHARTS = os.path.join(OUT, "charts")
MODELS = os.path.join(OUT, "models")

# =====================================================================================
# Configuration
# =====================================================================================
LAYOUT = [  # '#' = no-fly zone, 'P' = charging pad / depot, '.' = open air
    "............",
    ".##......##.",
    ".##......##.",
    "............",
    "....####....",
    "....####....",
    "............",
    "..#......#..",
    "..#..##..#..",
    ".....##.....",
    ".P........P.",
    "............",
]

CFG = dict(
    n_drones=4,
    episode_len=240,          # steps per episode (one "shift")
    battery_cap=70.0,
    e_move=1.0,               # energy per move
    e_carry=0.5,              # extra energy per move while carrying a parcel
    e_hover=0.4,              # energy for hovering / interacting
    charge_rate=12.0,         # energy restored per step on a pad
    wind_prob=0.10,           # chance a move is replaced by a random gust direction
    crash_downtime=15,        # steps a drone is out after its battery hits zero
    max_open_orders=14,
    pickup_patience=35,       # order is cancelled if not picked up within this many steps
    deadline_buffer=30,       # deadline = created + shortest trip + buffer
    rates={"quiet": 0.06, "normal": 0.25, "rush": 0.60},  # mean new orders per step
    phase_len=(30, 60),
    # rewards
    r_ontime=10.0, r_late=4.0, r_cancel=-3.0, r_crash=-25.0, r_lost=-5.0, energy_cost=0.1,
    # interaction strategies
    sync_steps=2,             # consensus round (hover steps) per claim in cooperative mode
    coop_team_share=0.5,      # cooperative reward = (1-share)*own + share*team mean
    # HRL
    segment_len=20,           # high-level decision interval (steps)
    n_candidates=4,           # candidate orders offered to the option policy
    gamma=0.97,               # per-step discount (levels 2 and 3)
    gamma_high=0.90,          # per-segment discount (level 1)
)

ACTIONS = ["N", "S", "E", "W", "HOVER", "INTERACT", "CHARGE"]
MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, 1), 3: (0, -1)}
HOVER, INTERACT, CHARGE = 4, 5, 6
COOP, COMP = 0, 1
MODE_NAMES = {COOP: "cooperative", COMP: "competitive"}


class GridMap:
    """Static city map: free cells, pads, and all-pairs shortest flight distances (BFS)."""

    def __init__(self, layout):
        self.h, self.w = len(layout), len(layout[0])
        self.free = np.array([[c != "#" for c in row] for row in layout])
        self.cells = [(r, c) for r in range(self.h) for c in range(self.w) if self.free[r, c]]
        self.idx = {rc: i for i, rc in enumerate(self.cells)}
        self.n = len(self.cells)
        self.pads = [self.idx[(r, c)] for r in range(self.h) for c in range(self.w) if layout[r][c] == "P"]
        # neighbour table: nxt[cell, move] -> cell (stays put if blocked)
        self.nxt = np.zeros((self.n, 4), dtype=np.int64)
        for i, (r, c) in enumerate(self.cells):
            for m, (dr, dc) in MOVES.items():
                rr, cc = r + dr, c + dc
                ok = 0 <= rr < self.h and 0 <= cc < self.w and self.free[rr, cc]
                self.nxt[i, m] = self.idx[(rr, cc)] if ok else i
        self.dist = np.full((self.n, self.n), 999, dtype=np.int64)
        for s in range(self.n):
            self.dist[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in self.nxt[u]:
                    if self.dist[s, v] > self.dist[s, u] + 1:
                        self.dist[s, v] = self.dist[s, u] + 1
                        q.append(v)
        assert self.dist.max() < 999, "map must be connected"
        self.pad_dist = self.dist[:, self.pads].min(axis=1)
        self.nearest_pad = np.array(self.pads)[self.dist[:, self.pads].argmin(axis=1)]


# =====================================================================================
# Environment
# =====================================================================================
class DroneDeliveryEnv(gym.Env):
    """Multi-agent drone delivery environment (Gymnasium API, parallel multi-agent style)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, cfg=None, fixed_rate=None, render_mode=None):
        self.cfg = dict(CFG, **(cfg or {}))
        self.map = GridMap(LAYOUT)
        self.n_drones = self.cfg["n_drones"]
        self.agents = [f"drone_{i}" for i in range(self.n_drones)]
        self.fixed_rate = fixed_rate        # constant demand (used for the load sweep)
        self.render_mode = render_mode
        m, cap = self.map, self.cfg["battery_cap"]
        per_agent_obs = spaces.Dict({
            "pos": spaces.Discrete(m.n),
            "battery": spaces.Box(0.0, cap, shape=(1,), dtype=np.float32),
            "carrying": spaces.Discrete(2),
            # order board: [pickup, dropoff, steps_to_deadline, steps_to_cancel, status]; -1 rows unused
            "orders": spaces.Box(-1e4, 1e4, shape=(self.cfg["max_open_orders"], 5), dtype=np.float32),
        })
        self.observation_space = spaces.Dict({a: per_agent_obs for a in self.agents})
        self.action_space = spaces.Dict({a: spaces.Discrete(len(ACTIONS)) for a in self.agents})

    # ---- demand profile ------------------------------------------------------------
    def _make_profile(self):
        T, rates = self.cfg["episode_len"], self.cfg["rates"]
        if self.fixed_rate is not None:
            return np.full(T, self.fixed_rate), np.array(["fixed"] * T, dtype=object)
        lam, lab, t = np.zeros(T), np.empty(T, dtype=object), 0
        names = list(rates)
        while t < T:
            name = names[self.np_random.integers(len(names))]
            L = int(self.np_random.integers(*self.cfg["phase_len"]))
            lam[t:t + L], lab[t:t + L] = rates[name], name
            t += L
        return lam, lab

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        c, m = self.cfg, self.map
        self.t = 0
        self.rate, self.phase = self._make_profile()
        self.pos = np.array([m.pads[i % len(m.pads)] for i in range(self.n_drones)])
        self.battery = np.full(self.n_drones, c["battery_cap"])
        self.carrying = [None] * self.n_drones
        self.down = np.zeros(self.n_drones, dtype=int)
        self.orders = {}
        self.next_order_id = 0
        self.stats = dict(delivered=0, ontime=0, late=0, cancelled=0, crashes=0, lost=0,
                          energy=0.0, rejected=0, created=0, delivery_time=[])
        self.per_drone_deliveries = np.zeros(self.n_drones, dtype=int)
        for _ in range(3):
            self._spawn_order()
        return self._obs(), {"team_penalty": 0.0}

    def _spawn_order(self):
        c, m = self.cfg, self.map
        if sum(o["status"] == "open" for o in self.orders.values()) >= c["max_open_orders"]:
            self.stats["rejected"] += 1
            return
        while True:
            p, d = self.np_random.integers(m.n, size=2)
            if p != d and p not in m.pads and d not in m.pads:
                break
        oid = self.next_order_id
        self.next_order_id += 1
        self.orders[oid] = dict(id=oid, pickup=int(p), dropoff=int(d), created=self.t,
                                cancel_at=self.t + c["pickup_patience"],
                                deadline=self.t + int(m.dist[p, d]) + c["deadline_buffer"],
                                status="open", carrier=None)
        self.stats["created"] += 1

    def open_orders(self):
        return [o for o in self.orders.values() if o["status"] == "open"]

    def _obs(self):
        board = np.full((self.cfg["max_open_orders"], 5), -1.0, dtype=np.float32)
        for k, o in enumerate(self.open_orders()[: self.cfg["max_open_orders"]]):
            board[k] = [o["pickup"], o["dropoff"], o["deadline"] - self.t, o["cancel_at"] - self.t, 0]
        return {a: {"pos": int(self.pos[i]),
                    "battery": np.array([self.battery[i]], dtype=np.float32),
                    "carrying": int(self.carrying[i] is not None),
                    "orders": board.copy()} for i, a in enumerate(self.agents)}

    def step(self, actions):
        c, m = self.cfg, self.map
        rew = np.zeros(self.n_drones)
        events = []
        order = self.np_random.permutation(self.n_drones)   # random tie-break for pickup races
        for i in order:
            if self.down[i] > 0:                     # crashed drone being recovered
                self.down[i] -= 1
                if self.down[i] == 0:
                    self.pos[i] = m.pads[i % len(m.pads)]
                    self.battery[i] = c["battery_cap"]
                continue
            a = int(actions[self.agents[i]] if isinstance(actions, dict) else actions[i])
            energy = c["e_hover"]
            if a < 4:
                if self.np_random.random() < c["wind_prob"]:
                    a = int(self.np_random.integers(4))
                self.pos[i] = m.nxt[self.pos[i], a]
                energy = c["e_move"] + (c["e_carry"] if self.carrying[i] is not None else 0.0)
            elif a == INTERACT:
                oid = self.carrying[i]
                if oid is not None and self.orders[oid]["dropoff"] == self.pos[i]:
                    o = self.orders[oid]
                    on_time = self.t <= o["deadline"]
                    o["status"] = "delivered"
                    rew[i] += c["r_ontime"] if on_time else c["r_late"]
                    self.stats["delivered"] += 1
                    self.stats["ontime" if on_time else "late"] += 1
                    self.stats["delivery_time"].append(self.t - o["created"])
                    self.per_drone_deliveries[i] += 1
                    self.carrying[i] = None
                    events.append(("deliver", i, oid))
                elif oid is None:
                    here = [o for o in self.open_orders() if o["pickup"] == self.pos[i]]
                    if here:
                        o = min(here, key=lambda o: o["deadline"])
                        o["status"], o["carrier"] = "carried", i
                        self.carrying[i] = o["id"]
                        events.append(("pickup", i, o["id"]))
            elif a == CHARGE and self.pos[i] in m.pads:
                self.battery[i] = min(c["battery_cap"], self.battery[i] + c["charge_rate"])
                energy = 0.0
            self.battery[i] -= energy
            self.stats["energy"] += energy
            rew[i] -= c["energy_cost"] * energy
            if self.battery[i] <= 0:                 # battery depleted: crash + recovery
                rew[i] += c["r_crash"]
                self.stats["crashes"] += 1
                if self.carrying[i] is not None:
                    self.orders[self.carrying[i]]["status"] = "lost"
                    self.stats["lost"] += 1
                    rew[i] += c["r_lost"]
                    self.carrying[i] = None
                self.battery[i] = 0.0
                self.down[i] = c["crash_downtime"]
                events.append(("crash", i, None))
        team_penalty = 0.0
        for o in self.open_orders():
            if self.t >= o["cancel_at"]:
                o["status"] = "cancelled"
                self.stats["cancelled"] += 1
                team_penalty += c["r_cancel"]
        self.t += 1
        if self.t < c["episode_len"]:
            for _ in range(self.np_random.poisson(self.rate[self.t])):
                self._spawn_order()
        trunc = self.t >= c["episode_len"]
        rewards = {a: float(rew[i]) for i, a in enumerate(self.agents)}
        info = {"team_penalty": team_penalty, "events": events}
        return (self._obs(), rewards, {a: False for a in self.agents},
                {a: trunc for a in self.agents}, info)

    def render(self):
        m = self.map
        g = [list(row.replace("P", "+")) for row in LAYOUT]
        for o in self.open_orders():
            r, cc = m.cells[o["pickup"]]
            g[r][cc] = "o"
        for i in range(self.n_drones):
            if self.down[i] == 0:
                r, cc = m.cells[self.pos[i]]
                g[r][cc] = str(i) if self.carrying[i] is None else "ABCD"[i]
        lines = [" ".join(row) for row in g]
        lines.append(f"t={self.t:3d} demand={self.phase[min(self.t, len(self.phase) - 1)]:<6} "
                     f"open={len(self.open_orders()):2d} delivered={self.stats['delivered']:3d} "
                     f"battery={np.round(self.battery).astype(int).tolist()}")
        return "\n".join(lines)


gym.register(id="DroneDelivery-v0", entry_point=DroneDeliveryEnv)


def make_env(**kw):
    # disable_env_checker: the env returns per-agent dicts (multi-agent), which the
    # single-agent passive checker would flag.
    return gym.make("DroneDelivery-v0", disable_env_checker=True, **kw).unwrapped


# =====================================================================================
# Level 3: goal-conditioned navigation controller
# =====================================================================================
class NavController:
    """Tabular Q(goal, cell, move). Every transition updates the Q-values of ALL goals at once
    (Kaelbling, 1993), so one pass of experience trains the controller for every sub-goal."""

    def __init__(self, gmap, gamma=0.97, alpha=0.5):
        self.m, self.gamma, self.alpha = gmap, gamma, alpha
        self.Q = np.zeros((gmap.n, gmap.n, 4))      # [goal, cell, move(N,S,E,W)]

    def act(self, cell, goal, rng=None, eps=0.0):
        if rng is not None and rng.random() < eps:
            return int(rng.integers(4))
        q = self.Q[goal, cell]
        best = np.flatnonzero(q == q.max())
        return int(best[0] if rng is None else rng.choice(best))

    def update(self, s, a, s2):
        G = np.arange(self.m.n)
        reached = (G == s2)
        r = np.where(reached, 0.0, -1.0)
        target = r + self.gamma * self.Q[:, s2, :].max(axis=1) * (~reached)
        self.Q[:, s, a] += self.alpha * (target - self.Q[:, s, a])
        self.Q[G, G, :] = 0.0

    def train(self, episodes, rng, wind_prob, log, eval_every=250):
        m = self.m
        for ep in range(episodes):
            eps = max(0.05, 1.0 - ep / (0.6 * episodes))
            s, g = rng.integers(m.n, size=2)
            for _ in range(60):
                a = self.act(s, g, rng, eps)
                a_exec = int(rng.integers(4)) if rng.random() < wind_prob else a
                s2 = m.nxt[s, a_exec]
                self.update(s, a, s2)
                s = s2
                if s == g:
                    break
            if (ep + 1) % eval_every == 0 or ep == 0:
                sr, ratio = self.evaluate(rng, wind_prob)
                log.append(dict(episode=ep + 1, success_rate=sr, path_ratio=ratio))
                print(f"  [L3 nav] ep {ep + 1:5d}  success={sr:.3f}  steps/optimal={ratio:.2f}")

    def evaluate(self, rng, wind_prob, n=300):
        m, ok, ratios = self.m, 0, []
        for _ in range(n):
            s, g = rng.integers(m.n, size=2)
            if s == g:
                continue
            d0, steps = m.dist[s, g], 0
            while s != g and steps < 4 * d0 + 10:
                a = self.act(s, g)
                a = int(rng.integers(4)) if rng.random() < wind_prob else a
                s = m.nxt[s, a]
                steps += 1
            if s == g:
                ok += 1
                ratios.append(steps / d0)
        return ok / n, float(np.mean(ratios)) if ratios else float("nan")


# =====================================================================================
# Level 2: option policy (task allocation) - linear SMDP Q-learning, shared by all drones
# =====================================================================================
N_SERVE_F, N_CHARGE_F, N_WAIT_F = 10, 5, 3
N_FEAT = N_SERVE_F + N_CHARGE_F + N_WAIT_F


class OptionPolicy:
    def __init__(self, mode, alpha=0.01, seed=0):
        self.mode = mode
        self.alpha = alpha
        self.w = np.zeros(N_FEAT)
        self.w[N_SERVE_F] = 0.5      # small prior so untrained drones try serving and charging
        self.rng = np.random.default_rng(seed)

    def q(self, phi):
        return phi @ self.w

    def update(self, phi, target):
        td = target - phi @ self.w
        self.w += self.alpha * np.clip(td, -5, 5) * phi
        return td


class FleetState:
    """Per-episode MAS bookkeeping: each drone's running option and the shared claims board
    (the cooperation channel; competitors do not read or write it)."""

    def __init__(self, n):
        self.opt = [None] * n
        self.claims = {}            # order_id -> drone
        self.pending = [None] * n   # (phi, R, discount) awaiting bootstrap at next decision
        self.wasted_trips = 0
        self.races_lost = 0


def option_candidates(env, i, mode, fleet, k):
    """Build the option set and feature vectors for drone i (decentralized: uses only what the
    drone can see in the given interaction mode)."""
    c, m = env.cfg, env.map
    p, b, t, cap = env.pos[i], env.battery[i], env.t, c["battery_cap"]
    orders = env.open_orders()
    if mode == COOP:
        orders = [o for o in orders if fleet.claims.get(o["id"], i) == i]
    load = min(len(env.open_orders()) / (2.0 * env.n_drones), 2.0)
    orders = sorted(orders, key=lambda o: m.dist[p, o["pickup"]])[:k]
    opts, feats = [], []
    for o in orders:
        dp, dt = m.dist[p, o["pickup"]], m.dist[o["pickup"], o["dropoff"]]
        need = (dp + dt) * c["e_move"] + dt * c["e_carry"] + m.pad_dist[o["dropoff"]] * c["e_move"] + 4
        slack = o["deadline"] - t - dp - dt
        n_closer = 0
        if mode == COOP:  # positions are shared only between cooperating drones
            n_closer = sum(1 for j in range(env.n_drones) if j != i and env.down[j] == 0
                           and fleet.opt[j] is None and m.dist[env.pos[j], o["pickup"]] < dp)
        phi = np.zeros(N_FEAT)
        phi[:N_SERVE_F] = [1.0, dp / 20, dt / 20, np.clip(slack / 30, -1, 1), float(slack >= 0),
                           float(o["cancel_at"] - t - dp < 0), (b - need) / cap, float(b < need),
                           n_closer / 3, load]
        opts.append(("serve", o["id"]))
        feats.append(phi)
    phi = np.zeros(N_FEAT)
    phi[N_SERVE_F:N_SERVE_F + N_CHARGE_F] = [1.0, b / cap, (b / cap) ** 2, m.pad_dist[p] / 20, load]
    opts.append(("charge", None))
    feats.append(phi)
    phi = np.zeros(N_FEAT)
    phi[N_SERVE_F + N_CHARGE_F:] = [1.0, b / cap, load]
    opts.append(("wait", None))
    feats.append(phi)
    return opts, np.array(feats)


def start_option(env, i, choice, mode, fleet):
    kind, oid = choice
    o = dict(kind=kind, oid=oid, phase="sync" if (kind == "serve" and mode == COOP) else "go",
             sync=env.cfg["sync_steps"], t0=env.t, wait=3)
    if kind == "serve" and mode == COOP:
        fleet.claims[oid] = i
    fleet.opt[i] = o


def option_step(env, i, nav, fleet):
    """Low-level execution of drone i's current option. Returns a primitive action and whether
    the option has terminated (after this action)."""
    m, o = env.map, fleet.opt[i]
    p = env.pos[i]
    if env.t - o["t0"] > 90:
        return HOVER, True
    if o["kind"] == "wait":
        o["wait"] -= 1
        return HOVER, o["wait"] <= 0
    if o["kind"] == "charge":
        if p in m.pads:
            return CHARGE, env.battery[i] + env.cfg["charge_rate"] >= 0.95 * env.cfg["battery_cap"]
        return nav.act(p, m.nearest_pad[p]), False
    # serve
    if o["phase"] == "sync":
        o["sync"] -= 1
        if o["sync"] <= 0:
            o["phase"] = "go"
        return HOVER, False
    carried = env.carrying[i]
    if carried is None:
        order = env.orders[o["oid"]]
        if order["status"] != "open":                    # someone else got it, or it expired
            fleet.wasted_trips += 1
            if order["status"] == "carried":
                fleet.races_lost += 1
            return HOVER, True
        if p == order["pickup"]:
            return INTERACT, False
        return nav.act(p, order["pickup"]), False
    dest = env.orders[carried]["dropoff"]
    if p == dest:
        return INTERACT, True
    return nav.act(p, dest), False


# =====================================================================================
# Level 1: strategy selector (cooperate vs compete) - tabular SMDP Q-learning
# =====================================================================================
class StrategySelector:
    LOAD_BINS = [3, 6, 10]          # open orders on the board: 0-2 | 3-5 | 6-9 | 10+
    ARR_BINS = [3, 8]               # orders that arrived in the last segment: 0-2 | 3-7 | 8+
    BATT_BINS = [0.5]               # fleet mean battery: <50% | >=50%
    LOAD_LABELS = ["0-2", "3-5", "6-9", "10+"]
    ARR_LABELS = ["0-2", "3-7", "8+"]
    BATT_LABELS = ["<50%", ">=50%"]

    def __init__(self, alpha=0.1, gamma=0.9, min_alpha=0.02):
        self.Q = np.zeros((len(self.LOAD_BINS) + 1, len(self.ARR_BINS) + 1, len(self.BATT_BINS) + 1, 2))
        self.alpha, self.gamma, self.min_alpha = alpha, gamma, min_alpha
        self.visits = np.zeros_like(self.Q)

    def state(self, env):
        """(backlog, recent demand, fleet battery). Recent arrivals tell a quiet period apart from a
        busy one that the drones are currently keeping up with - the backlog alone cannot."""
        horizon = env.t - env.cfg["segment_len"]
        arrivals = sum(1 for o in env.orders.values() if o["created"] > horizon)
        load = int(np.digitize(len(env.open_orders()), self.LOAD_BINS))
        arr = int(np.digitize(arrivals, self.ARR_BINS))
        batt = int(np.digitize(env.battery.mean() / env.cfg["battery_cap"], self.BATT_BINS))
        return load, arr, batt

    def select(self, s, rng=None, eps=0.0):
        if rng is not None and rng.random() < eps:
            return int(rng.integers(2))
        q = self.Q[s]
        return int(np.argmax(q)) if q[0] != q[1] else COOP

    def update(self, s, a, R, s2, done):
        self.visits[s][a] += 1
        alpha = max(self.min_alpha, min(self.alpha, 1.0 / self.visits[s][a]))  # sample-average start
        target = R + (0.0 if done else self.gamma * self.Q[s2].max())
        self.Q[s][a] += alpha * (target - self.Q[s][a])


def threshold_selector(env):
    """Hand-written high-level rule in the style of the assignment example: cooperate while the
    backlog is small (avoid races), compete when it is large (skip coordination overhead)."""
    return COOP if len(env.open_orders()) < 1.5 * env.n_drones else COMP


# =====================================================================================
# Episode runner: wires the three levels (or a baseline) to the environment
# =====================================================================================
def run_episode(env, seed, nav, opt_pols, allocation="hrl", mode_policy="coop", selector=None,
                train_options=False, train_selector=False, eps_opt=0.0, eps_sel=0.0, rng=None,
                frames=None):
    """allocation: 'hrl' | 'greedy' | 'random'.
    mode_policy: 'coop' | 'comp' | 'learned' | 'threshold'."""
    c = env.cfg
    rng = rng or np.random.default_rng(seed)
    env.reset(seed=int(seed))
    n, gamma = env.n_drones, c["gamma"]
    fleet = FleetState(n)
    team_reward, mode_steps = 0.0, np.zeros(2)
    mode = COMP if mode_policy == "comp" else COOP
    seg_state, seg_R = None, 0.0
    mode_trace = []

    def pick_mode():
        if mode_policy == "coop":
            return COOP
        if mode_policy == "comp":
            return COMP
        if mode_policy == "threshold":
            return threshold_selector(env)
        return selector.select(selector.state(env), rng, eps_sel)

    for t in range(c["episode_len"]):
        # ---------------- Level 1: team strategy every segment_len steps
        if t % c["segment_len"] == 0:
            new_state = selector.state(env) if selector is not None else None
            if train_selector and seg_state is not None:
                selector.update(seg_state, mode, seg_R / 10.0, new_state, False)
            new_mode = pick_mode()
            if new_mode != mode:
                if new_mode == COMP:
                    fleet.claims.clear()
                else:   # register current targets on the claims board, first come first served
                    for j in range(n):
                        oj = fleet.opt[j]
                        if oj and oj["kind"] == "serve" and oj["oid"] not in fleet.claims:
                            fleet.claims[oj["oid"]] = j
            mode, seg_state, seg_R = new_mode, new_state, 0.0
        mode_steps[mode] += 1
        mode_trace.append(mode)

        # ---------------- Level 2 + 3: each drone picks / executes options
        actions = {}
        for i in range(n):
            if env.down[i] > 0:
                actions[env.agents[i]] = HOVER
                continue
            if fleet.opt[i] is None:
                if allocation == "hrl":
                    pol = opt_pols[mode]
                    opts, feats = option_candidates(env, i, mode, fleet, c["n_candidates"])
                    qs = feats @ pol.w
                    if train_options and fleet.pending[i] is not None:
                        phi0, R, disc = fleet.pending[i]
                        pol.update(phi0, R + disc * qs.max())
                    k = int(rng.integers(len(opts))) if rng.random() < eps_opt else int(np.argmax(qs))
                    fleet.pending[i] = [feats[k], 0.0, 1.0]
                    choice = opts[k]
                else:
                    choice = heuristic_choice(env, i, allocation, fleet, rng)
                    use_mode = COOP if allocation == "greedy" else COMP
                    start_option(env, i, choice, use_mode, fleet)
                    choice = None
                if choice is not None:
                    start_option(env, i, choice, mode, fleet)
            a, done = option_step(env, i, nav, fleet)
            actions[env.agents[i]] = a
            if done:
                fleet.opt[i] = ("done",)          # cleared after the env step
        _, rewards, _, _, info = env.step(actions)
        r = np.array([rewards[a] for a in env.agents])
        step_team = r.sum() + info["team_penalty"]
        team_reward += step_team
        seg_R += step_team

        # credit rewards to running options (level 2 learning signal depends on mode)
        for i in range(n):
            if fleet.pending[i] is not None:
                if mode == COOP:
                    ri = (1 - c["coop_team_share"]) * r[i] + c["coop_team_share"] * step_team / n
                else:
                    ri = r[i]
                fleet.pending[i][1] += fleet.pending[i][2] * ri / 10.0
                fleet.pending[i][2] *= gamma
            if fleet.opt[i] == ("done",) or (env.down[i] > 0 and fleet.opt[i] is not None):
                if fleet.opt[i] != ("done",) and fleet.opt[i]["kind"] == "serve":
                    fleet.claims.pop(fleet.opt[i]["oid"], None)
                fleet.opt[i] = None
        for oid in [k for k, o in fleet.claims.items() if env.orders[k]["status"] != "open"
                    and env.carrying[o] != k]:
            fleet.claims.pop(oid, None)
        if frames is not None:
            frames.append(snapshot(env, fleet, mode))

    # episode end: terminal updates
    if train_options:
        for i in range(n):
            if fleet.pending[i] is not None:
                phi0, R, _ = fleet.pending[i]
                opt_pols[mode].update(phi0, R)
    if train_selector and seg_state is not None:
        selector.update(seg_state, mode, seg_R / 10.0, seg_state, True)

    s = env.stats
    dd = env.per_drone_deliveries.astype(float)
    jain = (dd.sum() ** 2) / (n * (dd ** 2).sum()) if dd.sum() > 0 else 1.0
    return dict(team_reward=team_reward, delivered=s["delivered"], ontime=s["ontime"],
                late=s["late"], cancelled=s["cancelled"], crashes=s["crashes"], lost=s["lost"],
                energy=s["energy"], created=s["created"],
                energy_per_delivery=s["energy"] / max(1, s["delivered"]),
                ontime_rate=s["ontime"] / max(1, s["created"]),
                mean_delivery_time=float(np.mean(s["delivery_time"])) if s["delivery_time"] else float("nan"),
                wasted_trips=fleet.wasted_trips, races_lost=fleet.races_lost,
                coop_share=mode_steps[COOP] / mode_steps.sum(), fairness=jain,
                mode_trace=mode_trace)


def heuristic_choice(env, i, allocation, fleet, rng):
    c, m = env.cfg, env.map
    if env.battery[i] < 0.35 * c["battery_cap"]:
        return ("charge", None)
    orders = env.open_orders()
    if allocation == "greedy":   # classic nearest-order dispatch with a shared claims board
        orders = [o for o in orders if o["id"] not in fleet.claims]
        if not orders:
            return ("wait", None)
        o = min(orders, key=lambda o: m.dist[env.pos[i], o["pickup"]])
        return ("serve", o["id"])
    if not orders:               # random: any open order, no coordination
        return ("wait", None)
    return ("serve", orders[int(rng.integers(len(orders)))]["id"])


def snapshot(env, fleet, mode):
    return dict(t=env.t, mode=mode, pos=env.pos.copy(), down=env.down.copy(),
                battery=env.battery.copy(), carrying=list(env.carrying),
                orders=[(o["pickup"], o["dropoff"], o["status"]) for o in env.orders.values()
                        if o["status"] in ("open", "carried")],
                targets=[(f["oid"] if isinstance(f, dict) and f["kind"] == "serve" else None)
                         for f in fleet.opt],
                delivered=env.stats["delivered"], phase=env.phase[min(env.t, len(env.phase) - 1)])


# =====================================================================================
# Training pipeline (bottom-up: L3 navigation -> L2 options per mode -> L1 strategy)
# =====================================================================================
STRATEGIES = [  # (label, allocation, mode_policy)
    ("Random dispatch", "random", "comp"),
    ("Greedy nearest (rule)", "greedy", "coop"),
    ("HRL - always cooperate", "hrl", "coop"),
    ("HRL - always compete", "hrl", "comp"),
    ("HRL - threshold rule switch", "hrl", "threshold"),
    ("HRL - learned switch (full HRL)", "hrl", "learned"),
]
METRICS = ["team_reward", "delivered", "ontime", "ontime_rate", "cancelled", "crashes",
           "energy_per_delivery", "wasted_trips", "races_lost", "mean_delivery_time",
           "fairness", "coop_share"]


def smooth(x, k=25):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([np.full(k - 1, np.nan), out])


def episodes_to_converge(curve, frac=0.95, k=50):
    """First episode where the k-episode moving average closes frac of the gap between its
    first window and its final window (a simple time-to-convergence measure)."""
    s = smooth(curve, k)
    valid = ~np.isnan(s)
    if valid.sum() < 2:
        return None
    first, final = s[valid][0], np.nanmean(s[-k:])
    goal = first + frac * (final - first)
    hits = np.flatnonzero((s >= goal) if final >= first else (s <= goal))
    return int(hits[0]) + 1 if len(hits) else None


def train_all(args):
    os.makedirs(MODELS, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = make_env()
    logs = {"nav": [], "options": [], "selector": [], "selector_val": []}
    t_start = time.time()

    print("Level 3: training goal-conditioned navigation controller ...")
    nav = NavController(env.map, gamma=CFG["gamma"])
    nav.train(args.nav_episodes, rng, CFG["wind_prob"], logs["nav"])

    pols = {COOP: OptionPolicy(COOP, seed=args.seed), COMP: OptionPolicy(COMP, seed=args.seed + 1)}
    for mode in (COOP, COMP):
        name = MODE_NAMES[mode]
        print(f"Level 2: training option policy in {name} mode ...")
        E = args.option_episodes
        for ep in range(E):
            eps = max(0.02, 0.3 * (1 - ep / (0.75 * E)))
            pols[mode].alpha = 0.01 if ep < 0.5 * E else 0.004
            r = run_episode(env, 1_000_000 * (mode + 1) + ep, nav, pols, "hrl",
                            "coop" if mode == COOP else "comp",
                            train_options=True, eps_opt=eps, rng=rng)
            logs["options"].append(dict(mode=name, episode=ep + 1, eps=round(eps, 4),
                                        **{k: r[k] for k in METRICS}))
            if (ep + 1) % max(1, E // 8) == 0:
                last = [x["team_reward"] for x in logs["options"] if x["mode"] == name][-50:]
                print(f"  [L2 {name}] ep {ep + 1:4d}  eps={eps:.2f}  team_reward(avg50)={np.mean(last):7.1f}")

    print("Level 1: training cooperate/compete strategy selector ...")
    sel = StrategySelector(alpha=0.1, gamma=CFG["gamma_high"])
    best_val, best_Q, best_ep = -np.inf, sel.Q.copy(), 0
    E = args.selector_episodes
    for ep in range(E):
        eps = max(0.05, 0.5 * (1 - ep / (0.7 * E)))
        r = run_episode(env, 5_000_000 + ep, nav, pols, "hrl", "learned", selector=sel,
                        train_selector=True, eps_sel=eps, rng=rng)
        logs["selector"].append(dict(episode=ep + 1, eps=round(eps, 4), **{k: r[k] for k in METRICS}))
        if (ep + 1) % max(1, E // 8) == 0:
            last = [x["team_reward"] for x in logs["selector"]][-50:]
            # checkpoint selection on validation shifts (seeds disjoint from the test set)
            val = np.mean([run_episode(env, 7_000_000 + v, nav, pols, "hrl", "learned", selector=sel)["team_reward"]
                           for v in range(args.val_episodes)])
            logs["selector_val"].append(dict(episode=ep + 1, val_team_reward=float(val)))
            if val > best_val:
                best_val, best_Q, best_ep = val, sel.Q.copy(), ep + 1
            print(f"  [L1 selector] ep {ep + 1:4d}  eps={eps:.2f}  team_reward(avg50)={np.mean(last):7.1f}"
                  f"  validation={val:7.1f}")
    sel.Q = best_Q
    print(f"  kept selector checkpoint from episode {best_ep} (validation team reward {best_val:.1f})")
    logs["selector_best_episode"] = best_ep

    np.save(os.path.join(MODELS, "nav_q.npy"), nav.Q)
    np.save(os.path.join(MODELS, "option_weights.npy"), np.stack([pols[COOP].w, pols[COMP].w]))
    np.save(os.path.join(MODELS, "selector_q.npy"), sel.Q)
    np.save(os.path.join(MODELS, "selector_visits.npy"), sel.visits)
    secs = time.time() - t_start
    print(f"Training finished in {secs:.0f}s")
    return env, nav, pols, sel, logs, secs


def load_models():
    env = make_env()
    nav = NavController(env.map, gamma=CFG["gamma"])
    nav.Q = np.load(os.path.join(MODELS, "nav_q.npy"))
    W = np.load(os.path.join(MODELS, "option_weights.npy"))
    pols = {COOP: OptionPolicy(COOP), COMP: OptionPolicy(COMP)}
    pols[COOP].w, pols[COMP].w = W[0], W[1]
    sel = StrategySelector(gamma=CFG["gamma_high"])
    sel.Q = np.load(os.path.join(MODELS, "selector_q.npy"))
    return env, nav, pols, sel


def evaluate(env, nav, pols, sel, n_eval, sweep_eps):
    print(f"Evaluating {len(STRATEGIES)} strategies on {n_eval} held-out shifts (same seeds for all) ...")
    raw = {}
    for label, alloc, mp in STRATEGIES:
        raw[label] = [run_episode(env, 9_000_000 + s, nav, pols, alloc, mp, selector=sel)
                      for s in range(n_eval)]
    summary = []
    for label, *_ in STRATEGIES:
        row = {"strategy": label}
        for k in METRICS:
            v = np.array([r[k] for r in raw[label]], dtype=float)
            row[k] = float(np.nanmean(v))
            row[k + "_ci95"] = float(1.96 * np.nanstd(v) / np.sqrt(len(v)))
        summary.append(row)
        print(f"  {label:<34} reward={row['team_reward']:7.1f}  delivered={row['delivered']:5.1f}  "
              f"on-time={row['ontime_rate']:.2f}  wasted={row['wasted_trips']:5.1f}  "
              f"crashes={row['crashes']:.2f}  coop_share={row['coop_share']:.2f}")

    print("Load sweep: cooperation vs competition at fixed demand levels ...")
    rates = [0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80]
    sweep = []
    for rate in rates:
        e2 = make_env(fixed_rate=rate)
        for label, alloc, mp in STRATEGIES[2:4] + STRATEGIES[5:]:
            rs = [run_episode(e2, 8_000_000 + s, nav, pols, alloc, mp, selector=sel)
                  for s in range(sweep_eps)]
            tr = np.array([r["team_reward"] for r in rs])
            sweep.append(dict(rate=rate, strategy=label, team_reward=float(tr.mean()),
                              ci95=float(1.96 * tr.std() / np.sqrt(len(tr))),
                              delivered=float(np.mean([r["delivered"] for r in rs])),
                              wasted_trips=float(np.mean([r["wasted_trips"] for r in rs])),
                              coop_share=float(np.mean([r["coop_share"] for r in rs]))))
        row = [x for x in sweep if x["rate"] == rate]
        print(f"  rate {rate:.2f}: " + "  ".join(
            f"{x['strategy'].split(' - ')[1]}={x['team_reward']:6.1f}" for x in row))
    return summary, sweep, raw


# =====================================================================================
# Charts (matplotlib, static PNGs for the deck)
# =====================================================================================
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
C_COOP, C_COMP, C_LEARN, C_BASE = "#2a78d6", "#eb6834", "#1baf7a", "#b5b4ae"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_charts(logs, summary, sweep, sel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(CHARTS, exist_ok=True)
    plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK2})

    # 1. Level-3 navigation learning curve
    nav = logs["nav"]
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=200)
    ax.plot([x["episode"] for x in nav], [100 * x["success_rate"] for x in nav], color=C_COOP, lw=2,
            marker="o", ms=4)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Training episodes (random start and goal, 10% wind gusts)")
    ax.set_ylabel("Sub-goals reached (%)")
    _style(ax)
    ax.set_title("Level 3: the navigation controller learns to reach any sub-goal",
                 loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, "l3_navigation_curve.png"))
    plt.close(fig)

    # 2. Level-2 option learning curves (both modes) + Level-1 selector
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    for name, col in (("cooperative", C_COOP), ("competitive", C_COMP)):
        y = [x["team_reward"] for x in logs["options"] if x["mode"] == name]
        xs = np.arange(1, len(y) + 1)
        ax.plot(xs, y, color=col, alpha=0.12, lw=0.8)
        s = smooth(y, 50)
        ax.plot(xs, s, color=col, lw=2, label=f"Level 2 options, {name} mode")
    y = [x["team_reward"] for x in logs["selector"]]
    off = len([x for x in logs["options"] if x["mode"] == "cooperative"])
    xs = off + np.arange(1, len(y) + 1)
    ax.plot(xs, y, color=C_LEARN, alpha=0.12, lw=0.8)
    s = smooth(y, 50)
    ax.plot(xs, s, color=C_LEARN, lw=2, label="Level 1 selector (options frozen)")
    ax.annotate("learned switch", (xs[-1], s[-1]), xytext=(4, 0), textcoords="offset points",
                color=INK2, fontsize=10, va="center")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Training episode (one 240-step shift each; line = 50-episode moving average)")
    ax.set_ylabel("Team reward per shift")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax.set_xlim(0, xs[-1] * 1.15)
    ax.set_title("Levels 2 and 1: cumulative team reward during training", loc="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, "training_curves.png"))
    plt.close(fig)

    # 3. Strategy comparison: team reward with 95% CI
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=200)
    labels = [r["strategy"] for r in summary]
    vals = [r["team_reward"] for r in summary]
    errs = [r["team_reward_ci95"] for r in summary]
    cols = [C_BASE, C_BASE, C_COOP, C_COMP, C_BASE, C_LEARN]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=cols, height=0.62, xerr=errs, ecolor=INK2, capsize=3)
    span = max(abs(min(vals)), abs(max(vals)))
    for yi, v, e in zip(y, vals, errs):
        ax.text(v + (e + 0.02 * span) * (1 if v >= 0 else -1), yi, f"{v:.0f}", va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=10)
    ax.set_yticks(y, labels)
    ax.axvline(0, color=MUTED, lw=0.8)
    lo = min(0, min(vals)) - 0.18 * span
    ax.set_xlim(lo, max(vals) + 0.18 * span)
    ax.set_xlabel("Mean team reward per shift (higher is better; whiskers = 95% CI)")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title("Held-out evaluation: team reward by strategy", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, "strategy_comparison.png"))
    plt.close(fig)

    # 4. Load sweep: cooperation vs competition crossover
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    for label, col, short in (("HRL - always cooperate", C_COOP, "cooperate"),
                              ("HRL - always compete", C_COMP, "compete"),
                              ("HRL - learned switch (full HRL)", C_LEARN, "learned switch")):
        pts = [x for x in sweep if x["strategy"] == label]
        xr = [p["rate"] for p in pts]
        yr = [p["team_reward"] for p in pts]
        ax.plot(xr, yr, color=col, lw=2, marker="o", ms=5, label=short)
    ax.set_xlabel("Order arrival rate (new orders per step, constant for the whole shift)")
    ax.set_ylabel("Team reward per shift")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    _style(ax)
    ax.set_title("Cooperation wins when orders are scarce, competition when they pile up",
                 loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, "load_sweep.png"))
    plt.close(fig)

    # 5. Learned high-level policy table (slice: fleet battery >= 50%, the common case)
    fig, ax = plt.subplots(figsize=(5.4, 3.0), dpi=200)
    b = 1
    adv = sel.Q[:, :, b, COOP] - sel.Q[:, :, b, COMP]
    vis = sel.visits[:, :, b].sum(-1)
    for li in range(adv.shape[0]):
        for ai in range(adv.shape[1]):
            seen = vis[li, ai] >= 20
            coop = adv[li, ai] >= 0
            col = (C_COOP if coop else C_COMP) if seen else "#f1f0ec"
            ax.add_patch(plt.Rectangle((li - 0.48, ai - 0.46), 0.96, 0.92, color=col))
            ax.text(li, ai, ("COOP" if coop else "COMP") if seen else "rare state",
                    ha="center", va="center", fontsize=10 if seen else 8,
                    color="white" if seen else MUTED, fontweight="bold" if seen else "normal")
    ax.set_xlim(-0.5, adv.shape[0] - 0.5)
    ax.set_ylim(-0.5, adv.shape[1] - 0.5)
    ax.set_xticks(range(adv.shape[0]), StrategySelector.LOAD_LABELS)
    ax.set_yticks(range(adv.shape[1]), StrategySelector.ARR_LABELS)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.set_xlabel("Open orders on the board (backlog)")
    ax.set_ylabel("New orders, last 20 steps")
    ax.set_title("Level 1 learned policy (fleet battery >= 50%)", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, "selector_policy.png"))
    plt.close(fig)


def render_frames(frames, path, gmap, every=1):
    """Animated GIF of one shift (used for the video demo) plus a still frame for the deck."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig, ax = plt.subplots(figsize=(5.6, 6.2), dpi=90)
    dcols = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]

    def draw(k):
        f = frames[k * every]
        ax.clear()
        ax.set_xlim(-0.5, gmap.w - 0.5)
        ax.set_ylim(gmap.h - 0.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for r in range(gmap.h):
            for c in range(gmap.w):
                if not gmap.free[r, c]:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#c9c8c2"))
        for p in gmap.pads:
            r, c = gmap.cells[p]
            ax.add_patch(plt.Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False, ec=INK2, lw=1.5))
            ax.text(c, r + 0.36, "pad", ha="center", fontsize=6, color=INK2)
        for pu, do, st in f["orders"]:
            if st == "open":
                r, c = gmap.cells[pu]
                ax.plot(c, r, marker="s", ms=8, color="#eda100", mec="white")
        for i, cell in enumerate(f["pos"]):
            if f["down"][i] > 0:
                continue
            r, c = gmap.cells[cell]
            ax.plot(c, r, marker="o", ms=15, color=dcols[i], mec="white", mew=1.5)
            ax.text(c, r, "P" if f["carrying"][i] is not None else str(i), ha="center", va="center",
                    color="white", fontsize=8, fontweight="bold")
        ax.set_title(f"t={f['t']:3d}   demand: {f['phase']:<6}   team mode: {MODE_NAMES[f['mode']].upper()}\n"
                     f"delivered: {f['delivered']}   battery: {np.round(f['battery']).astype(int).tolist()}",
                     fontsize=9, loc="left", color=INK)

    n = len(frames) // every
    anim = FuncAnimation(fig, draw, frames=n)
    anim.save(path, writer=PillowWriter(fps=6))
    draw(min(n - 1, 45))
    fig.savefig(path.replace(".gif", "_frame.png"), dpi=150)
    plt.close(fig)


# =====================================================================================
# Main
# =====================================================================================
def write_logs(logs):
    for name, rows in logs.items():
        if not isinstance(rows, list) or not rows:
            continue
        with open(os.path.join(OUT, f"training_log_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def demo(delay=0.12):
    env, nav, pols, sel = load_models()
    frames = []
    r = run_episode(env, 424242, nav, pols, "hrl", "learned", selector=sel, frames=frames)
    print("Legend: 0-3 idle drones, A-D drones carrying a parcel, o order waiting, + charging pad")
    for f in frames:
        g = [list(row.replace("P", "+")) for row in LAYOUT]
        for pu, _, st in f["orders"]:
            if st == "open":
                rr, cc = env.map.cells[pu]
                g[rr][cc] = "o"
        for i, cell in enumerate(f["pos"]):
            if f["down"][i] == 0:
                rr, cc = env.map.cells[cell]
                g[rr][cc] = str(i) if f["carrying"][i] is None else "ABCD"[i]
        print("\033[2J\033[H" + "\n".join(" ".join(row) for row in g))
        print(f"t={f['t']:3d}  demand={f['phase']:<6}  team mode={MODE_NAMES[f['mode']].upper():<11} "
              f"delivered={f['delivered']:3d}  battery={np.round(f['battery']).astype(int).tolist()}")
        time.sleep(delay)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "mode_trace"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny run to check everything works")
    ap.add_argument("--demo", action="store_true", help="watch one shift with the trained models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nav-episodes", type=int, default=4000)
    ap.add_argument("--option-episodes", type=int, default=1000)
    ap.add_argument("--selector-episodes", type=int, default=1600)
    ap.add_argument("--eval-episodes", type=int, default=150)
    ap.add_argument("--sweep-episodes", type=int, default=40)
    ap.add_argument("--val-episodes", type=int, default=40, help="validation shifts per selector checkpoint")
    args = ap.parse_args()
    if args.demo:
        return demo()
    if args.quick:
        args.nav_episodes, args.option_episodes, args.selector_episodes = 500, 40, 40
        args.eval_episodes, args.sweep_episodes, args.val_episodes = 5, 3, 3
    os.makedirs(OUT, exist_ok=True)

    env, nav, pols, sel, logs, train_secs = train_all(args)
    write_logs(logs)
    summary, sweep, _ = evaluate(env, nav, pols, sel, args.eval_episodes, args.sweep_episodes)

    conv = {name: episodes_to_converge([x["team_reward"] for x in logs["options"] if x["mode"] == name])
            for name in ("cooperative", "competitive")}
    conv["selector"] = episodes_to_converge([x["team_reward"] for x in logs["selector"]])
    nav_conv = next((x["episode"] for x in logs["nav"] if x["success_rate"] >= 0.95), None)
    L, A, B = StrategySelector.LOAD_LABELS, StrategySelector.ARR_LABELS, StrategySelector.BATT_LABELS
    policy_table = [dict(open_orders=L[l], recent_arrivals=A[a], mean_battery=B[b],
                         q_coop=float(sel.Q[l, a, b, COOP]), q_comp=float(sel.Q[l, a, b, COMP]),
                         visits=int(sel.visits[l, a, b].sum()),
                         choice=MODE_NAMES[COOP if sel.Q[l, a, b, COOP] >= sel.Q[l, a, b, COMP] else COMP])
                    for l in range(len(L)) for a in range(len(A)) for b in range(len(B))]
    results = dict(config=CFG, layout=LAYOUT, args=vars(args), training_seconds=round(train_secs, 1),
                   nav_final=logs["nav"][-1], selector_best_episode=logs["selector_best_episode"],
                   selector_validation=logs["selector_val"], nav_episodes_to_95pct=nav_conv,
                   episodes_to_converge_95pct=conv,
                   option_weights={MODE_NAMES[m]: pols[m].w.round(4).tolist() for m in (COOP, COMP)},
                   selector_policy=policy_table, summary=summary, load_sweep=sweep)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    make_charts(logs, summary, sweep, sel)
    frames = []
    run_episode(env, 424242, nav, pols, "hrl", "learned", selector=sel, frames=frames)
    render_frames(frames, os.path.join(CHARTS, "demo_episode.gif"), env.map, every=2)
    print(f"Done. Results in {OUT}")


if __name__ == "__main__":
    main()
