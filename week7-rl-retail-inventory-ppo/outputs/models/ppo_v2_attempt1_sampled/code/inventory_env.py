"""Week 7 - multi-store retail inventory environment (implements the Week 6 plan).

Business problem
----------------
A six-store chain reorders one product line every week from two suppliers:
  * National supplier A: 2-week lead time, 88% on time, no premium, limited DC capacity (1,100 units/week).
  * Regional supplier B: 1-week lead time, 95% on time, +$0.60/unit.
Demand is seasonal, has a holiday peak and random multi-week shocks. Unmet demand is lost.

Pieces in this file
-------------------
  WorldParams        one parameter set = one world (TRUE world for testing, CALIBRATED world for training)
  draw_episodes      draws E whole years up-front (common random numbers across policies)
  InventorySim       vectorised simulator: E worlds x n stores, one step = one week
  build_obs          the 17-feature per-store state (shared by the simulator and the SageMaker endpoint)
  legacy / base-stock baselines, evaluate()
  InventoryEnv       a standard Gymnasium wrapper (reset/step, Box spaces) around one world

States, actions, rewards (per store, one shared policy for all stores)
  state  : weeks of cover (on hand + on order), on hand, pipeline by supplier, sales trend, recent stockouts,
           supplier lateness, DC rationing, season now / ahead, week of year, store size, small-store flag,
           running fill vs the 97% floor
  action : a = (a0, a1) in [-1, 1]^2
           a0 -> residual delta = 0.5 * a0 on the tuned base-stock target  (target = cover* x (1 + delta) x forecast)
           a1 -> share of the order sent to supplier B = clip(a1, 0, 1)
           a = (0, 0) is exactly the tuned base-stock policy: the agent starts from the benchmark.
  reward : -(holding + lost-sales + ordering + overflow + supplier-premium cost), plus the fairness terms
           (small-store stockout weight, Lagrangian fill floor and supplier-B floor) added in ppo.py.
"""
import json

import numpy as np

WEEKS = 52
PAD = 8                      # pipeline slots beyond week 52 (late deliveries)
STORES = [  # name, mean weekly units, shelf capacity (units), small/rural flag
    ("Downtown flagship", 220, 1400, 0),
    ("Suburban mall", 160, 1000, 0),
    ("Airport kiosk", 90, 500, 0),
    ("College town", 120, 800, 0),
    ("Rural store A", 45, 320, 1),
    ("Rural store B", 35, 260, 1),
]
N_STORES = len(STORES)
TRUE = dict(
    season_amp=0.30, season_phase=8, holiday_weeks=(46, 47, 48, 49, 50), holiday_mult=1.55,
    nb_k=12.0, shock_prob=0.025, shock_len=(4, 9), shock_mult=(0.6, 1.6),
    ontimeA=0.88, ontimeB=0.95, dc_capacity_A=1100,
)
LEAD = (2, 1)
DELAY_MAX = (2, 1)
PREMIUM = (0.0, 0.6)
COST = dict(price=25.0, unit=10.0, hold=0.25, short=20.0, order_fixed=40.0, over=3.0)
FILL_FLOOR = 0.97            # per-store fill-rate floor (fairness constraint)
B_FLOOR = 0.15               # minimum share of volume to the small regional supplier
MAX_DELTA = 0.5              # residual range on the base-stock target
MU_REF = float(np.mean([s[1] for s in STORES]))
OBS_NAMES = ["cover", "on_hand", "pipe_A", "pipe_B", "trend", "stockout_recent", "late_A", "late_B",
             "dc_rationing", "season_now", "season_ahead", "week_sin", "week_cos", "week_frac",
             "log_size", "small_store", "fill_gap"]
OBS_DIM = len(OBS_NAMES)


def seasonal_index(amp=TRUE["season_amp"], phase=TRUE["season_phase"], hol=TRUE["holiday_weeks"],
                   mult=TRUE["holiday_mult"]):
    t = np.arange(WEEKS)
    s = 1 + amp * np.sin(2 * np.pi * (t - phase) / WEEKS)
    s[list(hol)] *= mult
    return s


class WorldParams:
    def __init__(self, mu, season, nb_k, shock_prob, ontimeA, ontimeB, dc_cap):
        self.mu = np.asarray(mu, float)
        self.season = np.asarray(season, float)
        self.nb_k, self.shock_prob = float(nb_k), float(shock_prob)
        self.ontime = (float(ontimeA), float(ontimeB))
        self.dc_cap = float(dc_cap)

    def to_dict(self):
        return dict(mu=self.mu.tolist(), season=self.season.tolist(), nb_k=self.nb_k, shock_prob=self.shock_prob,
                    ontimeA=self.ontime[0], ontimeB=self.ontime[1], dc_cap=self.dc_cap)

    @classmethod
    def from_dict(cls, d):
        return cls(d["mu"], d["season"], d["nb_k"], d["shock_prob"], d["ontimeA"], d["ontimeB"], d["dc_cap"])

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f)["world"])


def true_params():
    return WorldParams([s[1] for s in STORES], seasonal_index(), TRUE["nb_k"], TRUE["shock_prob"],
                       TRUE["ontimeA"], TRUE["ontimeB"], TRUE["dc_capacity_A"])


# ----------------------------------------------------------------------------- episodes
def draw_episodes(p, rng, E, stress=False, randomize=False):
    """Draw E whole years of demand and supplier behaviour up-front.

    stress    : the Week 6 stress test - +60% demand weeks 18-29, supplier A only 40% on time weeks 20-31.
    randomize : domain randomisation for training - store means +-15%, noisier/calmer demand, shock rate,
                supplier reliability, and random surge / supplier-disruption windows at random times.
    """
    n = len(p.mu)
    mu = np.broadcast_to(p.mu, (E, n)).copy()
    k = np.full(E, p.nb_k)
    sp = np.full(E, p.shock_prob)
    onA_p = np.full((E, WEEKS), p.ontime[0])
    onB_p = np.full((E, WEEKS), p.ontime[1])
    mult = np.ones((E, WEEKS, n))
    if randomize:
        mu *= rng.uniform(0.85, 1.15, (E, n))
        k *= rng.uniform(0.6, 1.4, E)
        sp = rng.uniform(0.01, 0.06, E)
        onA_p[:] = rng.uniform(0.70, 0.97, E)[:, None]
        onB_p[:] = rng.uniform(0.85, 0.99, E)[:, None]
        surge = rng.random(E) < 0.35
        s0, L, m = rng.integers(0, 44, E), rng.integers(6, 15, E), rng.uniform(1.2, 1.8, E)
        disr = rng.random(E) < 0.35
        d0, dL, dq = rng.integers(0, 44, E), rng.integers(6, 15, E), rng.uniform(0.2, 0.6, E)
        for e in range(E):
            if surge[e]:
                mult[e, s0[e]:s0[e] + L[e]] *= m[e]
            if disr[e]:
                onA_p[e, d0[e]:d0[e] + dL[e]] = dq[e]
    # random shocks: a shock hits ~60% of stores for 4-8 weeks with a x0.6 - x1.6 multiplier
    left = np.zeros(E, int)
    cur = np.ones((E, n))
    for t in range(WEEKS):
        u = rng.random(E)
        Ls = rng.integers(*TRUE["shock_len"], E)
        ms = rng.uniform(*TRUE["shock_mult"], E)
        hit = rng.random((E, n)) < 0.6
        new = (left == 0) & (u < sp)
        cur = np.where(new[:, None], np.where(hit, ms[:, None], 1.0), cur)
        left = np.where(new, Ls, left)
        mult[:, t] *= np.where(left[:, None] > 0, cur, 1.0)
        left = np.maximum(left - 1, 0)
    if stress:
        mult[:, 18:30] *= 1.6
        onA_p[:, 20:32] = 0.40
    lam = mu[:, None, :] * p.season[None, :, None] * mult
    kk = k[:, None, None]
    demand = rng.negative_binomial(kk, kk / (kk + lam)).astype(float)
    onA = rng.random((E, WEEKS, n)) < onA_p[:, :, None]
    onB = rng.random((E, WEEKS, n)) < onB_p[:, :, None]
    delA = rng.integers(1, DELAY_MAX[0] + 1, (E, WEEKS, n))
    delB = rng.integers(1, DELAY_MAX[1] + 1, (E, WEEKS, n))
    start = (mu * rng.uniform(1.5, 3.0, (E, n))).round()
    return dict(demand=demand, on=(onA, onB), delay=(delA, delB), start=start, dc_cap=p.dc_cap)


# ----------------------------------------------------------------------------- observation
def build_obs(t, inv, onA, onB, f, fc_now, mu_fc, recent_sales, recent_fc, stockout_recent, lateA, lateB,
              ration, cum_sold, cum_dem):
    """17 per-store features, scaled to roughly [-1, 2]. All array args broadcast to (..., n)."""
    f = np.maximum(f, 1.0)
    ip = inv + onA + onB
    shape = np.broadcast(inv, f).shape
    n = shape[-1]
    small = np.broadcast_to(np.array([s[3] for s in STORES][:n], float), shape)
    fill = np.where(cum_dem > 0, cum_sold / np.maximum(cum_dem, 1), 1.0)
    feats = [
        ip / f / 5.0,
        inv / f / 5.0,
        onA / f / 5.0,
        onB / f / 5.0,
        np.clip(recent_sales / np.maximum(recent_fc, 1) - 1.0, -1, 1.5),
        stockout_recent,
        lateA,
        lateB,
        1.0 - ration,
        fc_now / mu_fc - 1.0,
        f / np.maximum(fc_now, 1) - 1.0,
        np.full(shape, np.sin(2 * np.pi * t / WEEKS)),
        np.full(shape, np.cos(2 * np.pi * t / WEEKS)),
        np.full(shape, t / WEEKS),
        np.log(mu_fc / MU_REF),
        small,
        np.clip((fill - FILL_FLOOR) * 10, -2, 0.5),
    ]
    return np.stack([np.broadcast_to(x, shape) for x in feats], -1).astype(np.float32)


# ----------------------------------------------------------------------------- simulator
class InventorySim:
    """Vectorised over E worlds x n stores. Policies give an order-up-to TARGET (units) and a B share."""

    def __init__(self, fc_params, episodes):
        self.ep = episodes
        self.E, _, self.n = episodes["demand"].shape
        self.cap = np.array([s[2] for s in STORES], float)[: self.n]
        # the business's forecast always comes from the CALIBRATED parameters (never the true world)
        self.mu_fc = np.asarray(fc_params.mu, float)
        self.fc = self.mu_fc[None, :] * np.asarray(fc_params.season)[:, None]          # (W, n)
        self.fc_ext = np.vstack([self.fc, self.fc[:4]])                                  # wrap into next year
        self.dc_cap = episodes["dc_cap"]

    def reset(self):
        E, n = self.E, self.n
        self.t = 0
        self.inv = self.ep["start"].copy()
        self.pipe = np.zeros((E, WEEKS + PAD, n, 2))
        self.lateA = np.zeros((E, n))
        self.lateB = np.zeros((E, n))
        self.ration = np.ones((E, 1))
        self.sales = np.zeros((E, WEEKS, n))
        self.lost_hist = np.zeros((E, WEEKS, n))
        self.cum_sold = np.zeros((E, n))
        self.cum_dem = np.zeros((E, n))
        self._receive()
        return self.obs()

    def _receive(self):
        self.inv += self.pipe[:, self.t].sum(-1)

    def context(self):
        t = self.t
        f = self.fc_ext[t:t + 3].mean(0)                                   # next-3-week forecast (n,)
        onA = self.pipe[:, t + 1:, :, 0].sum(1)
        onB = self.pipe[:, t + 1:, :, 1].sum(1)
        lo = max(0, t - 4)
        if t > 0:
            recent = self.sales[:, lo:t].mean(1)
            rfc = self.fc[lo:t].mean(0)
            so = (self.lost_hist[:, lo:t] > 0).mean(1)
        else:
            recent, rfc, so = np.broadcast_to(self.fc[0], (self.E, self.n)), self.fc[0], np.zeros((self.E, self.n))
        return dict(t=t, inv=self.inv, onA=onA, onB=onB, ip=self.inv + onA + onB, f=f, fc_now=self.fc[t],
                    mu_fc=self.mu_fc, recent_sales=recent, recent_fc=rfc, stockout_recent=so)

    def obs(self):
        c = self.context()
        self.ctx = c
        return build_obs(c["t"], c["inv"], c["onA"], c["onB"], c["f"], c["fc_now"], c["mu_fc"], c["recent_sales"],
                         c["recent_fc"], c["stockout_recent"], self.lateA, self.lateB, self.ration,
                         self.cum_sold, self.cum_dem)

    def step(self, target, b_share):
        """target: order-up-to level in units (E, n); b_share in [0, 1] (E, n)."""
        t, E, n = self.t, self.E, self.n
        ip = self.ctx["ip"]
        qty = np.maximum(0.0, np.round(target - ip))
        qB = np.round(qty * np.clip(b_share, 0, 1))
        qA = qty - qB
        totA = qA.sum(1, keepdims=True)
        ratio = np.where(totA > self.dc_cap, self.dc_cap / np.maximum(totA, 1), 1.0)
        qA = np.floor(qA * ratio)
        self.ration = ratio
        ei = np.arange(E)[:, None].repeat(n, 1)
        ni = np.arange(n)[None, :].repeat(E, 0)
        for j, q in ((0, qA), (1, qB)):
            on = self.ep["on"][j][:, t]
            arr = np.minimum(t + LEAD[j] + np.where(on, 0, self.ep["delay"][j][:, t]), WEEKS + PAD - 1)
            np.add.at(self.pipe, (ei, arr, ni, j), q)
            late = (~on).astype(float)
            if j == 0:
                self.lateA = np.where(q > 0, 0.8 * self.lateA + 0.2 * late, self.lateA)
            else:
                self.lateB = np.where(q > 0, 0.8 * self.lateB + 0.2 * late, self.lateB)
        d = self.ep["demand"][:, t]
        sold = np.minimum(self.inv, d)
        lost = d - sold
        self.inv = self.inv - sold
        over = np.maximum(0.0, self.inv - self.cap)
        self.inv = np.minimum(self.inv, self.cap)
        self.sales[:, t], self.lost_hist[:, t] = sold, lost
        self.cum_sold += sold
        self.cum_dem += d
        comp = dict(hold=COST["hold"] * self.inv, short=COST["short"] * lost,
                    order=COST["order_fixed"] * ((qA > 0).astype(float) + (qB > 0)),
                    over=COST["over"] * over, premium=PREMIUM[1] * qB)
        cost = sum(comp.values())
        out = dict(cost=cost, comp=comp, sold=sold, demand=d, lost=lost, qA=qA, qB=qB, inv=self.inv.copy())
        self.t += 1
        done = self.t >= WEEKS
        if not done:
            self._receive()
        return out, done


# ----------------------------------------------------------------------------- policies (target, b_share)
def legacy_policy(ctx, s_weeks=2.5, S_weeks=4.5):
    """Today's rule: static min/max on AVERAGE demand, supplier A only, no seasonality."""
    need = ctx["ip"] < s_weeks * ctx["mu_fc"]
    target = np.where(need, S_weeks * ctx["mu_fc"], 0.0)
    return target, np.zeros_like(target)


def base_stock_policy(cover, b_share=0.0):
    def pol(ctx):
        target = cover * np.broadcast_to(ctx["f"], ctx["ip"].shape)
        return target, np.full(ctx["ip"].shape, b_share)
    return pol


def residual_to_order(a, ctx, base_cover):
    """PPO action -> (target units, B share). a = (0, 0) reproduces tuned base-stock exactly."""
    a = np.asarray(a, float)
    delta = MAX_DELTA * np.clip(a[..., 0], -1, 1)
    target = base_cover * (1.0 + delta) * np.broadcast_to(ctx["f"], ctx["ip"].shape)
    return target, np.clip(a[..., 1], 0.0, 1.0), delta


# ----------------------------------------------------------------------------- evaluation
def run_policy(p_world, p_fc, policy, seed, E, stress=False, randomize=False, trace=False):
    rng = np.random.default_rng(seed)
    ep = draw_episodes(p_world, rng, E, stress=stress, randomize=randomize)
    sim = InventorySim(p_fc, ep)
    obs = sim.reset()
    acc = dict(cost=np.zeros((E, sim.n)), sold=np.zeros((E, sim.n)), dem=np.zeros((E, sim.n)),
               qA=np.zeros(E), qB=np.zeros(E), so_weeks=np.zeros((E, sim.n)), inv=np.zeros((E, sim.n)),
               comp={k: np.zeros(E) for k in ("hold", "short", "order", "over", "premium")})
    tr = dict(delta=[], b=[], cover=[], lost=[], demand=[]) if trace else None
    done = False
    while not done:
        target, b, delta = policy(obs, sim.ctx)
        if trace:
            tr["delta"].append(np.asarray(delta).mean(0) if np.ndim(delta) else np.zeros(sim.n))
            tr["b"].append(np.asarray(b).mean(0))
            tr["cover"].append((target / np.maximum(sim.ctx["f"], 1)).mean(0))
        out, done = sim.step(target, b)
        acc["cost"] += out["cost"]
        acc["sold"] += out["sold"]
        acc["dem"] += out["demand"]
        acc["qA"] += out["qA"].sum(1)
        acc["qB"] += out["qB"].sum(1)
        acc["so_weeks"] += out["lost"] > 0
        acc["inv"] += out["inv"]
        for k in acc["comp"]:
            acc["comp"][k] += out["comp"][k].sum(1)
        if trace:
            tr["lost"].append(out["lost"].sum(0) / E)
            tr["demand"].append(out["demand"].sum(0) / E)
        if not done:
            obs = sim.obs()
    return acc, tr


def summarise(acc, label):
    tc = acc["cost"].sum(1)
    fill_e = acc["sold"] / np.maximum(acc["dem"], 1)          # (E, n)
    fill_store = fill_e.mean(0)
    chain_fill = acc["sold"].sum(1) / np.maximum(acc["dem"].sum(1), 1)
    small = np.array([s[3] for s in STORES], bool)
    E = len(tc)
    return dict(
        policy=label,
        total_cost=float(tc.mean()), total_cost_ci95=float(1.96 * tc.std(ddof=1) / np.sqrt(E)) if E > 1 else 0.0,
        fill_rate=float(chain_fill.mean()), fill_by_store=fill_store.round(4).tolist(),
        worst_store_fill=float(fill_store.min()),
        fill_gap_large_vs_small=float(fill_store[~small].mean() - fill_store[small].mean()),
        years_below_floor_share=float((fill_e < FILL_FLOOR).mean()),
        stockout_week_share=float((acc["so_weeks"] / WEEKS).mean()),
        supplierB_share=float((acc["qB"] / np.maximum(acc["qA"] + acc["qB"], 1)).mean()),
        avg_inventory_units=float((acc["inv"] / WEEKS).sum(1).mean()),
        lost_sales_units=float((acc["dem"] - acc["sold"]).sum(1).mean()),
        cost_components={k: float(v.mean()) for k, v in acc["comp"].items()},
        cost_per_year=tc.round(1).tolist(),
    )


def evaluate(p_world, p_fc, policy, label, seed=10_000, E=200, stress=False):
    """Common random numbers: the same seed gives every policy the identical E years."""
    acc, _ = run_policy(p_world, p_fc, policy, seed, E, stress=stress)
    return summarise(acc, label)


def heuristic(fn):
    """Wrap a (ctx)->(target, b) rule into the (obs, ctx)->(target, b, delta) interface."""
    def pol(obs, ctx):
        target, b = fn(ctx)
        return target, b, 0.0
    return pol


def tune_base_stock(p_cal, covers=np.arange(3.0, 7.01, 0.25), b_share=0.0, seed=30_000, E=150):
    """Grid-search the order-up-to cover in the CALIBRATED simulator (same data the RL agent gets)."""
    rows = [(evaluate(p_cal, p_cal, heuristic(base_stock_policy(c, b_share)), "", seed=seed, E=E)["total_cost"],
             float(c)) for c in covers]
    return min(rows)[1], [dict(cover=c, cost=v) for v, c in rows]


# ----------------------------------------------------------------------------- Gymnasium wrapper
try:
    import gymnasium as gym
    from gymnasium import spaces

    class InventoryEnv(gym.Env):
        """One world, all six stores. obs (6, 17), action (6, 2) in [-1, 1], reward = -chain cost / 1000."""
        metadata = {"render_modes": []}

        def __init__(self, world=None, forecast=None, base_cover=5.0, stress=False, randomize=False):
            super().__init__()
            self.world = world or true_params()
            self.forecast = forecast or self.world
            self.base_cover, self.stress, self.randomize = base_cover, stress, randomize
            self.observation_space = spaces.Box(-5.0, 10.0, (N_STORES, OBS_DIM), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (N_STORES, 2), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            ep = draw_episodes(self.world, self.np_random, 1, stress=self.stress, randomize=self.randomize)
            self.sim = InventorySim(self.forecast, ep)
            return np.clip(self.sim.reset()[0], -5, 10), {}

        def step(self, action):
            target, b, delta = residual_to_order(np.asarray(action)[None], self.sim.ctx, self.base_cover)
            out, done = self.sim.step(target, b)
            obs = np.zeros((N_STORES, OBS_DIM), np.float32) if done else np.clip(self.sim.obs()[0], -5, 10)
            info = dict(cost=float(out["cost"].sum()), lost=out["lost"][0].tolist(),
                        order_A=out["qA"][0].tolist(), order_B=out["qB"][0].tolist())
            return obs, float(-out["cost"].sum() / 1000.0), done, False, info
except ImportError:  # gymnasium is optional: training only needs NumPy + PyTorch
    InventoryEnv = None
