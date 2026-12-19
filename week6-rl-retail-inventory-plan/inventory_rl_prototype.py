"""Week 6 - RL for multi-store retail inventory: feasibility prototype.

Week 6 is a PLAN. This script backs the plan with numbers:
  1. Generates 2 years of synthetic POS + supplier history for a 6-store chain ("the true world").
  2. Calibrates a simulator from that history (seasonal index, store means, demand dispersion,
     supplier on-time rates) - the same "historical data -> simulator" step Week 7 will use.
  3. Trains a shared tabular Q-learning policy (one Q-table for all stores, normalised by weeks of
     cover) in the calibrated simulator, with and without fairness terms.
  4. Tests every policy against two baselines in the TRUE world (common random numbers) under
     normal conditions and a stress scenario (demand surge + supplier disruption).

Only NumPy + Matplotlib are needed.  python inventory_rl_prototype.py  (~1-2 min)
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")

# ----------------------------------------------------------------------------- the "true world"
STORES = [  # name, mean weekly units, shelf capacity (units), rural/small flag
    ("Downtown flagship", 220, 1400, 0),
    ("Suburban mall", 160, 1000, 0),
    ("Airport kiosk", 90, 500, 0),
    ("College town", 120, 800, 0),
    ("Rural store A", 45, 320, 1),
    ("Rural store B", 35, 260, 1),
]
TRUE = dict(
    season_amp=0.30, season_phase=8, holiday_weeks=(46, 47, 48, 49, 50), holiday_mult=1.55,
    nb_k=12.0,                       # negative-binomial shape: smaller = noisier demand
    shock_prob=0.025, shock_len=(4, 9), shock_mult=(0.6, 1.6),
    supA=dict(name="National supplier (A)", lead=2, ontime=0.88, delay_max=2, unit_premium=0.0),
    supB=dict(name="Regional small supplier (B)", lead=1, ontime=0.95, delay_max=1, unit_premium=0.6),
    dc_capacity_A=1100,               # supplier A ships at most this many units/week chain-wide
)
COST = dict(price=25.0, unit=10.0, hold=0.25, short=20.0, order_fixed=40.0, over=3.0)
WEEKS = 52
COVER_LEVELS = np.array([0.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0])  # order-up-to, in weeks of forecast
N_COVER, N_SUP = len(COVER_LEVELS), 2
N_ACTIONS = N_COVER * N_SUP


def seasonal_index(amp, phase, hol_weeks, hol_mult):
    t = np.arange(WEEKS)
    s = 1 + amp * np.sin(2 * np.pi * (t - phase) / WEEKS)
    s[list(hol_weeks)] *= hol_mult
    return s


class World:
    """One parameter set = one world. TRUE world for testing, CALIBRATED world for training."""

    def __init__(self, mu, season, nb_k, shock_prob, ontimeA, ontimeB, dc_cap, stress=False):
        self.mu, self.season, self.nb_k = np.asarray(mu, float), season, nb_k
        self.shock_prob, self.ontime = shock_prob, (ontimeA, ontimeB)
        self.lead = (TRUE["supA"]["lead"], TRUE["supB"]["lead"])
        self.delay_max = (TRUE["supA"]["delay_max"], TRUE["supB"]["delay_max"])
        self.premium = (TRUE["supA"]["unit_premium"], TRUE["supB"]["unit_premium"])
        self.dc_cap = dc_cap
        self.cap = np.array([s[2] for s in STORES], float)
        self.stress = stress
        self.n = len(mu)

    # --- demand path for a whole episode (drawn up-front => common random numbers across policies)
    def draw_episode(self, rng):
        n = self.n
        mult = np.ones((WEEKS, n))
        t = 0
        while t < WEEKS:
            if rng.random() < self.shock_prob:
                L = rng.integers(*TRUE["shock_len"])
                m = rng.uniform(*TRUE["shock_mult"])
                stores = rng.random(n) < 0.6
                mult[t:t + L, stores] *= m
                t += L
            t += 1
        if self.stress:  # unexpected surge weeks 18-29 (+60%) chain-wide
            mult[18:30] *= 1.6
        lam = self.mu[None, :] * self.season[:, None] * mult
        k = self.nb_k
        demand = rng.negative_binomial(k, k / (k + lam))
        onA = rng.random((WEEKS, n)) < self.ontime[0]
        onB = rng.random((WEEKS, n)) < self.ontime[1]
        if self.stress:  # supplier A disruption weeks 20-31: on-time drops to 40%
            onA[20:32] = rng.random((12, n)) < 0.40
        delA = rng.integers(1, self.delay_max[0] + 1, (WEEKS, n))
        delB = rng.integers(1, self.delay_max[1] + 1, (WEEKS, n))
        start = (self.mu * rng.uniform(1.5, 3.0, n)).round()
        return dict(demand=demand, on=(onA, onB), delay=(delA, delB), start=start)


def true_world(stress=False):
    s = seasonal_index(TRUE["season_amp"], TRUE["season_phase"], TRUE["holiday_weeks"], TRUE["holiday_mult"])
    return World([x[1] for x in STORES], s, TRUE["nb_k"], TRUE["shock_prob"], TRUE["supA"]["ontime"],
                 TRUE["supB"]["ontime"], TRUE["dc_capacity_A"], stress)


# ----------------------------------------------------------------------------- historical data + calibration
def make_history(rng, years=2):
    """Legacy policy history: weekly sales (censored by stockouts!) and supplier deliveries."""
    w = true_world()
    rows = []
    for y in range(years):
        ep = w.draw_episode(rng)
        res = simulate(w, ep, LegacyPolicy(w), rng=None, log=True)
        for t in range(WEEKS):
            for i in range(w.n):
                rows.append(dict(year=y, week=t, store=i, sales=int(res["sales"][t, i]),
                                 demand_true=int(ep["demand"][t, i]),
                                 stockout=int(res["lost"][t, i] > 0)))
    return rows, res["deliveries"]


def calibrate(rows, deliveries):
    """Fit store means, a seasonal index and the NB shape from SALES (not true demand: in real life
    stockouts hide demand). Weeks with a stockout are dropped = simple uncensoring."""
    n = len(STORES)
    sales = np.zeros((2, WEEKS, n))
    so = np.zeros((2, WEEKS, n), bool)
    for r in rows:
        sales[r["year"], r["week"], r["store"]] = r["sales"]
        so[r["year"], r["week"], r["store"]] = r["stockout"]
    clean = np.where(so, np.nan, sales)
    mu = np.nanmean(clean, axis=(0, 1))
    ratio = clean / mu[None, None, :]
    raw_idx = np.nanmean(ratio, axis=(0, 2))
    raw_idx = np.where(np.isnan(raw_idx), 1.0, raw_idx)
    # smooth with a 3-week window (circular) but keep the holiday spike
    sm = np.convolve(np.r_[raw_idx[-1], raw_idx, raw_idx[0]], np.ones(3) / 3, "valid")
    season = np.where(raw_idx > 1.3, raw_idx, sm)
    season /= season.mean()
    lam = mu[None, None, :] * season[None, :, None]
    resid_var = np.nanmean((clean - lam) ** 2)
    mean_lam = np.nanmean(np.where(np.isnan(clean), np.nan, lam))
    # Var = lam + lam^2/k   ->   k = lam^2 / (Var - lam)
    k = float(np.clip(mean_lam ** 2 / max(resid_var - mean_lam, 1e-6), 2, 200))
    onA = np.mean([d["ontime"] for d in deliveries if d["sup"] == 0]) if any(d["sup"] == 0 for d in deliveries) else 0.9
    onB = 0.9  # legacy policy never used supplier B: no data -> conservative prior (a data gap the plan flags)
    world = World(mu, season, k, TRUE["shock_prob"], onA, onB, TRUE["dc_capacity_A"])
    cal = dict(store_mu_fitted=mu.round(1).tolist(), store_mu_true=[s[1] for s in STORES],
               nb_k_fitted=round(k, 2), nb_k_true=TRUE["nb_k"], supplierA_ontime_fitted=round(float(onA), 3),
               supplierA_ontime_true=TRUE["supA"]["ontime"], supplierB_ontime_prior=onB,
               stockout_weeks_dropped=int(so.sum()), season_index_fitted=season.round(3).tolist())
    return world, cal


# ----------------------------------------------------------------------------- simulator core
def simulate(world, ep, policy, rng=None, train=False, log=False):
    """Runs one 52-week episode for all stores. policy.act(state_info) -> action per store."""
    n = world.n
    inv = ep["start"].copy()
    pipeline = np.zeros((WEEKS + 8, n, 2))  # arrivals[t, store, supplier]
    fc = world.mu[None, :] * world.season[:, None]  # forecast from calibrated (or true) means
    hist_sales = np.zeros((WEEKS, n))
    lateA = np.zeros(n)  # EWMA of supplier-A lateness seen by each store
    sales_out = np.zeros((WEEKS, n))
    lost_out = np.zeros((WEEKS, n))
    reward_out = np.zeros((WEEKS, n))
    vol = np.zeros(2)
    deliveries = []
    cost = dict(hold=0.0, short=0.0, order=0.0, over=0.0, premium=0.0)
    prev = None
    for t in range(WEEKS):
        # 1. receive
        inv += pipeline[t].sum(axis=1)
        # 2. observe + decide
        f_next = fc[t:min(t + 3, WEEKS)].mean(axis=0) if t < WEEKS else fc[-1]
        recent = hist_sales[max(0, t - 4):t].mean(axis=0) if t > 0 else fc[0]
        fc_recent = fc[max(0, t - 4):t].mean(axis=0) if t > 0 else fc[0]
        trend = recent / np.maximum(fc_recent, 1)
        on_order = pipeline[t + 1:].sum(axis=(0, 2))
        ip = inv + on_order
        info = dict(t=t, ip=ip, f=f_next, trend=trend, lateA=lateA, season=world.season[t] / world.season.mean())
        s = encode(info)
        a = policy.act(s, info)
        cover = COVER_LEVELS[a // N_SUP]
        sup = a % N_SUP
        target = cover * f_next * (1 + 0.0)
        qty = np.maximum(0, np.round(target - ip))
        # DC capacity rationing for supplier A (pro-rata)
        reqA = qty * (sup == 0)
        if reqA.sum() > world.dc_cap:
            qty = np.where(sup == 0, np.floor(reqA * world.dc_cap / reqA.sum()), qty)
        # 3. ship: on-time or delayed
        for i in range(n):
            if qty[i] <= 0:
                continue
            j = sup[i]
            on = ep["on"][j][t, i]
            arr = t + world.lead[j] + (0 if on else ep["delay"][j][t, i])
            pipeline[min(arr, WEEKS + 7), i, j] += qty[i]
            vol[j] += qty[i]
            deliveries.append(dict(t=t, store=i, sup=int(j), ontime=bool(on), qty=float(qty[i])))
            if j == 0:
                lateA[i] = 0.8 * lateA[i] + 0.2 * (0 if on else 1)
        # 4. demand
        d = ep["demand"][t]
        sold = np.minimum(inv, d)
        lost = d - sold
        inv -= sold
        over = np.maximum(0, inv - world.cap)
        inv = np.minimum(inv, world.cap)  # excess beyond shelf/backroom is marked down / wasted
        hist_sales[t] = sold
        sales_out[t], lost_out[t] = sold, lost
        c_hold = COST["hold"] * inv
        c_short = COST["short"] * lost
        c_order = COST["order_fixed"] * (qty > 0)
        c_over = COST["over"] * over
        c_prem = np.array([world.premium[j] for j in sup]) * qty
        r = -(c_hold + c_short + c_order + c_over + c_prem)
        reward_out[t] = r
        cost["hold"] += c_hold.sum(); cost["short"] += c_short.sum(); cost["order"] += c_order.sum()
        cost["over"] += c_over.sum(); cost["premium"] += c_prem.sum()
        if train:
            policy.learn_step(prev, s, a, r, d, lost)
        prev = (s, a)
    if train:
        policy.learn_end(prev)
    out = dict(sales=sales_out, lost=lost_out, reward=reward_out, cost=cost, vol=vol)
    if log:
        out["deliveries"] = deliveries
    return out


# state encoding shared by the tabular agent -------------------------------------------------
COVER_BINS = np.array([2.0, 3.5, 4.25, 4.75, 5.25, 6.0])      # 7 bins of weeks-of-cover
TREND_BINS = np.array([0.85, 1.15])                         # down / flat / up
SEASON_BINS = np.array([0.9, 1.2])                          # low / normal / peak
N_STATES = 7 * 3 * 3 * 2


def encode(info):
    cov = info["ip"] / np.maximum(info["f"], 1)
    c = np.digitize(cov, COVER_BINS)
    tr = np.digitize(info["trend"], TREND_BINS)
    se = np.full_like(c, np.digitize([info["season"]], SEASON_BINS)[0])
    la = (info["lateA"] > 0.25).astype(int)
    return ((c * 3 + tr) * 3 + se) * 2 + la


# ----------------------------------------------------------------------------- policies
class LegacyPolicy:
    """What many chains run today: a static min/max on AVERAGE demand, one supplier, no seasonality."""

    def __init__(self, world, s_weeks=2.5, S_weeks=4.5):
        self.mu = world.mu
        self.s, self.S = s_weeks, S_weeks

    def act(self, s, info):
        ip = info["ip"]
        need = ip < self.s * self.mu
        cover_wanted = np.where(need, self.S * self.mu / np.maximum(info["f"], 1), 0.0)
        idx = np.abs(COVER_LEVELS[None, :] - cover_wanted[:, None]).argmin(axis=1)
        idx = np.where(need, np.maximum(idx, 1), 0)
        return idx * N_SUP + 0


class BaseStockPolicy:
    """Forecast-aware order-up-to (the textbook OR baseline). Cover tuned by grid search in the sim."""

    def __init__(self, cover):
        self.cover = cover

    def act(self, s, info):
        idx = np.abs(COVER_LEVELS - self.cover).argmin()
        return np.full(len(info["ip"]), idx * N_SUP + 0)


class SharedQAgent:
    """One Q-table shared by all stores (parameter sharing). Fairness variant re-weights rewards."""

    def __init__(self, rng, alpha=0.05, gamma=0.95, fairness=False, mu=None):
        self.Q = np.zeros((N_STATES, N_ACTIONS))
        self.alpha, self.gamma, self.rng = alpha, gamma, rng
        self.eps = 1.0
        self.fair = fairness
        mu = np.asarray(mu, float)
        # rural stores' stockouts weigh more (cost per unit normalised to store size, capped at 2x)
        self.w_short = np.clip(mu.mean() / mu, 1.0, 2.0) if fairness else np.ones(len(mu))
        self.scale = 1 / 100.0

    def act(self, s, info):
        greedy = self.Q[s].argmax(axis=1)
        if self.eps > 0:
            rnd = self.rng.random(len(s)) < self.eps
            greedy = np.where(rnd, self.rng.integers(0, N_ACTIONS, len(s)), greedy)
        return greedy

    def shaped(self, r, lost, a):
        r = r.copy()
        if self.fair:
            r -= (self.w_short - 1) * COST["short"] * lost          # extra weight on small-store stockouts
            r += 0.4 * (a % N_SUP == 1) * 10                         # small bonus for using the small supplier
        return r * self.scale

    def learn_step(self, prev, s, a, r, d, lost):
        self._last = (s, a, self.shaped(r, lost, a))
        if prev is None:
            self._pending = (s, a, self._last[2])
            return
        ps, pa, pr = self._pending
        target = pr + self.gamma * self.Q[s].max(axis=1)
        idx = np.arange(len(ps))
        self.Q[ps, pa[idx]] += self.alpha * (target - self.Q[ps, pa[idx]])
        self._pending = (s, a, self._last[2])

    def learn_end(self, prev):
        ps, pa, pr = self._pending
        idx = np.arange(len(ps))
        self.Q[ps, pa[idx]] += self.alpha * (pr - self.Q[ps, pa[idx]])


# ----------------------------------------------------------------------------- evaluation
def evaluate(world, policy, seeds, label):
    eps_save = getattr(policy, "eps", None)
    if eps_save is not None:
        policy.eps = 0.0
    rows = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        ep = world.draw_episode(rng)
        res = simulate(world, ep, policy)
        d = res["sales"] + res["lost"]
        fill = res["sales"].sum(0) / np.maximum(d.sum(0), 1)
        rows.append(dict(total_cost=-res["reward"].sum(), fill=fill, cost=res["cost"],
                         supB_share=res["vol"][1] / max(res["vol"].sum(), 1),
                         stockout_weeks=(res["lost"] > 0).mean()))
    if eps_save is not None:
        policy.eps = eps_save
    tc = np.array([r["total_cost"] for r in rows])
    fill = np.array([r["fill"] for r in rows])
    comp = {k: float(np.mean([r["cost"][k] for r in rows])) for k in rows[0]["cost"]}
    return dict(policy=label, total_cost=float(tc.mean()), total_cost_ci95=float(1.96 * tc.std(ddof=1) / np.sqrt(len(tc))),
                fill_rate=float(fill.mean()), fill_by_store=fill.mean(0).round(4).tolist(),
                worst_store_fill=float(fill.mean(0).min()),
                fill_gap_large_vs_rural=float(fill[:, :4].mean() - fill[:, 4:].mean()),
                stockout_week_share=float(np.mean([r["stockout_weeks"] for r in rows])),
                supplierB_share=float(np.mean([r["supB_share"] for r in rows])), cost_components=comp)


def train_agent(world, rng, episodes, fairness, mu, log_every=50, eval_world=None, eval_seeds=None):
    ag = SharedQAgent(rng, fairness=fairness, mu=mu)
    curve = []
    for e in range(episodes):
        ag.eps = max(0.02, 1.0 - e / (0.7 * episodes))
        ep = world.draw_episode(rng)
        simulate(world, ep, ag, train=True)
        if eval_world is not None and (e + 1) % log_every == 0:
            r = evaluate(eval_world, ag, eval_seeds, "")
            curve.append(dict(episode=e + 1, total_cost=r["total_cost"], fill=r["fill_rate"]))
    return ag, curve


# ----------------------------------------------------------------------------- charts
def charts(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(CH, exist_ok=True)
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    COL = {"Legacy min/max": "#9AA5B1", "Tuned base-stock": "#2A78D6",
           "Q-learning (cost only)": "#EB6834", "Q-learning + fairness": "#1BAF7A"}

    # 1 cost comparison normal vs stress
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [r["policy"] for r in R["test_normal"]]
    x = np.arange(len(names))
    for k, (key, lab, hatch) in enumerate([("test_normal", "Normal year", None), ("test_stress", "Stress year", "//")]):
        vals = [r["total_cost"] / 1000 for r in R[key]]
        err = [r["total_cost_ci95"] / 1000 for r in R[key]]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, yerr=err, color=[COL[n] for n in names], hatch=hatch,
               edgecolor="white", label=lab, capsize=3)
    ax.set_xticks(x, names)
    ax.set_ylabel("Annual cost, 6 stores ($000)")
    ax.set_title("Holding + shortage + ordering cost (lower is better)", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#888", label="Normal year"), Patch(facecolor="#888", hatch="//", label="Stress year")],
              frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(CH, "cost_comparison.png"), dpi=180)
    plt.close(fig)

    # 2 fill by store
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sn = [s[0] for s in STORES]
    xs = np.arange(len(sn))
    for k, r in enumerate(R["test_normal"]):
        ax.bar(xs + (k - 1.5) * 0.2, np.array(r["fill_by_store"]) * 100, 0.19, color=COL[r["policy"]], label=r["policy"])
    ax.set_ylim(70, 100)
    ax.set_xticks(xs, [s.replace(" ", "\n", 1) for s in sn], fontsize=9)
    ax.set_ylabel("Fill rate (%)")
    ax.set_title("Fill rate by store, normal year", loc="left")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(CH, "fill_by_store.png"), dpi=180)
    plt.close(fig)

    # 3 learning curve
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, key in [("Q-learning (cost only)", "curve_cost"), ("Q-learning + fairness", "curve_fair")]:
        c = R[key]
        ax.plot([p["episode"] for p in c], [p["total_cost"] / 1000 for p in c], color=COL[lab], lw=2, label=lab)
    for r in R["test_normal"][:2]:
        ax.axhline(r["total_cost"] / 1000, color=COL[r["policy"]], ls="--", lw=1.2, label=r["policy"])
    ax.set_xlabel("Training episodes (simulated years) in the calibrated simulator")
    ax.set_ylabel("Cost in TRUE world ($000)")
    ax.set_title("Learning curve: tested on held-out true-world years", loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(CH, "learning_curve.png"), dpi=180)
    plt.close(fig)

    # 4 demand / season profile
    w = true_world()
    rng = np.random.default_rng(7)
    ep = w.draw_episode(rng)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(ep["demand"].sum(1), color="#2A78D6", lw=1.8, label="Realised chain demand (one year)")
    ax.plot(w.mu.sum() * w.season, color="#EB6834", lw=1.6, ls="--", label="Seasonal forecast")
    ax.set_xlabel("Week")
    ax.set_ylabel("Units / week")
    ax.set_title("Seasonality, holiday peak and random shocks", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(CH, "demand_profile.png"), dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--test-years", type=int, default=200)
    ap.add_argument("--seed", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows, deliveries = make_history(rng)
    with open(os.path.join(OUT, "synthetic_pos_history.csv"), "w", encoding="utf-8") as f:
        f.write("year,week,store,sales,stockout\n")
        for r in rows:
            f.write(f"{r['year']},{r['week']},{r['store']},{r['sales']},{r['stockout']}\n")
    sim, cal = calibrate(rows, deliveries)
    print("calibrated:", {k: v for k, v in cal.items() if k != "season_index_fitted"})

    test_seeds = list(range(10_000, 10_000 + args.test_years))
    curve_seeds = list(range(20_000, 20_030))
    tw, sw = true_world(), true_world(stress=True)

    # tune base-stock cover in the CALIBRATED sim (fair: it gets the same data the RL agent gets)
    tune = []
    for c in COVER_LEVELS[1:]:
        r = evaluate(sim, BaseStockPolicy(c), list(range(30_000, 30_060)), "")
        tune.append((r["total_cost"], float(c)))
    best_cover = min(tune)[1]
    print("base-stock tuned cover:", best_cover)

    ag_cost, curve_cost = train_agent(sim, np.random.default_rng(args.seed + 1), args.episodes, False, sim.mu,
                                      eval_world=tw, eval_seeds=curve_seeds, log_every=max(1, args.episodes // 30))
    ag_fair, curve_fair = train_agent(sim, np.random.default_rng(args.seed + 2), args.episodes, True, sim.mu,
                                      eval_world=tw, eval_seeds=curve_seeds, log_every=max(1, args.episodes // 30))
    pols = [("Legacy min/max", LegacyPolicy(sim)), ("Tuned base-stock", BaseStockPolicy(best_cover)),
            ("Q-learning (cost only)", ag_cost), ("Q-learning + fairness", ag_fair)]
    R = dict(config=dict(stores=STORES, true=TRUE, cost=COST, weeks=WEEKS, cover_levels=COVER_LEVELS.tolist(),
                         n_states=N_STATES, n_actions=N_ACTIONS, episodes=args.episodes, test_years=args.test_years,
                         seed=args.seed),
             calibration=cal, base_stock_tuning=[dict(cover=c, cost=v) for v, c in tune], base_stock_cover=best_cover)
    R["test_normal"] = [evaluate(tw, p, test_seeds, n) for n, p in pols]
    R["test_stress"] = [evaluate(sw, p, test_seeds, n) for n, p in pols]
    R["curve_cost"], R["curve_fair"] = curve_cost, curve_fair
    R["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)
    np.save(os.path.join(OUT, "q_table_cost.npy"), ag_cost.Q)
    np.save(os.path.join(OUT, "q_table_fair.npy"), ag_fair.Q)
    charts(R)
    print(f"\n{'policy':26s} {'cost normal':>12s} {'cost stress':>12s} {'fill':>6s} {'worst':>6s} {'rural gap':>9s} {'supB':>5s}")
    for a, b in zip(R["test_normal"], R["test_stress"]):
        print(f"{a['policy']:26s} {a['total_cost']:12,.0f} {b['total_cost']:12,.0f} {a['fill_rate']:6.3f} "
              f"{a['worst_store_fill']:6.3f} {a['fill_gap_large_vs_rural']:9.3f} {a['supplierB_share']:5.2f}")
    print("runtime", R["runtime_s"], "s")


if __name__ == "__main__":
    main()
