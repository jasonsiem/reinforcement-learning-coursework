"""Step 1 data: build the training dataset that is uploaded to S3.

1. Generates 2 years of POS + supplier-delivery history for the six-store chain, run under the
   LEGACY min/max rule in the true world (the same synthetic chain as Week 6, seed 6).
2. Calibrates the simulator from the SALES (not true demand: stockouts hide demand, so stockout weeks
   are dropped = simple uncensoring): store means, seasonal index, negative-binomial dispersion and
   supplier A's on-time rate. Supplier B has no history (legacy never used it) -> a conservative 0.90 prior.

Writes data/pos_history.csv, data/supplier_deliveries.csv and data/sim_params.json (the training channel).
    python prepare_data.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from inventory_env import (STORES, TRUE, WEEKS, InventorySim, WorldParams, draw_episodes,  # noqa: E402
                           legacy_policy, true_params)

DATA = os.path.join(HERE, "data")


def make_history(seed=6, years=2):
    rng = np.random.default_rng(seed)
    tp = true_params()
    ep = draw_episodes(tp, rng, years)
    sim = InventorySim(tp, ep)
    sim.reset()
    rows, deliv = [], []
    done = False
    while not done:
        t = sim.t
        target, b = legacy_policy(sim.ctx)
        out, done = sim.step(target, b)
        for y in range(years):
            for i in range(len(STORES)):
                rows.append(dict(year=2024 + y, week=t + 1, store_id=i, store=STORES[i][0],
                                 units_sold=int(out["sold"][y, i]), stockout=int(out["lost"][y, i] > 0),
                                 closing_stock=int(out["inv"][y, i])))
                if out["qA"][y, i] > 0:
                    deliv.append(dict(year=2024 + y, week=t + 1, store_id=i, supplier="A",
                                      units=int(out["qA"][y, i]), on_time=int(ep["on"][0][y, t, i])))
        if not done:
            sim.obs()
    return rows, deliv


def calibrate(rows, deliv, years=2):
    n = len(STORES)
    sales = np.zeros((years, WEEKS, n))
    so = np.zeros((years, WEEKS, n), bool)
    for r in rows:
        sales[r["year"] - 2024, r["week"] - 1, r["store_id"]] = r["units_sold"]
        so[r["year"] - 2024, r["week"] - 1, r["store_id"]] = r["stockout"]
    clean = np.where(so, np.nan, sales)
    mu = np.nanmean(clean, axis=(0, 1))
    raw = np.nanmean(clean / mu[None, None, :], axis=(0, 2))
    raw = np.where(np.isnan(raw), 1.0, raw)
    sm = np.convolve(np.r_[raw[-1], raw, raw[0]], np.ones(3) / 3, "valid")
    season = np.where(raw > 1.3, raw, sm)          # smooth, but keep the holiday spike
    season /= season.mean()
    lam = mu[None, None, :] * season[None, :, None]
    resid_var = np.nanmean((clean - lam) ** 2)
    mean_lam = np.nanmean(np.where(np.isnan(clean), np.nan, lam))
    k = float(np.clip(mean_lam ** 2 / max(resid_var - mean_lam, 1e-6), 2, 200))
    onA = float(np.mean([d["on_time"] for d in deliv]))
    world = WorldParams(mu, season, k, TRUE["shock_prob"], onA, 0.90, TRUE["dc_capacity_A"])
    report = dict(store_mu_fitted=mu.round(1).tolist(), store_mu_true=[s[1] for s in STORES],
                  nb_k_fitted=round(k, 2), nb_k_true=TRUE["nb_k"], supplierA_ontime_fitted=round(onA, 3),
                  supplierA_ontime_true=TRUE["ontimeA"], supplierB_ontime_prior=0.90,
                  supplierB_ontime_true=TRUE["ontimeB"], stockout_weeks_dropped=int(so.sum()),
                  store_weeks=int(so.size))
    return world, report


def main():
    os.makedirs(DATA, exist_ok=True)
    rows, deliv = make_history()
    for name, data in (("pos_history.csv", rows), ("supplier_deliveries.csv", deliv)):
        with open(os.path.join(DATA, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    world, report = calibrate(rows, deliv)
    with open(os.path.join(DATA, "sim_params.json"), "w", encoding="utf-8") as f:
        json.dump(dict(world=world.to_dict(), calibration=report,
                       stores=[dict(name=s[0], capacity=s[2], small=bool(s[3])) for s in STORES]), f, indent=2)
    print(f"{len(rows)} POS rows, {len(deliv)} deliveries -> data/")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
