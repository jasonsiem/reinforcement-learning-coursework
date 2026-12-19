"""
Week 4 - Steps 5 and 6 run locally: train, monitor, optimise and evaluate.

This runs the same src/train.py that SageMaker runs, so the numbers in the
slides can be reproduced without an AWS account. The SageMaker notebook
(sagemaker_rl_pricing.ipynb) repeats steps 1, 2, 4 and 5 below as a SageMaker training job,
a SageMaker hyperparameter tuning job and a real-time endpoint.

  1. Baselines        list price, best fixed price, rule-based markdown, DP benchmark
  2. Model v1         Q-learning with the assignment's example hyperparameters
  3. Tuning           random search over alpha, gamma, exploration schedule, state buckets
                      (same search space as the SageMaker HyperparameterTuner)
  4. Model v2         best configuration, retrained on 3 seeds
  5. Model v3         v2 + reward shaping: penalty per price change (price stability)
  6. Test             1,000 held-out seasons, identical for every policy
  7. Robustness       true elasticity / demand level different from what the model assumed

Usage: python run_local.py            (about 6-8 minutes on 8 cores)
       python run_local.py --quick    (smoke test, about 1 minute)
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import train as T  # noqa: E402
from pricing_env import (DPPolicy, Discretiser, MarkdownRulePolicy, PricingEnv,  # noqa: E402
                         QPolicy, StaticPolicy, evaluate, make_scenarios, run_season)

DATA = os.path.join(HERE, "data", "processed")
OUT = os.path.join(HERE, "outputs")
MODELS = os.path.join(OUT, "models")

V1 = {"episodes": 20000, "alpha": 0.01, "alpha_min": 0.01, "gamma": 0.95, "epsilon": 1.0,
      "epsilon_min": 0.05, "epsilon_decay_frac": 0.5, "inv_buckets": 8}
SEARCH = {  # same ranges as the SageMaker tuner in the notebook
    "alpha": ("log", 0.02, 0.5),
    "gamma": ("lin", 0.90, 1.0),
    "epsilon_decay_frac": ("lin", 0.2, 0.9),
    "inv_buckets": ("int", [8, 10, 12, 16, 20]),
}
TUNE_EPISODES = 60000


def to_argv(cfg):
    out = []
    for k, v in cfg.items():
        out += ["--" + k.replace("_", "-"), str(v)]
    return out


def train_job(job):
    name, cfg = job
    model_dir = os.path.join(MODELS, name)
    args = T.parse_args(to_argv(cfg) + ["--train", DATA, "--model-dir", model_dir, "--quiet"])
    t0 = time.time()
    T.train(args)
    with open(os.path.join(model_dir, "model_config.json")) as f:
        c = json.load(f)
    return name, cfg, c["best_checkpoint"], round(time.time() - t0, 1)


def load_q(name, env):
    d = os.path.join(MODELS, name)
    with open(os.path.join(d, "model_config.json")) as f:
        c = json.load(f)
    disc = Discretiser(env, c["inv_buckets"], with_price=c["with_price"])
    return QPolicy(np.load(os.path.join(d, "q_table.npy")), disc)


def read_curve(name):
    with open(os.path.join(MODELS, name, "training_curve.csv")) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def sample_configs(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        c = {"episodes": TUNE_EPISODES, "seed": 100 + i}
        for k, spec in SEARCH.items():
            if spec[0] == "log":
                c[k] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
            elif spec[0] == "lin":
                c[k] = float(rng.uniform(spec[1], spec[2]))
            else:
                c[k] = int(rng.choice(spec[1]))
        c = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
        out.append((f"tune_{i:02d}", c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--processes", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    global TUNE_EPISODES
    n_trials, n_test, seeds = (24, 1000, 3) if not args.quick else (4, 150, 1)
    if args.quick:
        TUNE_EPISODES = 6000
        V1["episodes"] = 4000
    shutil.rmtree(MODELS, ignore_errors=True)   # OneDrive can lock folders; files are overwritten anyway
    os.makedirs(MODELS, exist_ok=True)
    t_start = time.time()

    with open(os.path.join(DATA, "demand_params.json")) as f:
        params = json.load(f)
    env = PricingEnv(params)
    test = make_scenarios(env, n_test, seed=2026)
    val = make_scenarios(env, 300, seed=777)
    results = {"product": params["product"], "list_price": params["list_price"],
               "elasticity": params["elasticity"], "test_seasons": n_test}
    print(f"Product: {params['product']['description']} | list GBP {params['list_price']} | "
          f"elasticity {params['elasticity']} | expected season demand {env.expected_season_demand:,.0f} units")

    # ---------------------------------------------------------------- 1. baselines
    print("\n[1] Baselines")
    static_val = {i: evaluate(env, StaticPolicy(i), val)[0]["total"] for i in range(env.n_actions)}
    best_static = max(static_val, key=static_val.get)
    t0 = time.time()
    dp = DPPolicy(env)
    print(f"  DP benchmark solved in {time.time() - t0:.1f}s; best fixed price on validation = "
          f"{env.mults[best_static]:.1f}x (GBP {env.prices[best_static]:.2f})")
    policies = {"List price (fixed)": StaticPolicy(4),
                f"Best fixed price ({env.mults[best_static]:.1f}x)": StaticPolicy(best_static),
                "Markdown rule": MarkdownRulePolicy(),
                "DP benchmark (knows true demand)": dp}

    # ---------------------------------------------------------------- 2+3. v1 and tuning
    print(f"\n[2-3] Training v1 (assignment defaults) and {n_trials} tuning trials, {args.processes} processes")
    jobs = [("v1_assignment_defaults", dict(V1, seed=0))] + sample_configs(n_trials, seed=42)
    trials = []
    with ProcessPoolExecutor(args.processes) as ex:
        for name, cfg, best, secs in ex.map(train_job, jobs):
            trials.append({"name": name, **cfg, "val_total": round(best["val_total"], 1),
                           "best_episode": best["episode"], "val_price_changes": round(best["val_price_changes"], 2),
                           "seconds": secs})
            print(f"  {name:24s} val_total {best['val_total']:9.0f}  ({secs:.0f}s)  "
                  + " ".join(f"{k}={cfg[k]}" for k in SEARCH if k in cfg))
    tune = [t for t in trials if t["name"].startswith("tune")]
    tune.sort(key=lambda r: -r["val_total"])
    best_cfg = {k: tune[0][k] for k in SEARCH}
    print(f"  best trial {tune[0]['name']}: {best_cfg}  val_total {tune[0]['val_total']:.0f}")
    with open(os.path.join(OUT, "tuning_trials.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trials[0].keys()))
        w.writeheader()
        w.writerows(trials)

    # ---------------------------------------------------------------- 4+5. v2 and v3
    final_eps = 150000 if not args.quick else 8000
    v2 = dict(best_cfg, episodes=final_eps)
    penalties = [0.02, 0.05, 0.10] if not args.quick else [0.05]
    jobs = [(f"v2_tuned_seed{s}", dict(v2, seed=s)) for s in range(seeds)]
    jobs += [(f"v3_pen{p:.2f}_seed{s}", dict(v2, seed=s, price_change_penalty=p, episodes=final_eps * 2 if not args.quick else final_eps))
             for p in penalties for s in range(seeds)]
    print(f"\n[4-5] Retraining v2 (tuned) and v3 (tuned + price-change penalty {penalties}) on {seeds} seeds")
    with ProcessPoolExecutor(args.processes) as ex:
        for name, cfg, best, secs in ex.map(train_job, jobs):
            print(f"  {name:24s} val_total {best['val_total']:9.0f} changes {best['val_price_changes']:.2f} ({secs:.0f}s)")

    # ---------------------------------------------------------------- 6. test
    print(f"\n[6] Test on {n_test} held-out seasons (same seasons for every policy)")
    rows = []

    def add(label, pol, group, seed=None):
        m, per = evaluate(env, pol, test)
        rows.append({"policy": label, "group": group, "seed": seed, **{k: round(v, 4) for k, v in m.items()}})
        return m, per

    for label, pol in policies.items():
        add(label, pol, label)
    add("Q-learning v1 (assignment defaults)", load_q("v1_assignment_defaults", env), "Q-learning v1 (assignment defaults)", 0)
    for s in range(seeds):
        add(f"Q-learning v2 (tuned) seed {s}", load_q(f"v2_tuned_seed{s}", env), "Q-learning v2 (tuned)", s)
    for p in penalties:
        for s in range(seeds):
            add(f"Q-learning v3 (penalty {p}) seed {s}", load_q(f"v3_pen{p:.2f}_seed{s}", env), f"Q-learning v3 (penalty {p})", s)

    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    summary = []
    list_total = groups["List price (fixed)"][0]["total"]
    dp_total = groups["DP benchmark (knows true demand)"][0]["total"]
    for g, rs in groups.items():
        tot = [r["total"] for r in rs]
        s = {"policy": g, "n_seeds": len(rs),
             "total": float(np.mean(tot)), "total_sd": float(np.std(tot)),
             "gross_profit": float(np.mean([r["gross_profit"] for r in rs])),
             "sell_through": float(np.mean([r["sell_through"] for r in rs])),
             "leftover": float(np.mean([r["leftover"] for r in rs])),
             "lost_sales": float(np.mean([r["lost_sales"] for r in rs])),
             "price_changes": float(np.mean([r["price_changes"] for r in rs])),
             "avg_price": float(np.mean([r["avg_price"] for r in rs]))}
        s["vs_list_pct"] = 100 * (s["total"] / list_total - 1)
        s["pct_of_dp"] = 100 * s["total"] / dp_total
        summary.append(s)
    with open(os.path.join(OUT, "test_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()} for s in summary])
    print(f"  {'policy':40s} {'revenue+salvage':>15s} {'vs list':>8s} {'% of DP':>8s} {'sell-thru':>9s} {'leftover':>9s} {'changes':>8s}")
    for s in summary:
        print(f"  {s['policy']:40s} {s['total']:12,.0f} +/-{s['total_sd']:4.0f} {s['vs_list_pct']:+7.1f}% {s['pct_of_dp']:7.1f}% "
              f"{100 * s['sell_through']:8.1f}% {s['leftover']:9,.0f} {s['price_changes']:8.2f}")
    results["summary"] = summary
    results["tuning"] = {"search_space": {k: list(v[1:]) if v[0] != "int" else v[1] for k, v in SEARCH.items()},
                         "trials": trials, "best": best_cfg}
    results["v1_hyperparameters"] = V1
    results["v2_hyperparameters"] = v2
    results["penalties"] = penalties

    # choose the deployed model: best v3 penalty whose mean total is within 1% of v2
    v2_total = next(s["total"] for s in summary if s["policy"] == "Q-learning v2 (tuned)")
    cands = [s for s in summary if s["policy"].startswith("Q-learning v3") and s["total"] >= 0.99 * v2_total]
    chosen = min(cands, key=lambda s: s["price_changes"]) if cands else next(s for s in summary if s["policy"] == "Q-learning v2 (tuned)")
    if chosen["policy"].startswith("Q-learning v3"):
        p = float(chosen["policy"].split("penalty ")[1].rstrip(")"))
        chosen_name = f"v3_pen{p:.2f}_seed0"
        deploy_hp = dict(v2, price_change_penalty=p, episodes=final_eps * 2, seed=0)
    else:
        chosen_name, deploy_hp = "v2_tuned_seed0", dict(v2, seed=0)
    results["deployed_model"] = {"policy": chosen["policy"], "artifact": chosen_name, "hyperparameters": deploy_hp}
    print(f"  -> model selected for deployment: {chosen['policy']} ({chosen_name})")
    shutil.rmtree(os.path.join(OUT, "model"), ignore_errors=True)
    shutil.copytree(os.path.join(MODELS, chosen_name), os.path.join(OUT, "model"), dirs_exist_ok=True)

    # ---------------------------------------------------------------- 7. robustness
    print("\n[7] Robustness: true demand differs from the fitted model (policies NOT retrained)")
    deployed = load_q(chosen_name, env)
    rob = []
    for label, kw in [("as fitted (e=%.2f)" % env.elasticity, {}),
                      ("elasticity -1.0", {"elasticity": -1.0}), ("elasticity -2.0", {"elasticity": -2.0}),
                      ("demand -20%", {"demand_scale": 0.8}), ("demand +20%", {"demand_scale": 1.2})]:
        tenv = PricingEnv(params, **kw)
        tscen = test[:300]
        tdp = DPPolicy(tenv)
        r = {"scenario": label}
        for nm, pol in [("list", StaticPolicy(4)), ("rule", MarkdownRulePolicy()), ("rl", None), ("dp_true", tdp)]:
            if pol is None:
                pol = QPolicy(deployed.Q, Discretiser(tenv, deployed.d.n_buckets, with_price=deployed.d.with_price))
            r[nm] = evaluate(tenv, pol, tscen)[0]["total"]
        r["rl_vs_list_pct"] = 100 * (r["rl"] / r["list"] - 1)
        r["rl_pct_of_dp"] = 100 * r["rl"] / r["dp_true"]
        rob.append(r)
        print(f"  {label:22s} list {r['list']:8,.0f}  rule {r['rule']:8,.0f}  RL {r['rl']:8,.0f}  DP {r['dp_true']:8,.0f}  "
              f"RL vs list {r['rl_vs_list_pct']:+5.1f}%  RL = {r['rl_pct_of_dp']:.1f}% of DP")
    results["robustness"] = rob

    # ---------------------------------------------------------------- example seasons + policy map
    examples = []
    for lab, inv in [("overstocked (140%)", 1.4), ("understocked (70%)", 0.7)]:
        I0 = int(inv * env.expected_season_demand)
        ex = {"label": lab, "initial_inventory": I0}
        for nm, pol in [("RL", deployed), ("List", StaticPolicy(4)), ("Rule", MarkdownRulePolicy())]:
            env.rng = np.random.default_rng(5)
            s = env.reset(I0, 1)
            inv_path, price_path, done = [I0], [], False
            while not done:
                a = pol(env, s)
                s, rwd, done, info = env.step(a)
                price_path.append(info["price"])
                inv_path.append(env.inventory)
            ex[nm] = {"prices": price_path, "inventory": inv_path}
        examples.append(ex)
    results["examples"] = examples
    ratios = np.linspace(0.2, 2.0, 37)
    pm = np.zeros((env.n_traffic, len(ratios), env.T))
    for tr in range(env.n_traffic):
        for i, rr in enumerate(ratios):
            for t in range(env.T):
                inv = rr * env.remaining_base[t]
                idx = deployed.d.index(t, inv, tr, 4 if deployed.d.with_price else None)
                pm[tr, i, t] = env.mults[int(np.argmax(deployed.Q[idx]))]
    np.save(os.path.join(OUT, "policy_map.npy"), pm)
    results["policy_map_ratios"] = ratios.tolist()
    results["curves"] = {n: read_curve(n) for n in ["v1_assignment_defaults", "v2_tuned_seed0", chosen_name]}
    results["runtime_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nDone in {time.time() - t_start:.0f}s. Wrote outputs/results.json, summary.csv, test_results.csv, "
          f"tuning_trials.csv, model/ (deployable artifact). Next: python make_charts.py")


if __name__ == "__main__":
    main()
