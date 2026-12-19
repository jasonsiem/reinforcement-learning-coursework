"""
SageMaker entry point: train, save and serve a Q-learning dynamic pricing agent.

Training (SageMaker script mode, or locally)
--------------------------------------------
SageMaker copies the S3 "training" channel to /opt/ml/input/data/training and
passes each hyperparameter as a command-line flag. This script

  1. reads demand_params.json (the demand model fitted from the UCI data),
  2. trains tabular Q-learning on the PricingEnv simulator,
  3. every --eval-every episodes scores the greedy policy on 200 fixed
     validation seasons and prints the metrics as `name=value` lines, which
     SageMaker's metric_definitions turn into CloudWatch metrics,
  4. saves q_table.npy + model_config.json + training_curve.csv to
     /opt/ml/model. SageMaker tars that folder into model.tar.gz on S3.

  Local run:  python src/train.py --train data/processed --model-dir outputs/model

Serving (SageMaker endpoint)
----------------------------
model_fn / input_fn / predict_fn / output_fn below are the hooks the SageMaker
scikit-learn serving container calls. Request body (JSON), one object or a list:

  {"week": 9, "inventory": 6200, "traffic": "high"}            # week is 1-13
  {"week": 9, "inventory": 6200, "traffic": "high", "current_price": 2.95}
  (current_price = the price set last week; it defaults to the list price)

Response: recommended price, multiplier vs list, expected demand at that price,
the inventory ratio the agent saw, and the Q-value of every price level.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pricing_env import (Discretiser, PricingEnv, QPolicy, evaluate,  # noqa: E402
                         make_scenarios, ratio_edges)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    # --- hyperparameters (SageMaker passes these; the tuner searches over some) ---
    ap.add_argument("--episodes", type=int, default=60000)
    ap.add_argument("--alpha", type=float, default=0.10, help="learning rate at the start")
    ap.add_argument("--alpha-min", type=float, default=0.01, help="learning rate at the end (linear decay)")
    ap.add_argument("--gamma", type=float, default=1.0, help="discount factor")
    ap.add_argument("--epsilon", type=float, default=1.0, help="initial exploration rate")
    ap.add_argument("--epsilon-min", type=float, default=0.02)
    ap.add_argument("--epsilon-decay-frac", type=float, default=0.6,
                    help="share of episodes over which epsilon decays linearly to epsilon-min")
    ap.add_argument("--inv-buckets", type=int, default=12, help="inventory-ratio buckets in the state")
    ap.add_argument("--price-change-penalty", type=float, default=0.0,
                    help="reward shaping: cost per 10%% price move, in units of an average week's revenue")
    ap.add_argument("--optimistic-init", type=float, default=0.0,
                    help="initial Q-value (scaled reward units); >0 encourages early exploration")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-seasons", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    # --- SageMaker paths (environment variables are set inside the container) ---
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAINING", "data/processed"))
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "outputs/model"))
    ap.add_argument("--quiet", action="store_true")
    # SageMaker may pass hyperparameters with underscores; accept both spellings
    argv = [a.replace("_", "-") if a.startswith("--") else a for a in (sys.argv[1:] if argv is None else argv)]
    return ap.parse_args(argv)


def linear(start, end, frac):
    return end + (start - end) * max(0.0, 1.0 - frac)


def train(args):
    t0 = time.time()
    params_path = os.path.join(args.train, "demand_params.json")
    with open(params_path) as f:
        params = json.load(f)

    env = PricingEnv(params, seed=args.seed)
    val_env = PricingEnv(params)
    val_scen = make_scenarios(val_env, args.eval_seasons, seed=10_000 + args.seed)
    disc = Discretiser(env, args.inv_buckets, with_price=args.price_change_penalty > 0)
    Q = np.full(disc.shape + (env.n_actions,), float(args.optimistic_init))
    visits = np.zeros(disc.shape + (env.n_actions,), dtype=np.int32)

    # Scale rewards so that one average week at list price is worth about 1.0
    scale = env.list_price * env.expected_season_demand / env.T
    rng = np.random.default_rng(args.seed + 1)
    eps_decay_eps = max(1, int(args.epsilon_decay_frac * args.episodes))

    curve = []
    best = {"val_total": -np.inf}
    recent = []
    if not args.quiet:
        print(f"Training Q-learning on {params['product']['description']} | Q-table {Q.shape} | "
              f"{args.episodes} episodes", flush=True)

    for ep in range(args.episodes):
        eps = linear(args.epsilon, args.epsilon_min, ep / eps_decay_eps)
        alpha = linear(args.alpha, args.alpha_min, ep / args.episodes)
        state = env.reset()
        s = disc(state)
        done, ep_reward, prev_a = False, 0.0, None
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(env.n_actions))
            else:
                a = int(np.argmax(Q[s]))
            state, r, done, info = env.step(a)
            r_shaped = r / scale
            if args.price_change_penalty > 0 and prev_a is not None:
                r_shaped -= args.price_change_penalty * abs(a - prev_a)
            prev_a = a
            ep_reward += r
            target = r_shaped
            if not done:
                s2 = disc(state)
                target += args.gamma * np.max(Q[s2])
            Q[s + (a,)] += alpha * (target - Q[s + (a,)])
            visits[s + (a,)] += 1
            if not done:
                s = s2
        recent.append(ep_reward)

        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.episodes:
            m, _ = evaluate(val_env, QPolicy(Q, disc), val_scen)
            row = {"episode": ep + 1, "epsilon": round(eps, 4), "alpha": round(alpha, 4),
                   "train_reward": float(np.mean(recent)), "val_total": m["total"],
                   "val_revenue": m["revenue"], "val_sell_through": m["sell_through"],
                   "val_price_changes": m["price_changes"], "val_lost_sales": m["lost_sales"]}
            recent = []
            curve.append(row)
            if m["total"] > best["val_total"]:
                best = dict(row)
                best_Q = Q.copy()
            if not args.quiet:
                # One metric per line: these exact names are parsed by metric_definitions
                print(f"episode={row['episode']} epsilon={row['epsilon']:.3f} "
                      f"train_reward={row['train_reward']:.2f} val_total={row['val_total']:.2f} "
                      f"val_sell_through={row['val_sell_through']:.4f} "
                      f"val_price_changes={row['val_price_changes']:.2f}", flush=True)

    # Keep the best checkpoint by validation value (guards against late-training noise)
    os.makedirs(args.model_dir, exist_ok=True)
    np.save(os.path.join(args.model_dir, "q_table.npy"), best_Q)
    np.save(os.path.join(args.model_dir, "visits.npy"), visits)
    config = {"hyperparameters": {k: v for k, v in vars(args).items() if k not in ("train", "model_dir", "quiet")},
              "inv_buckets": args.inv_buckets, "with_price": disc.with_price,
              "ratio_edges": ratio_edges(args.inv_buckets).tolist(), "reward_scale": scale,
              "best_checkpoint": best, "train_seconds": round(time.time() - t0, 1),
              "demand_params": params}
    with open(os.path.join(args.model_dir, "model_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(args.model_dir, "training_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)
    coverage = float((visits.sum(axis=-1) > 0).mean())
    if not args.quiet:
        print(f"best_episode={best['episode']} final_val_total={best['val_total']:.2f} "
              f"state_coverage={coverage:.3f} train_seconds={time.time() - t0:.1f}", flush=True)
    return best_Q, disc, env, config


# ======================================================================
# SageMaker serving hooks
# ======================================================================
def model_fn(model_dir):
    with open(os.path.join(model_dir, "model_config.json")) as f:
        config = json.load(f)
    Q = np.load(os.path.join(model_dir, "q_table.npy"))
    env = PricingEnv(config["demand_params"])
    disc = Discretiser(env, config["inv_buckets"], with_price=config["with_price"])
    vpath = os.path.join(model_dir, "visits.npy")
    visits = np.load(vpath) if os.path.exists(vpath) else None
    return {"Q": Q, "env": env, "disc": disc, "config": config, "visits": visits}


def input_fn(request_body, content_type="application/json"):
    if content_type not in ("application/json", "text/json"):
        raise ValueError(f"Unsupported content type {content_type}; send application/json")
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    data = json.loads(request_body)
    return data if isinstance(data, list) else [data]


def predict_fn(requests, model):
    env, disc, Q = model["env"], model["disc"], model["Q"]
    levels = model["config"]["demand_params"]["traffic_levels"]
    out = []
    for req in requests:
        week = int(req["week"])
        if not 1 <= week <= env.T:
            raise ValueError(f"week must be 1..{env.T}")
        t = week - 1
        inv = int(req["inventory"])
        tr = req.get("traffic", "normal")
        tr = levels.index(tr) if isinstance(tr, str) else int(tr)
        last = None
        if disc.with_price and t > 0:
            # The stability-trained model also needs this week's current price. Default: list price.
            cur = float(req.get("current_price", env.list_price))
            last = int(np.argmin(np.abs(env.prices - cur)))
        idx = disc.index(t, inv, tr, last)
        q = Q[idx]
        a = int(np.argmax(q))
        out.append({
            "week": week, "inventory": inv, "traffic": levels[tr],
            "recommended_price": round(float(env.prices[a]), 2),
            "price_multiplier": float(env.mults[a]),
            "list_price": env.list_price,
            "expected_demand_this_week": round(float(env.mean_demand(t, tr, a)), 1),
            "inventory_ratio": round(float(env.inventory_ratio(t, inv)), 3),
            "q_values": {f"{m:.1f}x": round(float(v), 3) for m, v in zip(env.mults, q)},
            # how often training tried this state: low counts = thin evidence, ask a human to check
            "state_visits": int(model["visits"][idx].sum()) if model.get("visits") is not None else None,
        })
    return out


def output_fn(prediction, accept="application/json"):
    return json.dumps(prediction if len(prediction) != 1 else prediction[0]), "application/json"


if __name__ == "__main__":
    train(parse_args())
