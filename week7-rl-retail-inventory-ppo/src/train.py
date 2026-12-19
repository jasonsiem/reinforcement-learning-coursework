"""SageMaker entry point (PyTorch container, script mode): train the PPO inventory agent.

SageMaker copies the S3 "training" channel to /opt/ml/input/data/training (sim_params.json lives there),
passes every hyperparameter as a --flag, and uploads /opt/ml/model as model.tar.gz when the job ends.
Metrics are printed as `name=value;` lines; the notebook's metric_definitions turn them into CloudWatch metrics.

Local run (same code):
    python src/train.py --train data --model-dir outputs/models/ppo_v2
    python src/train.py --train data --model-dir outputs/models/ppo_v1 --learning-rate 0.01 --gamma 0.95 \
        --epsilon 1.0 --fairness 0 --domain-randomization 0

Hyperparameters (the assignment's three, mapped to PPO):
    learning_rate  Adam step size                         v1 0.01   -> v2 0.0003
    gamma          discount factor                         v1 0.95   -> v2 0.99
    epsilon        initial exploration noise (action std)  v1 1.0    -> v2 0.3   (PPO also has clip = 0.2)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inventory_env import (B_FLOOR, FILL_FLOOR, OBS_DIM, OBS_NAMES, MAX_DELTA, MU_REF, WEEKS,  # noqa: E402
                           InventorySim, WorldParams, draw_episodes, evaluate, residual_to_order,
                           tune_base_stock)
from ppo import ActorCritic, RewardShaper, gae, ppo_update  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=300, help="PPO iterations (each = envs x 52 weeks x 6 stores)")
    ap.add_argument("--envs", type=int, default=64, help="simulated years per iteration")
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--lr-anneal", type=int, default=1, help="1 = linear decay of the learning rate to 0")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--epsilon", type=float, default=0.3, help="initial exploration std of the Gaussian policy")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--fairness", type=int, default=1, help="1 = small-store weights + Lagrangian floors")
    ap.add_argument("--lambda-lr", type=float, default=20.0)
    ap.add_argument("--constraint-estimate", default="deterministic", choices=["sampled", "mean", "deterministic"],
                    help="how the Lagrange update measures the constraints: noisy samples, mean action on the training "
                         "worlds, or a 32-year deterministic check in a normal year (= how the policy is deployed)")
    ap.add_argument("--domain-randomization", type=int, default=1)
    ap.add_argument("--base-cover", type=float, default=0.0, help="0 = tune base-stock cover in the simulator")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-years", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAINING", "data"))
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "outputs/models/ppo"))
    argv = [a.replace("_", "-") if a.startswith("--") else a for a in (sys.argv[1:] if argv is None else argv)]
    return ap.parse_args(argv)


def make_ppo_policy(model, base_cover):
    """Deterministic policy (mean action) in the (obs, ctx) -> (target, b, delta) interface."""
    def pol(obs, ctx):
        with torch.no_grad():
            a = model.pi(torch.as_tensor(obs)).numpy()
        return residual_to_order(a, ctx, base_cover)
    return pol


def validate(p_cal, model, base_cover, years):
    pol = make_ppo_policy(model, base_cover)
    n = evaluate(p_cal, p_cal, pol, "", seed=40_000, E=years)
    s = evaluate(p_cal, p_cal, pol, "", seed=41_000, E=years, stress=True)
    return n, s


def train(args):
    t0 = time.time()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    p_cal = WorldParams.load(os.path.join(args.train, "sim_params.json"))

    if args.base_cover > 0:
        base_cover, tuning = args.base_cover, []
    else:
        base_cover, tuning = tune_base_stock(p_cal)
    print(f"base_cover={base_cover};", flush=True)

    model = ActorCritic(OBS_DIM, 2, args.hidden, math.log(args.epsilon))
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5)
    shaper = RewardShaper(bool(args.fairness), lambda_lr=args.lambda_lr)
    E, n, T = args.envs, len(p_cal.mu), WEEKS
    curve, best = [], dict(score=float("inf"))
    os.makedirs(args.model_dir, exist_ok=True)

    for it in range(1, args.iterations + 1):
        if args.lr_anneal:
            for g in opt.param_groups:
                g["lr"] = args.learning_rate * (1 - (it - 1) / args.iterations)
        ep = draw_episodes(p_cal, rng, E, randomize=bool(args.domain_randomization))
        sim = InventorySim(p_cal, ep)
        obs = sim.reset()
        B_obs = np.zeros((T, E, n, OBS_DIM), np.float32)
        B_act = np.zeros((T, E, n, 2), np.float32)
        B_logp = np.zeros((T, E, n), np.float32)
        B_val = np.zeros((T, E, n), np.float32)
        B_rew = np.zeros((T, E, n), np.float32)
        cost = np.zeros(E)
        sold = np.zeros((E, n)); dem = np.zeros((E, n)); qA = 0.0; qB = 0.0; qB_det = 0.0
        for t in range(T):
            with torch.no_grad():
                o = torch.as_tensor(obs)
                d = model.dist(o)
                a = d.sample()
                B_logp[t] = d.log_prob(a).sum(-1).numpy()
                b_mean = d.mean[..., 1].clamp(0, 1).numpy()
                B_val[t] = model.value(o).numpy()
            a = a.numpy()
            target, b, _ = residual_to_order(a, sim.ctx, base_cover)
            out, done = sim.step(target, b)
            B_obs[t], B_act[t], B_rew[t] = obs, a, shaper.reward(out)
            cost += out["cost"].sum(1)
            sold += out["sold"]; dem += out["demand"]; qA += out["qA"].sum(); qB += out["qB"].sum()
            qB_det += (b_mean * (out["qA"] + out["qB"])).sum()
            if not done:
                obs = sim.obs()
        adv, ret = gae(B_rew.reshape(T, -1), B_val.reshape(T, -1), args.gamma, args.gae_lambda)
        st = ppo_update(model, opt, B_obs.reshape(-1, OBS_DIM), B_act.reshape(-1, 2), B_logp.reshape(-1),
                        adv.reshape(-1), ret.reshape(-1), clip=args.clip, epochs=args.epochs,
                        minibatch=args.minibatch, ent_coef=args.ent_coef)
        fill_store = (sold / np.maximum(dem, 1)).mean(0)
        b_share = qB / max(qA + qB, 1)
        # Constraint is measured on the policy's MEAN action (what is deployed), not on the noisy samples:
        # exploration noise clipped at 0 inflates the sampled B share and hid a violation in the first v2 run.
        b_share_det = qB_det / max(qA + qB, 1)
        if args.fairness and args.constraint_estimate == "deterministic":
            chk = evaluate(p_cal, p_cal, make_ppo_policy(model, base_cover), "", seed=42_000, E=32)
            shaper.update(np.array(chk["fill_by_store"]), chk["supplierB_share"])
        else:
            shaper.update(fill_store, b_share_det if args.constraint_estimate == "mean" else b_share)
        row = dict(iteration=it, samples=it * E * T * n, train_reward=float(B_rew.sum((0, 2)).mean()),
                   train_cost=float(cost.mean()), train_fill_min=float(fill_store.min()), train_supB=float(b_share), train_supB_mean_action=float(b_share_det),
                   lambda_B=shaper.lam_B, lambda_fill_max=float(shaper.lam_fill.max()),
                   action_std=float(model.log_std.detach().exp().mean()), **{k: float(v) for k, v in st.items()})
        if it % args.eval_every == 0 or it == args.iterations:
            vn, vs = validate(p_cal, model, base_cover, args.eval_years)
            row.update(val_cost=vn["total_cost"], val_fill=vn["fill_rate"], val_worst_fill=vn["worst_store_fill"],
                       val_supB=vn["supplierB_share"], val_stress_cost=vs["total_cost"])
            ok = (not args.fairness) or (vn["supplierB_share"] >= B_FLOOR - 0.01 and vn["worst_store_fill"] >= FILL_FLOOR)
            score = vn["total_cost"] + 0.25 * vs["total_cost"] + (0 if ok else 1e6)
            if score < best["score"]:
                best = dict(score=score, iteration=it)
                torch.save(model.state_dict(), os.path.join(args.model_dir, "model.pt"))
            print(" ".join(f"{k}={v:.5g};" for k, v in row.items() if k in (
                "iteration", "train_reward", "train_cost", "val_cost", "val_fill", "val_worst_fill", "val_supB",
                "val_stress_cost", "lambda_B", "approx_kl", "action_std")), flush=True)
        curve.append(row)

    torch.save(model.state_dict(), os.path.join(args.model_dir, "model_final.pt"))
    cfg = dict(obs_names=OBS_NAMES, obs_dim=OBS_DIM, hidden=args.hidden, base_cover=base_cover, max_delta=MAX_DELTA,
               mu_ref=MU_REF, forecast=p_cal.to_dict(), hyperparameters=vars(args), best_iteration=best.get("iteration"),
               lambda_B=shaper.lam_B, lambda_fill=shaper.lam_fill.tolist(), base_stock_tuning=tuning,
               runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(args.model_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    keys = sorted({k for r in curve for k in r}, key=lambda k: list(curve[-1]).index(k) if k in curve[-1] else 99)
    with open(os.path.join(args.model_dir, "training_curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(curve)
    print(f"best_iteration={best.get('iteration')}; runtime_s={cfg['runtime_s']};", flush=True)
    # copy the inference code next to the model so the endpoint can load it from model.tar.gz
    code_dir = os.path.join(args.model_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for fn in ("inference.py", "inventory_env.py", "ppo.py"):
        with open(os.path.join(here, fn), encoding="utf-8") as src, \
                open(os.path.join(code_dir, fn), "w", encoding="utf-8") as dst:
            dst.write(src.read())
    return cfg


if __name__ == "__main__":
    train(parse_args())
