"""SageMaker endpoint handler (PyTorch serving container): weekly order recommendation per store.

Request (JSON). week is 1-52; any store fields left out get neutral defaults.
{
  "week": 22,
  "stores": [
    {"store_id": 0, "on_hand": 410, "on_order_A": 260, "on_order_B": 0,
     "recent_sales": [231, 248, 260, 255], "stockout_weeks_last4": 1,
     "late_rate_A": 0.45, "late_rate_B": 0.0, "dc_rationing": 0.8,
     "ytd_sold": 4300, "ytd_demand": 4420},
    ...
  ]
}
Response: for each store the base-stock target, the RL residual, the final order-up-to target and the
order split between supplier A and supplier B (units).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inventory_env import STORES, WEEKS, build_obs, residual_to_order  # noqa: E402
from ppo import ActorCritic  # noqa: E402


def model_fn(model_dir):
    with open(os.path.join(model_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = ActorCritic(cfg["obs_dim"], 2, cfg["hidden"])
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu"))
    model.eval()
    fc = cfg["forecast"]
    mu, season = np.array(fc["mu"]), np.array(fc["season"])
    return dict(model=model, cfg=cfg, mu=mu, fc=mu[None, :] * season[:, None])


def input_fn(body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError("send application/json")
    return json.loads(body)


def predict_fn(req, m):
    t = int(req["week"]) - 1
    fc, mu = m["fc"], m["mu"]
    fc_ext = np.vstack([fc, fc[:4]])
    rows = []
    for s in req["stores"]:
        i = int(s["store_id"])
        recent = s.get("recent_sales") or [fc[max(t - 1, 0), i]]
        k = len(recent)
        rfc = fc[max(0, t - k):t, i].mean() if t > 0 else fc[0, i]
        f = fc_ext[t:t + 3, i].mean()
        sold, dem = s.get("ytd_sold", 0.0), s.get("ytd_demand", 0.0)
        obs = build_obs(t, np.array([s.get("on_hand", 0.0)]), np.array([s.get("on_order_A", 0.0)]),
                        np.array([s.get("on_order_B", 0.0)]), np.array([f]), np.array([fc[t, i]]), np.array([mu[i]]),
                        np.array([np.mean(recent)]), np.array([rfc]), np.array([s.get("stockout_weeks_last4", 0) / 4]),
                        np.array([s.get("late_rate_A", 0.0)]), np.array([s.get("late_rate_B", 0.0)]),
                        np.array([s.get("dc_rationing", 1.0)]), np.array([sold]), np.array([dem]))
        # build_obs takes the small-store flag by column position: patch it for this store id
        obs[..., 15] = STORES[i][3]
        rows.append((i, obs[0], f, s))
    X = torch.as_tensor(np.stack([r[1] for r in rows]))
    with torch.no_grad():
        a = m["model"].pi(X).numpy()
        v = m["model"].value(X).numpy()
    out = []
    for (i, _, f, s), ai, vi in zip(rows, a, v):
        ip = s.get("on_hand", 0.0) + s.get("on_order_A", 0.0) + s.get("on_order_B", 0.0)
        ctx = dict(f=np.array(f), ip=np.array(ip))
        target, b, delta = residual_to_order(ai, ctx, m["cfg"]["base_cover"])
        qty = max(0.0, round(float(target) - ip))
        qB = round(qty * float(b))
        out.append(dict(store_id=i, store=STORES[i][0], forecast_next_3wk_avg=round(float(f), 1),
                        base_stock_target=round(m["cfg"]["base_cover"] * float(f)), residual_delta=round(float(delta), 3),
                        order_up_to=round(float(target)), order_total=int(qty), order_supplier_A=int(qty - qB),
                        order_supplier_B=int(qB), supplier_B_share=round(float(b), 3), value_estimate=round(float(vi), 3)))
    return dict(week=t + 1, recommendations=out)


def output_fn(pred, accept="application/json"):
    return json.dumps(pred), "application/json"


if __name__ == "__main__":  # local test: python src/inference.py outputs/models/ppo_v2
    m = model_fn(sys.argv[1] if len(sys.argv) > 1 else "outputs/models/ppo_v2")
    req = {"week": 22, "stores": [
        {"store_id": 0, "on_hand": 410, "on_order_A": 260, "recent_sales": [231, 248, 260, 255],
         "stockout_weeks_last4": 1, "late_rate_A": 0.45, "dc_rationing": 0.8, "ytd_sold": 4300, "ytd_demand": 4420},
        {"store_id": 5, "on_hand": 60, "on_order_A": 40, "recent_sales": [36, 41, 39, 44],
         "late_rate_A": 0.45, "ytd_sold": 700, "ytd_demand": 718}]}
    print(output_fn(predict_fn(input_fn(json.dumps(req)), m))[0])
