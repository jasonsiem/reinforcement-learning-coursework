"""Step 3: evaluate every trained model on HELD-OUT true-world years and draw the charts.

The agents were trained in the CALIBRATED simulator (fitted from 2 years of sales). Here they are tested in the
TRUE world they never saw: 200 normal years and 200 stress years (+60% demand weeks 18-29, supplier A only 40%
on time weeks 20-31), with common random numbers so every policy faces the identical years.

    python evaluate.py          -> outputs/results.json + outputs/charts/*.png
"""
import csv
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from inventory_env import (B_FLOOR, FILL_FLOOR, OBS_DIM, STORES, WEEKS, InventoryEnv, WorldParams,  # noqa: E402
                           base_stock_policy, evaluate, heuristic, legacy_policy, run_policy, summarise,
                           true_params, tune_base_stock)
from ppo import ActorCritic  # noqa: E402
from train import make_ppo_policy  # noqa: E402

OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")
MODELS = [("PPO v1 (assignment defaults)", "ppo_v1"), ("PPO v2 cost-only", "ppo_v2_cost"),
          ("PPO v2 + fairness", "ppo_v2"), ("PPO v3 final", "ppo_v3")]
FINAL, FINAL_TAG = "PPO v3 final", "ppo_v3"
COL = {"Legacy min/max": "#9AA5B1", "Tuned base-stock": "#257de0", "Base-stock + 15% B": "#6a4ce2",
       "PPO v1 (assignment defaults)": "#f2a600", "PPO v2 cost-only": "#f47230", "PPO v2 + fairness": "#ee7fac",
       "PPO v3 final": "#00b894"}
TEST_SEED, TEST_YEARS = 10_000, 200


def load(tag):
    d = os.path.join(OUT, "models", tag)
    with open(os.path.join(d, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    m = ActorCritic(OBS_DIM, 2, cfg["hidden"])
    m.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu"))
    m.eval()
    with open(os.path.join(d, "training_curve.csv"), encoding="utf-8") as f:
        curve = [{k: (float(v) if v not in ("", None) else None) for k, v in r.items()} for r in csv.DictReader(f)]
    return m, cfg, curve


def paired(a, b):
    """Mean and 95% CI of the per-year cost difference a - b (same years => paired test)."""
    d = np.array(a["cost_per_year"]) - np.array(b["cost_per_year"])
    return dict(mean=float(d.mean()), ci95=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))),
                share_years_better=float((d < 0).mean()))


def main():
    os.makedirs(CH, exist_ok=True)
    p_cal = WorldParams.load(os.path.join(HERE, "data", "sim_params.json"))
    tw = true_params()
    cover, tuning = tune_base_stock(p_cal)
    cover15, _ = tune_base_stock(p_cal, b_share=B_FLOOR)
    pols = [("Legacy min/max", heuristic(legacy_policy)),
            ("Tuned base-stock", heuristic(base_stock_policy(cover))),
            ("Base-stock + 15% B", heuristic(base_stock_policy(cover15, B_FLOOR)))]
    curves, cfgs = {}, {}
    for label, tag in MODELS:
        m, cfg, curve = load(tag)
        pols.append((label, make_ppo_policy(m, cfg["base_cover"])))
        curves[label], cfgs[label] = curve, cfg
    R = dict(base_stock_cover=cover, base_stock_cover_with_B_floor=cover15, base_stock_tuning=tuning,
             test=dict(years=TEST_YEARS, seed=TEST_SEED, world="true (held out)"),
             calibration=json.load(open(os.path.join(HERE, "data", "sim_params.json"), encoding="utf-8"))["calibration"],
             models={k: dict(hyperparameters=v["hyperparameters"], best_iteration=v["best_iteration"],
                             lambda_B_final=v["lambda_B"], runtime_s=v["runtime_s"]) for k, v in cfgs.items()})
    R["base_stock_validation_cost"] = evaluate(p_cal, p_cal, heuristic(base_stock_policy(cover)), "", seed=40_000,
                                               E=100)["total_cost"]
    R["test_normal"] = [evaluate(tw, p_cal, p, n, seed=TEST_SEED, E=TEST_YEARS) for n, p in pols]
    R["test_stress"] = [evaluate(tw, p_cal, p, n, seed=TEST_SEED, E=TEST_YEARS, stress=True) for n, p in pols]
    by = {k: {r["policy"]: r for r in R[k]} for k in ("test_normal", "test_stress")}
    R["paired_vs_base_stock"] = {k: {n: paired(by[k][n], by[k]["Tuned base-stock"]) for n in by[k]
                                     if n != "Tuned base-stock"} for k in by}
    R["paired_vs_base_stock_B15"] = {k: paired(by[k][FINAL], by[k]["Base-stock + 15% B"]) for k in by}
    # week 6 reference (tabular Q-learning), if the folder is next to this one
    w6 = os.path.join(HERE, "..", "week6-rl-retail-inventory-plan", "outputs", "results.json")
    if os.path.exists(w6):
        w = json.load(open(w6, encoding="utf-8"))
        R["week6_reference"] = [dict(policy=r["policy"], total_cost=r["total_cost"], fill_rate=r["fill_rate"],
                                     stress_cost=s["total_cost"]) for r, s in zip(w["test_normal"], w["test_stress"])]

    # behaviour trace in the stress year (what does the agent DO differently?)
    m2, cfg2, _ = load(FINAL_TAG)
    _, tr = run_policy(tw, p_cal, make_ppo_policy(m2, cfg2["base_cover"]), TEST_SEED, TEST_YEARS, stress=True, trace=True)
    _, trb = run_policy(tw, p_cal, heuristic(base_stock_policy(cover)), TEST_SEED, TEST_YEARS, stress=True, trace=True)
    R["stress_trace"] = dict(delta=np.array(tr["delta"]).tolist(), b=np.array(tr["b"]).tolist(),
                             cover_ppo=np.array(tr["cover"]).tolist(), cover_bs=np.array(trb["cover"]).tolist(),
                             lost_ppo=np.array(tr["lost"]).sum(1).tolist(), lost_bs=np.array(trb["lost"]).sum(1).tolist(),
                             demand=np.array(tr["demand"]).sum(1).tolist())
    _, trn = run_policy(tw, p_cal, make_ppo_policy(m2, cfg2["base_cover"]), TEST_SEED, TEST_YEARS, trace=True)
    R["normal_trace"] = dict(delta=np.array(trn["delta"]).tolist(), b=np.array(trn["b"]).tolist())

    # environment + endpoint checks
    if InventoryEnv is not None:
        from gymnasium.utils.env_checker import check_env
        env = InventoryEnv(p_cal, p_cal, base_cover=cover)
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=1)
        tot, done = 0.0, False
        while not done:
            obs, r, done, _, info = env.step(np.zeros((len(STORES), 2), np.float32))
            tot += r
        R["gym_check"] = dict(passed=True, zero_action_episode_cost=round(-tot * 1000, 1))
    import inference
    m = inference.model_fn(os.path.join(OUT, "models", FINAL_TAG))
    req = json.dumps({"week": 22, "stores": [
        {"store_id": 0, "on_hand": 410, "on_order_A": 260, "recent_sales": [231, 248, 260, 255],
         "stockout_weeks_last4": 1, "late_rate_A": 0.45, "dc_rationing": 0.8, "ytd_sold": 4300, "ytd_demand": 4420},
        {"store_id": 5, "on_hand": 60, "on_order_A": 40, "recent_sales": [36, 41, 39, 44],
         "late_rate_A": 0.45, "ytd_sold": 700, "ytd_demand": 718}]})
    R["sample_inference"] = dict(request=json.loads(req), response=inference.predict_fn(inference.input_fn(req), m))
    R["curves"] = {k: [{kk: r[kk] for kk in ("iteration", "train_reward", "train_cost", "val_cost", "val_stress_cost",
                                             "val_supB", "val_worst_fill", "lambda_B", "train_supB", "action_std",
                                             "approx_kl") if kk in r} for r in v] for k, v in curves.items()}

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    charts(R)
    print(f"\n{'policy':30s} {'normal $':>9s} {'stress $':>9s} {'fill':>6s} {'worst':>6s} {'stressFill':>10s} {'B':>5s}")
    for a, b in zip(R["test_normal"], R["test_stress"]):
        print(f"{a['policy']:30s} {a['total_cost']:9,.0f} {b['total_cost']:9,.0f} {a['fill_rate']:6.3f} "
              f"{a['worst_store_fill']:6.3f} {b['fill_rate']:10.3f} {a['supplierB_share']:5.2f}")
    print(json.dumps(R["paired_vs_base_stock"], indent=1))
    print(json.dumps(R["paired_vs_base_stock_B15"], indent=1))


# ----------------------------------------------------------------------------- charts
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#B0B0B0", "axes.labelcolor": "#444",
                         "xtick.color": "#555", "ytick.color": "#555", "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#E6E6E6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "text.color": "#222", "axes.titleweight": "bold", "axes.titlesize": 12.5})
    return plt


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(CH, name), dpi=180)


def smooth(y, k=5):
    y = np.asarray(y, float)
    out = np.convolve(np.r_[np.full(k - 1, y[0]), y], np.ones(k) / k, "valid")
    return out


def charts(R):
    plt = style()

    # 1 reward history (the assignment's 'Reward Over Time' plot)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, c in R["curves"].items():
        x = [r["iteration"] for r in c]
        y = [r["train_reward"] for r in c]
        ax.plot(x, y, color=COL[lab], lw=0.8, alpha=0.25)
        ax.plot(x, smooth(y, 9), color=COL[lab], lw=2, label=lab)
    ax.set_xlabel("PPO iteration (64 simulated years each)")
    ax.set_ylabel("Shaped reward per store-year")
    ax.set_title("Reward over time (training, calibrated simulator)", loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    save(fig, "reward_history.png")
    plt.close(fig)

    # 2 validation cost (deterministic policy) vs tuned base-stock
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, c in R["curves"].items():
        pts = [(r["iteration"], r["val_cost"] / 1000) for r in c if r.get("val_cost")]
        ax.plot(*zip(*pts), color=COL[lab], lw=2, marker="o", ms=3.5, label=lab)
    bs_v = R["base_stock_validation_cost"]
    ax.axhline(bs_v / 1000, color=COL["Tuned base-stock"], ls="--", lw=1.4)
    ax.text(ax.get_xlim()[1], bs_v / 1000, "  tuned\n  base-stock", va="center", fontsize=9, color="#444")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Validation cost per year ($000)")
    ax.set_title("Validation cost during training (100 fixed simulator years)", loc="left")
    ax.legend(frameon=False, fontsize=9.5)
    lo = min(r["val_cost"] for c in R["curves"].values() for r in c if r.get("val_cost")) / 1000
    ax.set_ylim(max(0, lo - 5), min(lo + 60, ax.get_ylim()[1]))
    save(fig, "validation_cost.png")
    plt.close(fig)

    # 3b the constraint-measurement fix (challenge): deployed B share during training, 3 attempts
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for tag, lab, col in (("ppo_v2_attempt1_sampled", "1: noisy sampled actions", "#9AA5B1"),
                          ("ppo_v2_attempt2_mean", "2: mean action, training worlds", "#f2a600"),
                          (FINAL_TAG, "3: deterministic normal-year check", COL[FINAL])):
        p = os.path.join(OUT, "models", tag, "training_curve.csv")
        if not os.path.exists(p):
            continue
        rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("val_supB")]
        ax.plot([int(r["iteration"]) for r in rows], [float(r["val_supB"]) * 100 for r in rows], color=col, lw=2,
                marker="o", ms=3, label=lab)
    ax.axhline(B_FLOOR * 100, color="#444", ls="--", lw=1.2)
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Supplier-B share, deployed policy (%)")
    ax.set_title("How the Lagrange update measures the constraint", loc="left")
    ax.legend(frameon=False, fontsize=9, title="Constraint measured on", title_fontsize=9)
    save(fig, "constraint_fix.png")
    plt.close(fig)

    # 4 cost comparison, normal vs stress
    show = [r["policy"] for r in R["test_normal"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=False)
    for ax, key, title in ((axes[0], "test_normal", "Normal year"), (axes[1], "test_stress", "Stress year")):
        rs = R[key]
        y = np.arange(len(rs))[::-1]
        ax.barh(y, [r["total_cost"] / 1000 for r in rs], xerr=[r["total_cost_ci95"] / 1000 for r in rs], height=0.66,
                color=[COL[r["policy"]] for r in rs], edgecolor="white", linewidth=2, capsize=2.5,
                error_kw=dict(ecolor="#555", lw=1))
        for yi, r in zip(y, rs):
            ax.text(r["total_cost"] / 1000 + r["total_cost_ci95"] / 1000 + 2, yi, f"${r['total_cost'] / 1000:,.1f}k",
                    va="center", fontsize=9, color="#222")
        ax.set_yticks(y, [r["policy"] for r in rs] if ax is axes[0] else [""] * len(rs), fontsize=9.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Annual cost, 6 stores ($000), 200 held-out years")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlim(0, max(r["total_cost"] for r in rs) / 1000 * 1.22)
    save(fig, "cost_comparison.png")
    plt.close(fig)

    # 5 fill by store (normal + stress), base-stock vs PPO v2 fair vs legacy
    sn = [s[0] for s in STORES]
    pick = ["Legacy min/max", "Tuned base-stock", "PPO v1 (assignment defaults)", FINAL]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "test_normal", "Normal year"), (axes[1], "test_stress", "Stress year")):
        xs = np.arange(len(sn))
        for k, p in enumerate(pick):
            r = next(x for x in R[key] if x["policy"] == p)
            ax.bar(xs + (k - 1.5) * 0.2, np.array(r["fill_by_store"]) * 100, 0.19, color=COL[p], label=p,
                   edgecolor="white", linewidth=1)
        ax.axhline(FILL_FLOOR * 100, color="#444", ls="--", lw=1)
        ax.set_ylim(60, 100.5)
        ax.set_xticks(xs, [s.replace(" ", "\n", 1) for s in sn], fontsize=8.5)
        ax.set_title(f"Fill rate by store, {title.lower()}", loc="left")
    axes[0].set_ylabel("Fill rate (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.2)
    axes[1].text(5.6, FILL_FLOOR * 100 + 0.4, "97% floor", ha="right", fontsize=8.5, color="#444")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(CH, "fill_by_store.png"), dpi=180)
    plt.close(fig)

    # 6 behaviour in the stress year
    st = R["stress_trace"]
    w = np.arange(1, WEEKS + 1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True)
    for a in (a1, a2):
        a.axvspan(19, 30, color="#f47230", alpha=0.08, lw=0)
        a.axvspan(21, 32, color="#6a4ce2", alpha=0.07, lw=0)
    a1.plot(w, np.mean(st["cover_bs"], 1), color=COL["Tuned base-stock"], lw=2, label="Tuned base-stock")
    a1.plot(w, np.mean(st["cover_ppo"], 1), color=COL[FINAL], lw=2, label=FINAL)
    a1.set_ylabel("Order-up-to\n(weeks of cover)")
    a1.set_title("What the agent does in the stress year (avg. of 6 stores, 200 years)", loc="left")
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.text(19.3, a1.get_ylim()[1], "demand +60%", va="top", fontsize=8.5, color="#a04000")
    a2.plot(w, np.array(st["b"]).mean(1) * 100, color=COL[FINAL], lw=2, label="stress year")
    a2.plot(w, np.array(R["normal_trace"]["b"]).mean(1) * 100, color=COL[FINAL], lw=1.5, ls=":",
            label="same agent, normal year")
    a2.set_ylabel("Avg. split chosen\nfor supplier B (%)")
    a2.set_xlabel("Week")
    a2.legend(frameon=False, fontsize=9, loc="upper left")
    a2.text(21.3, a2.get_ylim()[1], "supplier A 40% on time", va="top", fontsize=8.5, color="#4a2fb0")
    save(fig, "stress_behaviour.png")
    plt.close(fig)

    # 7 cost components (stacked, normal year)
    comps = [("short", "Lost sales", "#ec4647"), ("hold", "Holding", "#257de0"), ("order", "Ordering", "#9AA5B1"),
             ("premium", "Supplier-B premium", "#6a4ce2"), ("over", "Overflow", "#f2a600")]
    rs = [r for r in R["test_normal"] if r["policy"] != "Legacy min/max"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    y = np.arange(len(rs))[::-1]
    left = np.zeros(len(rs))
    for k, lab, col in comps:
        v = np.array([r["cost_components"][k] for r in rs]) / 1000
        ax.barh(y, v, left=left, color=col, label=lab, height=0.62, edgecolor="white", linewidth=2)
        left += v
    ax.set_yticks(y, [r["policy"] for r in rs], fontsize=9.5)
    ax.set_xlabel("Annual cost ($000), normal year")
    ax.set_title("Where the money goes", loc="left")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.17))
    save(fig, "cost_components.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
