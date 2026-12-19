"""Draws the charts in outputs/charts/ from outputs/results.json (run after run_local.py)."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")
os.makedirs(CH, exist_ok=True)

# Reference palette (light mode), fixed slot order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BASE = "#b9b8b2"      # neutral for business baselines

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
    "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})

R = json.load(open(os.path.join(OUT, "results.json")))
P = json.load(open(os.path.join(HERE, "data", "processed", "demand_params.json")))
S = {s["policy"]: s for s in R["summary"]}
dp_total = S["DP benchmark (knows true demand)"]["total"]
list_total = S["List price (fixed)"]["total"]
deployed_label = R["deployed_model"]["policy"]


def save(fig, name):
    fig.savefig(os.path.join(CH, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# 1. Data: observed weekly units and the fitted demand curve ---------------------------
weeks = np.arange(1, len(P["base_weekly_demand"]) + 1)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.bar(weeks, P["observed_weekly_units"], color=BLUE, width=0.62, label="Units sold (UCI data)")
ax.plot(weeks, P["base_weekly_demand"], color=ORANGE, lw=2, marker="o", ms=5,
        label=f"Fitted demand at list price GBP {P['list_price']:.2f}")
ax.set_xticks(weeks, [f"W{w}" for w in weeks])
ax.set_ylabel("Units per week")
ax.set_title("Paper Chain Kit 50's Christmas: Sept to Dec 2011")
ax.legend(loc="upper left")
ax.text(0.02, 0.74, f"price elasticity {P['elasticity']:.2f} (s.e. {P['elasticity_se']:.2f})",
        transform=ax.transAxes, ha="left", va="top", color=INK2, fontsize=10)
save(fig, "data_demand.png")

# 2. Training curves ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
names = list(R["curves"].keys())
labels = {names[0]: "v1: assignment defaults", names[1]: "v2: tuned"}
if len(names) > 2 and names[2] != names[1]:
    labels[names[2]] = "v3: tuned + stability penalty"
cols = [BASE, BLUE, AQUA]
for (n, lab), c in zip(labels.items(), cols):
    cur = R["curves"][n]
    ax.plot([r["episode"] / 1000 for r in cur], [r["val_total"] / 1000 for r in cur], color=c, lw=2, label=lab)
ax.axhline(dp_total / 1000, color=INK2, lw=1, ls="--")
ax.text(200, dp_total / 1000 - 0.12, "DP benchmark", va="top", color=INK2, fontsize=9)
ax.axhline(list_total / 1000, color=ORANGE, lw=1, ls="--")
ax.text(160, list_total / 1000 + 0.12, "List price", va="bottom", color=INK2, fontsize=9)
ax.set_xlabel("Training episodes (thousands of simulated seasons)")
ax.set_ylabel("Validation revenue, GBP k / season")
ax.set_title("Greedy-policy value during training (as logged to CloudWatch)")
ax.legend(loc="lower right")
save(fig, "training_curves.png")

# 3. Tuning trials -------------------------------------------------------------------
tr = list(csv.DictReader(open(os.path.join(OUT, "tuning_trials.csv"))))
tune = sorted([t for t in tr if t["name"].startswith("tune")], key=lambda t: -float(t["val_total"]))
v1 = next(t for t in tr if t["name"].startswith("v1"))
fig, ax = plt.subplots(figsize=(7.2, 3.6))
al = np.array([float(t["alpha"]) for t in tune]); vals = np.array([float(t["val_total"]) / 1000 for t in tune])
ax.scatter(al[1:], vals[1:], s=46, color="#9cc0ec", edgecolor=SURF, linewidth=1.5, zorder=3, label="tuning trial")
ax.scatter(al[:1], vals[:1], s=80, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=4, label="best trial")
ax.scatter([float(v1["alpha"])], [float(v1["val_total"]) / 1000], s=60, color=BASE, marker="D", edgecolor=SURF, zorder=4,
           label="v1 assignment defaults")
ax.axhline(list_total / 1000, color=ORANGE, lw=1, ls="--")
ax.text(0.0105, list_total / 1000 + 0.15, "list price", color=INK2, fontsize=9)
ax.set_xscale("log")
ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
ax.set_xlabel("Learning rate alpha (log scale)")
ax.set_ylabel("Validation revenue, GBP k / season")
b = tune[0]
ax.set_title("Hyperparameter search: the learning rate matters most")
ax.text(0.98, 0.04, f"{len(tune)} trials x 60k episodes. Best: alpha {float(b['alpha']):.2f}, gamma {float(b['gamma']):.2f},\n"
        f"exploration decays over {100 * float(b['epsilon_decay_frac']):.0f}% of training, {b['inv_buckets']} stock buckets",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK2)
ax.legend(loc="upper left", fontsize=9)
save(fig, "tuning_trials.png")

# 4. Test comparison ----------------------------------------------------------------
order = ["List price (fixed)", next(k for k in S if k.startswith("Best fixed")), "Markdown rule",
         "Q-learning v1 (assignment defaults)", "Q-learning v2 (tuned)"]
order += [k for k in S if k.startswith("Q-learning v3")] + ["DP benchmark (knows true demand)"]
short = {"List price (fixed)": "List price", "Markdown rule": "Markdown rule",
         "Q-learning v1 (assignment defaults)": "RL v1 (defaults)", "Q-learning v2 (tuned)": "RL v2 (tuned)",
         "DP benchmark (knows true demand)": "DP benchmark"}
fig, ax = plt.subplots(figsize=(7.6, 4.2))
y = np.arange(len(order))[::-1]
ylabels = []
for yi, k in zip(y, order):
    s = S[k]
    lab = short.get(k, k.replace("Best fixed price", "Best fixed").replace("Q-learning v3 (penalty", "RL v3 (pen.").replace(")", ")"))
    c = BLUE if k == deployed_label else ("#9cc0ec" if k.startswith("Q-learning") else (INK2 if k.startswith("DP") else BASE))
    v = s["vs_list_pct"]
    ax.barh(yi, v, color=c, height=0.66)
    ax.text(v + (0.2 if v >= 0 else -0.2), yi, f"{v:+.1f}%  (£{s['total'] / 1000:.1f}k)", va="center",
            ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    ylabels.append((yi, lab + ("  [deployed]" if k == deployed_label else "")))
ax.set_xlim(-12, 12.5)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks([a for a, _ in ylabels], [b for _, b in ylabels], fontsize=10)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Revenue + salvage per season vs. fixed list price, % (mean of 1,000 test seasons)")
ax.set_title("Held-out test: tuned RL beats every rule a pricing team would use")
ax.spines["left"].set_visible(False)
ax.grid(axis="y", visible=False)
save(fig, "test_comparison.png")

# 5. Operational metrics: sell-through and price changes --------------------------------
ops = ["List price (fixed)", "Markdown rule", "Q-learning v2 (tuned)"] + [k for k in S if k.startswith("Q-learning v3")] + ["DP benchmark (knows true demand)"]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
lbl = [short.get(k, k.replace("Q-learning v3 (penalty", "RL v3 pen.").rstrip(")")) for k in ops]
for ax, key, title, fmt in [(axes[0], "leftover", "Units left at season end", "{:,.0f}"),
                            (axes[1], "price_changes", "Price changes per 13-week season", "{:.1f}")]:
    v = [S[k][key] for k in ops]
    yy = np.arange(len(ops))[::-1]
    ax.barh(yy, v, color=[BLUE if k == deployed_label else BASE for k in ops], height=0.62)
    for yi, vi in zip(yy, v):
        ax.text(vi, yi, " " + fmt.format(vi), va="center", fontsize=9, color=INK)
    ax.set_yticks(yy, lbl, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, max(v) * 1.3)
fig.tight_layout()
save(fig, "operations.png")

# 6. Policy map --------------------------------------------------------------------
import sys  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "src"))
from pricing_env import Discretiser, PricingEnv  # noqa: E402
mdir = os.path.join(OUT, "model")
cfg = json.load(open(os.path.join(mdir, "model_config.json")))
Qd, Vd = np.load(os.path.join(mdir, "q_table.npy")), np.load(os.path.join(mdir, "visits.npy"))
penv = PricingEnv(P)
dd = Discretiser(penv, cfg["inv_buckets"], with_price=cfg["with_price"])
ratios = np.linspace(0.2, 2.0, 37)
pm = np.full((penv.n_traffic, len(ratios), penv.T), np.nan)
MIN_VISITS = 100
for tr_ in range(penv.n_traffic):
    for i, rr in enumerate(ratios):
        for t in range(penv.T):
            idx = dd.index(t, rr * penv.remaining_base[t], tr_, None if t == 0 else 4)   # price was at list last week
            if Vd[idx].sum() >= MIN_VISITS:
                pm[tr_, i, t] = penv.mults[int(np.argmax(Qd[idx]))]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
# diverging: orange (discount) - neutral gray (list) - blue (premium)
cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f6c3ad", "#e9e8e4", "#a9c8ef", BLUE])
cmap.set_bad(SURF)
for i, (ax, name) in enumerate(zip(axes, ["low", "normal", "high"])):
    im = ax.imshow(pm[i], origin="lower", aspect="auto", cmap=cmap, vmin=0.6, vmax=1.4,
                   extent=[0.5, pm.shape[2] + 0.5, ratios[0], ratios[-1]])
    ax.set_title(f"{name} traffic", fontsize=11)
    ax.set_xlabel("Week of season")
    ax.grid(False)
    ax.axhline(1.0, color=INK, lw=0.6, ls=":")
    ax.set_facecolor(SURF)
axes[0].set_ylabel("Stock / expected remaining demand")
cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
cb.set_label("Price vs list (x)")
fig.text(0.08, -0.06, f"Deployed model, price at list last week. Blank = state seen fewer than {MIN_VISITS} times in training (thin evidence).", fontsize=9, color=INK2)
fig.suptitle("Learned pricing policy: discount when overstocked, premium when scarce", x=0.08, ha="left",
             fontsize=13, fontweight="semibold", color=INK, y=1.02)
save(fig, "policy_map.png")

# 7. Example season --------------------------------------------------------------------
ex = R["examples"][0]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
for nm, c in [("List", BASE), ("Rule", ORANGE), ("RL", BLUE)]:
    d = ex[nm]
    axes[0].step(np.arange(1, len(d["prices"]) + 1), d["prices"], where="mid", color=c, lw=2, label=nm)
    axes[1].plot(np.arange(len(d["inventory"])), np.array(d["inventory"]) / 1000, color=c, lw=2, marker="o", ms=3, label=nm)
axes[0].set_title(f"Weekly price, {ex['label']} season", fontsize=11)
axes[0].set_ylabel("GBP")
axes[0].set_xlabel("Week")
axes[1].set_title("Stock on hand (k units)", fontsize=11)
axes[1].set_xlabel("Week")
axes[0].legend()
fig.tight_layout()
save(fig, "example_season.png")

# 8. Robustness ----------------------------------------------------------------------
rob = R["robustness"]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
x = np.arange(len(rob))
w = 0.26
for j, (key, lab, c) in enumerate([("list", "List price", BASE), ("rule", "Markdown rule", ORANGE), ("rl", "RL (deployed)", BLUE)]):
    v = [100 * r[key] / r["dp_true"] for r in rob]
    ax.bar(x + (j - 1) * (w + 0.02), v, width=w, color=c, label=lab)
for xi, r in zip(x, rob):
    ax.text(xi + (w + 0.02), 100 * r["rl"] / r["dp_true"] + 0.3, f"{100 * r['rl'] / r['dp_true']:.0f}%", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(x, [r["scenario"] for r in rob], fontsize=9)
ax.set_ylim(80, 102)
ax.set_ylabel("% of best achievable (DP on true demand)")
ax.set_title("Robustness: RL keeps its lead when real demand differs from the model")
ax.legend(loc="lower left", ncol=3)
save(fig, "robustness.png")
