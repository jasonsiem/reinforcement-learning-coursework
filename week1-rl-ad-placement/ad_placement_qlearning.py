"""
Week 1 Assignment - Q-Learning for Ad Placement Optimization
=============================================================

Scenario
--------
A digital-advertising platform must decide, in real time, which ad to show in a
single ad slot each time a user loads a page. An RL agent observes the user's
profile (segment) and their current engagement level, picks an ad, and learns
from whether the user clicks, keeps browsing, or bounces.

The environment follows the Gym/Gymnasium API (reset / step, discrete
observation_space / action_space). If `gymnasium` is installed it is used as the
base class; otherwise a tiny stand-in for `spaces.Discrete` is used so the
script runs with only NumPy + Matplotlib.

Run:
    python ad_placement_qlearning.py            # train, evaluate, write outputs
    python ad_placement_qlearning.py --episodes 50000 --seed 7

Outputs (written to ./outputs):
    training_log.csv, q_table.csv, learned_policy.csv, results.json,
    training_progress.png, q_table_heatmap.png, policy_comparison.png,
    console_output.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Optional Gymnasium support (falls back to a minimal Discrete space)
# ---------------------------------------------------------------------------
try:
    import gymnasium as gym
    from gymnasium import spaces

    BaseEnv = gym.Env
    GYM_BACKEND = f"gymnasium {gym.__version__}"
except ImportError:  # pragma: no cover - depends on local install
    BaseEnv = object
    GYM_BACKEND = "built-in Discrete space (gymnasium not installed)"

    class _Discrete:
        def __init__(self, n: int):
            self.n = n
            self._rng = np.random.default_rng()

        def seed(self, seed=None):
            self._rng = np.random.default_rng(seed)

        def sample(self) -> int:
            return int(self._rng.integers(self.n))

    class spaces:  # type: ignore[no-redef]
        Discrete = _Discrete


# ---------------------------------------------------------------------------
# 1. ENVIRONMENT
# ---------------------------------------------------------------------------
SEGMENTS = ["Tech Enthusiast", "Bargain Hunter", "Business Professional", "Fitness Fan"]
ENGAGEMENT = ["Low", "Medium", "High"]
ADS = ["Smartphone", "Flash Sale", "SaaS Software", "Running Shoes", "Travel Package"]

# Baseline click-through rate for each (segment, ad) at MEDIUM engagement.
BASE_CTR = np.array([
    #  Phone  Sale   SaaS   Shoes  Travel
    [0.12, 0.04, 0.05, 0.02, 0.04],  # Tech Enthusiast
    [0.03, 0.15, 0.01, 0.04, 0.05],  # Bargain Hunter
    [0.05, 0.02, 0.09, 0.02, 0.05],  # Business Professional
    [0.02, 0.05, 0.01, 0.14, 0.05],  # Fitness Fan
])
# Revenue the platform earns per click (cost-per-click payout, $).
REVENUE_PER_CLICK = np.array([1.5, 0.8, 2.5, 1.0, 3.0])
COST_PER_IMPRESSION = 0.10            # cost of serving one impression ($)
BOUNCE_PENALTY = 1.0                  # penalty when the user leaves the site
ENGAGEMENT_MULTIPLIER = np.array([0.5, 1.0, 1.6])  # CTR scaling by engagement
RELEVANCE_THRESHOLD = 0.06            # ad is "relevant" to a segment if CTR >= this
P_DISENGAGE = {True: 0.15, False: 0.50}  # chance a non-click lowers engagement
MAX_IMPRESSIONS = 30                  # session length cap (truncation)


class AdPlacementEnv(BaseEnv):
    """Gym-style ad placement environment.

    State  : (user segment, engagement level) -> 4 x 3 = 12 discrete states
    Action : which of 5 ads to show
    Reward : +revenue - impression cost on a click; -impression cost on no click;
             an extra -BOUNCE_PENALTY if the user abandons the session.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, seed: int | None = None):
        self.n_segments = len(SEGMENTS)
        self.n_engagement = len(ENGAGEMENT)
        self.observation_space = spaces.Discrete(self.n_segments * self.n_engagement)
        self.action_space = spaces.Discrete(len(ADS))
        self.rng = np.random.default_rng(seed)
        self.segment = 0
        self.engagement = 1
        self.t = 0

    # -- helpers -----------------------------------------------------------
    def encode(self, segment: int, engagement: int) -> int:
        return segment * self.n_engagement + engagement

    def decode(self, state: int) -> tuple[int, int]:
        return divmod(state, self.n_engagement)

    @staticmethod
    def click_prob(segment: int, engagement: int, ad: int) -> float:
        return float(min(1.0, BASE_CTR[segment, ad] * ENGAGEMENT_MULTIPLIER[engagement]))

    @staticmethod
    def is_relevant(segment: int, ad: int) -> bool:
        return bool(BASE_CTR[segment, ad] >= RELEVANCE_THRESHOLD)

    # -- Gym API -----------------------------------------------------------
    def reset(self, seed: int | None = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.segment = int(self.rng.integers(self.n_segments))  # a new user arrives
        self.engagement = 1                                     # starts at Medium
        self.t = 0
        return self.encode(self.segment, self.engagement), {"segment": SEGMENTS[self.segment]}

    def step(self, action: int):
        self.t += 1
        p_click = self.click_prob(self.segment, self.engagement, action)
        clicked = self.rng.random() < p_click
        terminated = False
        bounced = False

        if clicked:
            reward = REVENUE_PER_CLICK[action] - COST_PER_IMPRESSION
            self.engagement = min(self.engagement + 1, self.n_engagement - 1)
        else:
            reward = -COST_PER_IMPRESSION
            p_down = P_DISENGAGE[self.is_relevant(self.segment, action)]
            if self.rng.random() < p_down:
                if self.engagement == 0:            # already disengaged -> leaves
                    reward -= BOUNCE_PENALTY
                    terminated = bounced = True
                else:
                    self.engagement -= 1

        truncated = self.t >= MAX_IMPRESSIONS
        info = {"clicked": clicked, "bounced": bounced,
                "revenue": REVENUE_PER_CLICK[action] if clicked else 0.0}
        return self.encode(self.segment, self.engagement), float(reward), terminated, truncated, info

    def render(self):
        return f"t={self.t} user={SEGMENTS[self.segment]} engagement={ENGAGEMENT[self.engagement]}"


# ---------------------------------------------------------------------------
# 2. Q-LEARNING AGENT
# ---------------------------------------------------------------------------
def train_q_learning(env: AdPlacementEnv, episodes: int, alpha: float, gamma: float,
                     eps_start: float, eps_end: float, eps_decay: float, seed: int,
                     alpha_end: float | None = None):
    rng = np.random.default_rng(seed)
    q_table = np.zeros([env.observation_space.n, env.action_space.n])  # initialise with zeros
    log = []
    epsilon = eps_start
    alpha_end = alpha if alpha_end is None else alpha_end
    alpha_start = alpha

    for ep in range(episodes):
        # learning rate decays linearly: large early steps, fine-tuning later
        alpha = alpha_start + (alpha_end - alpha_start) * ep / max(1, episodes - 1)
        state, _ = env.reset()
        total_reward, steps, clicks, revenue, done = 0.0, 0, 0, 0.0, False
        bounced = False

        while not done:
            # epsilon-greedy action selection (explore vs exploit)
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                best = np.flatnonzero(q_table[state] == q_table[state].max())
                action = int(rng.choice(best))  # random tie-break

            next_state, reward, terminated, truncated, info = env.step(action)

            # Bellman update: Q(s,a) <- Q(s,a) + a[r + g*max_a' Q(s',a') - Q(s,a)]
            future = 0.0 if terminated else np.max(q_table[next_state])
            q_table[state, action] = q_table[state, action] + alpha * (
                reward + gamma * future - q_table[state, action])

            state = next_state
            total_reward += reward
            steps += 1
            clicks += int(info["clicked"])
            revenue += info["revenue"]
            bounced = info["bounced"]
            done = terminated or truncated

        log.append({"episode": ep + 1, "reward": total_reward, "steps": steps,
                    "clicks": clicks, "ctr": clicks / steps, "revenue": revenue,
                    "bounced": int(bounced), "epsilon": epsilon, "alpha": alpha})
        epsilon = max(eps_end, epsilon * eps_decay)

    return q_table, log


# ---------------------------------------------------------------------------
# 3. BENCHMARK POLICIES (for evaluation)
# ---------------------------------------------------------------------------
def expected_model(env: AdPlacementEnv):
    """Exact transition model P[s, a] -> list of (prob, next_state, reward, terminal)."""
    model = {}
    for s in range(env.observation_space.n):
        seg, eng = env.decode(s)
        for a in range(env.action_space.n):
            pc = env.click_prob(seg, eng, a)
            pd = P_DISENGAGE[env.is_relevant(seg, a)]
            outcomes = [(pc, env.encode(seg, min(eng + 1, 2)),
                         REVENUE_PER_CLICK[a] - COST_PER_IMPRESSION, False)]
            pn = 1 - pc
            outcomes.append((pn * (1 - pd), s, -COST_PER_IMPRESSION, False))
            if eng == 0:
                outcomes.append((pn * pd, s, -COST_PER_IMPRESSION - BOUNCE_PENALTY, True))
            else:
                outcomes.append((pn * pd, env.encode(seg, eng - 1), -COST_PER_IMPRESSION, False))
            model[(s, a)] = outcomes
    return model


def value_iteration(env: AdPlacementEnv, gamma: float, tol: float = 1e-10):
    """Optimal Q* using the true model - used only as an upper-bound benchmark."""
    model = expected_model(env)
    q = np.zeros([env.observation_space.n, env.action_space.n])
    while True:
        v = q.max(axis=1)
        q_new = np.zeros_like(q)
        for (s, a), outs in model.items():
            q_new[s, a] = sum(p * (r + (0 if term else gamma * v[s2])) for p, s2, r, term in outs)
        if np.max(np.abs(q_new - q)) < tol:
            return q_new
        q = q_new


def myopic_policy(env: AdPlacementEnv) -> np.ndarray:
    """Greedy on immediate expected reward (CTR x revenue) - ignores engagement effects."""
    pol = np.zeros(env.observation_space.n, dtype=int)
    for s in range(env.observation_space.n):
        seg, eng = env.decode(s)
        exp_r = [env.click_prob(seg, eng, a) * REVENUE_PER_CLICK[a] for a in range(env.action_space.n)]
        pol[s] = int(np.argmax(exp_r))
    return pol


def evaluate(env: AdPlacementEnv, policy, episodes: int, seed: int) -> dict:
    """Run a fixed policy (array of actions, or None = random) with exploration off."""
    env.rng = np.random.default_rng(seed)  # identical user stream for every policy
    rng = np.random.default_rng(seed + 1)
    rewards, steps, clicks, revenue, bounces = [], 0, 0, 0.0, 0
    for _ in range(episodes):
        s, _ = env.reset()
        done, ep_r = False, 0.0
        while not done:
            a = int(rng.integers(env.action_space.n)) if policy is None else int(policy[s])
            s, r, term, trunc, info = env.step(a)
            ep_r += r
            steps += 1
            clicks += int(info["clicked"])
            revenue += info["revenue"]
            bounces += int(info["bounced"])
            done = term or trunc
        rewards.append(ep_r)
    spend = steps * COST_PER_IMPRESSION
    return {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "ctr": clicks / steps,
        "avg_session_length": steps / episodes,
        "bounce_rate": bounces / episodes,
        "revenue_per_session": revenue / episodes,
        "roi": (revenue - spend) / spend,
    }


# ---------------------------------------------------------------------------
# 4. PLOTTING
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def moving_average(x, w):
    x = np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_training(log, optimal_reward, out_dir, window=200):
    ep = np.array([r["episode"] for r in log])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    series = [
        ("reward", "Cumulative reward per episode", "Reward ($ net, incl. bounce penalty)"),
        ("ctr", "Click-through rate per episode", "CTR"),
        ("steps", "Steps (impressions) per episode", "Impressions before session ends"),
        ("epsilon", "Exploration rate (epsilon)", "epsilon"),
    ]
    for ax, (key, title, ylab) in zip(axes.flat, series):
        y = np.array([r[key] for r in log])
        if key == "epsilon":
            ax.plot(ep, y, color=BLUE, linewidth=2)
        else:
            ax.plot(ep, y, color=BLUE, alpha=0.12, linewidth=0.6)
            ma = moving_average(y, window)
            ax.plot(ep[window - 1:], ma, color=BLUE, linewidth=2, label=f"{window}-episode moving average")
            if key == "reward":
                ax.axhline(optimal_reward, color=ORANGE, linewidth=2, linestyle="--",
                           label="Optimal policy (value iteration)")
            ax.legend(frameon=False, fontsize=9, loc="lower right")
        _style(ax, title, "Episode", ylab)
    fig.suptitle("Q-learning training progress - ad placement agent", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    path = os.path.join(out_dir, "training_progress.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_q_heatmap(q_table, policy, out_dir):
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(q_table, cmap="Blues", aspect="auto")
    labels = [f"{SEGMENTS[s // 3]} | {ENGAGEMENT[s % 3]}" for s in range(q_table.shape[0])]
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(len(ADS)), ADS)
    vmax = q_table.max()
    for s in range(q_table.shape[0]):
        for a in range(q_table.shape[1]):
            best = a == policy[s]
            ax.text(a, s, f"{q_table[s, a]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if q_table[s, a] > 0.6 * vmax else INK,
                    fontweight="bold" if best else "normal")
            if best:
                ax.add_patch(plt.Rectangle((a - 0.5, s - 0.5), 1, 1, fill=False,
                                           edgecolor=ORANGE, linewidth=2.5))
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Q-value (expected discounted return)", color=MUTED)
    ax.set_title("Learned Q-table - orange box = ad chosen by the agent", loc="left",
                 fontsize=12, fontweight="bold", color=INK)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    path = os.path.join(out_dir, "q_table_heatmap.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


SHORT_NAMES = {"Random ads": "Random", "Myopic (CTR x revenue)": "Myopic",
               "Q-learning (learned)": "Q-learning", "Optimal (value iteration)": "Optimal"}


def plot_comparison(results, out_dir):
    names = list(results.keys())
    short = [SHORT_NAMES.get(n, "Single ad") for n in names]
    metrics = [("avg_reward", "Avg reward per session"), ("ctr", "Click-through rate"),
               ("avg_session_length", "Impressions per session"), ("roi", "ROI on ad spend")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (key, title) in zip(axes.flat, metrics):
        vals = [results[n][key] for n in names]
        colors = [BLUE if n == "Q-learning (learned)" else "#b9b8b2" for n in names]
        bars = ax.bar(range(len(names)), vals, color=colors, width=0.6)
        span = max(vals) - min(0, min(vals))
        for b, v in zip(bars, vals):
            fmt = f"{v:.1%}" if key in ("ctr", "roi") else f"{v:.2f}"
            y = v + 0.02 * span if v >= 0 else v - 0.02 * span
            ax.text(b.get_x() + b.get_width() / 2, y, fmt, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=10, color=INK)
        ax.set_ylim(min(0, min(vals)) - 0.12 * span * (min(vals) < 0), max(vals) + 0.12 * span)
        ax.set_xticks(range(len(names)), short, fontsize=10)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        _style(ax, title, "", "")
    fig.suptitle("Test-time performance by policy (exploration off, same 5,000 users)", x=0.01,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    path = os.path.join(out_dir, "policy_comparison.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------------
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=30000)
    parser.add_argument("--alpha", type=float, default=0.1, help="initial learning rate")
    parser.add_argument("--alpha-end", type=float, default=0.01, help="final learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--eps-decay", type=float, default=0.9995)
    parser.add_argument("--test-episodes", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "console_output.txt"), "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print("=" * 72)
    print("Q-LEARNING FOR AD PLACEMENT OPTIMIZATION")
    print("=" * 72)
    print(f"Environment backend : {GYM_BACKEND}")
    env = AdPlacementEnv(seed=args.seed)
    print(f"States  (observation_space.n): {env.observation_space.n}  "
          f"= {len(SEGMENTS)} segments x {len(ENGAGEMENT)} engagement levels")
    print(f"Actions (action_space.n)     : {env.action_space.n}  = {ADS}")
    print(f"Hyper-parameters: episodes={args.episodes}, alpha={args.alpha}->{args.alpha_end}, gamma={args.gamma}, "
          f"epsilon {args.eps_start}->{args.eps_end} (decay {args.eps_decay}), seed={args.seed}")

    # ---- Train -----------------------------------------------------------
    t0 = time.time()
    q_table, log = train_q_learning(env, args.episodes, args.alpha, args.gamma,
                                    args.eps_start, args.eps_end, args.eps_decay, args.seed,
                                    alpha_end=args.alpha_end)
    print(f"\nTraining finished in {time.time() - t0:.1f}s")

    print("\nProgress (averages over blocks of episodes):")
    print(f"{'Episodes':>15} {'Avg reward':>11} {'CTR':>7} {'Steps':>7} {'Bounce':>7} {'epsilon':>8}")
    block = max(1, args.episodes // 10)
    for i in range(0, args.episodes, block):
        chunk = log[i:i + block]
        print(f"{chunk[0]['episode']:>7}-{chunk[-1]['episode']:<7} "
              f"{np.mean([c['reward'] for c in chunk]):>11.3f} "
              f"{np.mean([c['ctr'] for c in chunk]):>7.3f} "
              f"{np.mean([c['steps'] for c in chunk]):>7.1f} "
              f"{np.mean([c['bounced'] for c in chunk]):>7.1%} "
              f"{chunk[-1]['epsilon']:>8.3f}")

    # ---- Policies to compare --------------------------------------------
    learned = np.argmax(q_table, axis=1)
    q_star = value_iteration(env, args.gamma)
    optimal = np.argmax(q_star, axis=1)
    myopic = myopic_policy(env)
    best_single = int(np.argmax(BASE_CTR.mean(axis=0) * REVENUE_PER_CLICK))

    policies = {
        "Random ads": None,
        f"Single best ad ({ADS[best_single]})": np.full(env.observation_space.n, best_single),
        "Myopic (CTR x revenue)": myopic,
        "Q-learning (learned)": learned,
        "Optimal (value iteration)": optimal,
    }
    results = {name: evaluate(env, pol, args.test_episodes, seed=args.seed + 1000)
               for name, pol in policies.items()}

    print(f"\nTEST RESULTS ({args.test_episodes} sessions per policy, epsilon = 0):")
    print(f"{'Policy':<32} {'Reward':>8} {'CTR':>7} {'Imp/sess':>9} {'Bounce':>7} {'Rev/sess':>9} {'ROI':>8}")
    for name, r in results.items():
        print(f"{name:<32} {r['avg_reward']:>8.3f} {r['ctr']:>7.2%} {r['avg_session_length']:>9.1f} "
              f"{r['bounce_rate']:>7.1%} {r['revenue_per_session']:>9.2f} {r['roi']:>8.1%}")

    print("\nLEARNED POLICY (best ad per state):")
    print(f"{'Segment':<22} {'Engagement':<10} {'Q-learning':<15} {'Optimal':<15} {'Myopic':<15}")
    rows = []
    for s in range(env.observation_space.n):
        seg, eng = env.decode(s)
        rows.append({"segment": SEGMENTS[seg], "engagement": ENGAGEMENT[eng],
                     "q_learning": ADS[learned[s]], "optimal": ADS[optimal[s]],
                     "myopic": ADS[myopic[s]], "max_q": float(q_table[s].max())})
        flag = "" if learned[s] == optimal[s] else "  <- differs"
        print(f"{SEGMENTS[seg]:<22} {ENGAGEMENT[eng]:<10} {ADS[learned[s]]:<15} "
              f"{ADS[optimal[s]]:<15} {ADS[myopic[s]]:<15}{flag}")
    agreement = float(np.mean(learned == optimal))
    q_err = float(np.mean(np.abs(q_table.max(axis=1) - q_star.max(axis=1))))
    print(f"\nPolicy agreement with optimal: {agreement:.0%} of states")
    print(f"Mean |V_learned - V*| : {q_err:.3f}")

    # ---- Save artefacts ---------------------------------------------------
    with open(os.path.join(args.out, "training_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    with open(os.path.join(args.out, "q_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment", "engagement"] + ADS)
        for s in range(env.observation_space.n):
            seg, eng = env.decode(s)
            w.writerow([SEGMENTS[seg], ENGAGEMENT[eng]] + [f"{v:.4f}" for v in q_table[s]])
    with open(os.path.join(args.out, "learned_policy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    blk = 500
    curve = [{"episode": log[min(i + blk, len(log)) - 1]["episode"],
              "reward": float(np.mean([r["reward"] for r in log[i:i + blk]])),
              "ctr": float(np.mean([r["ctr"] for r in log[i:i + blk]])),
              "steps": float(np.mean([r["steps"] for r in log[i:i + blk]]))}
             for i in range(0, len(log), blk)]
    summary = {
        "config": vars(args) | {"backend": GYM_BACKEND},
        "environment": {"segments": SEGMENTS, "engagement": ENGAGEMENT, "ads": ADS,
                        "base_ctr": BASE_CTR.tolist(), "revenue_per_click": REVENUE_PER_CLICK.tolist(),
                        "cost_per_impression": COST_PER_IMPRESSION, "bounce_penalty": BOUNCE_PENALTY},
        "evaluation": results,
        "policy_agreement_with_optimal": agreement,
        "mean_abs_value_error": q_err,
        "policy": rows,
        "learning_curve_500": curve,
        "optimal_avg_reward": results["Optimal (value iteration)"]["avg_reward"],
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_training(log, results["Optimal (value iteration)"]["avg_reward"], args.out)
    plot_q_heatmap(q_table, learned, args.out)
    plot_comparison(results, args.out)
    print(f"\nOutputs written to: {args.out}")
    sys.stdout = sys.__stdout__
    log_file.close()


if __name__ == "__main__":
    main()
