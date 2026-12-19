"""
Week 3 Assignment - Value-Based vs. Policy-Based RL: Q-Learning vs. REINFORCE
=============================================================================

Environment
-----------
Gymnasium `CartPole-v1` (the maintained successor of OpenAI Gym; Towers et al.,
2024). A pole is hinged to a cart; each step the agent pushes the cart left (0)
or right (1). The reward is +1 for every step the pole stays up. An episode
ends when the pole tilts past 12 degrees or the cart leaves the track
(terminated), or after 500 steps (truncated = a perfect episode).

    observation = [cart position, cart velocity, pole angle, pole angular velocity]
                  (continuous, 4 numbers)
    actions     = {0: push left, 1: push right}   (discrete, 2 actions)

CartPole suits this comparison because it has a small discrete action space
(Q-learning can use a table once the state is binned) and a continuous state
(REINFORCE's neural-network policy can use it directly).

Algorithms
----------
1. Q-Learning (value-based; Watkins & Dayan, 1992)
   * The continuous state is discretised into bins, and a Q-table
     Q[bins..., action] stores the estimated return of each state-action pair.
   * Action selection: epsilon-greedy, epsilon decays 1.0 -> 0.01.
   * Update (Bellman / temporal-difference):
         Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
     with no bootstrap term when the pole has fallen (terminal state).

2. REINFORCE (policy-based, Monte-Carlo policy gradient; Williams, 1992)
   * A TensorFlow/Keras network maps the raw state to action probabilities
     pi(a|s) (4 -> 24 ReLU -> 2 softmax, as in the assignment template).
   * Action selection: sample a ~ pi(.|s), so exploration is built in.
   * Update after each episode: compute the discounted return G_t for every
     step, normalise them, and do gradient ascent on
         J = mean_t[ log pi(a_t|s_t) * G_t ].

Changes from the assignment's starter code (and why)
----------------------------------------------------
* `import gym` -> `import gymnasium as gym`. OpenAI Gym is no longer maintained;
  Gymnasium keeps the same API (`reset()` returns (obs, info), `step()` returns
  5 values), so the starter code's calls work unchanged.
* discretize_state(): CartPole's velocity bounds are +/- infinity, so
  `np.linspace(low, high)` produces NaN bin edges. Finite clipping bounds are
  used instead (see Q_BOUNDS).
* Q-learning: decaying epsilon and alpha instead of fixed values, and no
  bootstrapping from a terminal state (the starter adds gamma*max Q(s') even
  after the pole falls, which overvalues failing).
* REINFORCE: `env.action_space_n` -> `env.action_space.n` (typo);
  `InputLayer(input_shape=...)` -> `Input(shape=...)` (Keras 3); returns are
  discounted (gamma = 0.99) and normalised, which lowers the variance of the
  gradient (the starter used undiscounted, unnormalised sums).

Experiment
----------
1. Main comparison: each method is trained for 1,000 episodes on 5 random
   seeds. Every 50 episodes the current policy is tested greedily (no
   exploration) on 20 episodes, and the best checkpoint is kept. Metrics:
     - cumulative reward per episode (learning curve)
     - time to convergence: first episode at which the 100-episode moving
       average reaches 195 and 475 (475 is CartPole-v1's official threshold)
     - number of successful episodes (pole balanced for all 500 steps)
     - wall-clock training time
     - greedy test of the final policy and of the best checkpoint on 100 new
       episodes (the same start states for both methods)
2. Sensitivity study: Q-learning with three discretisations and REINFORCE with
   three learning rates, 3 seeds each, to show how fragile each method is to
   its key design choice.

Run
---
    pip install -r requirements.txt
    python cartpole_qlearning_vs_reinforce.py                  # full run, ~4-6 min
    python cartpole_qlearning_vs_reinforce.py --seeds 2 --episodes 300 --no-sensitivity
    python cartpole_qlearning_vs_reinforce.py --demo           # watch the trained agents
    python cartpole_qlearning_vs_reinforce.py --demo --demo-seed 1

Outputs (./outputs): learning_curves.png, learning_curves_per_seed.png,
greedy_checkpoints.png, metrics_comparison.png, test_rewards.png,
policy_maps.png, sensitivity.png, q_learning_seed0.gif, q_learning_seed1.gif,
reinforce_seed0.gif,
training_rewards.csv, summary.csv, sensitivity.csv, results.json,
console_output.txt, models/ (Q-tables and policy-network weights).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow info logs
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")     # reproducible CPU maths

import numpy as np
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ENV_ID = "CartPole-v1"
MAX_STEPS = 500          # CartPole-v1 truncates episodes at 500 steps
SOLVED = 475.0           # official CartPole-v1 reward threshold (env.spec)
BALANCING = 195.0        # softer "has learned to balance" threshold (CartPole-v0)
TEST_SEED = 10_000       # start states of the final 100-episode test
CHECK_SEED = 20_000      # start states of the periodic checkpoint tests (kept separate)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MODEL_DIR = os.path.join(OUT_DIR, "models")

# Colours used in every chart (Q-learning = blue, REINFORCE = orange)
COLORS = {"Q-Learning": "#2563EB", "REINFORCE": "#EA580C"}


# =============================================================================
# 1. Q-LEARNING (value-based)
# =============================================================================

# Finite bounds used to bin each state variable. Position and angle use the
# environment's own failure limits (2.4 m, 12 degrees = 0.2095 rad). The two
# velocities are unbounded in Gymnasium, so practical ranges are used.
Q_BOUNDS = np.array([[-2.4, 2.4],        # cart position (m)
                     [-3.0, 3.0],        # cart velocity (m/s)
                     [-0.2095, 0.2095],  # pole angle (rad)
                     [-3.5, 3.5]])       # pole angular velocity (rad/s)

Q_DEFAULTS = dict(
    bins=(3, 3, 6, 12),   # bins per state variable -> 3*3*6*12 = 648 states
    gamma=0.99,           # discount factor
    alpha_start=0.5,      # learning rate, decays linearly to alpha_min
    alpha_min=0.05,
    eps_start=1.0,        # exploration rate, decays linearly to eps_min
    eps_min=0.01,
    decay_fraction=0.5,   # both schedules reach their minimum halfway through training
)


def discretize_state(state, bins, bounds=Q_BOUNDS):
    """Map a continuous 4-number observation to a tuple of bin indices.

    Each variable is clipped to its bounds, cut into `bins[i]` equal-width
    intervals, and replaced by the index of the interval it falls in. The
    resulting tuple indexes directly into the Q-table.
    """
    idx = []
    for i, value in enumerate(state):
        low, high = bounds[i]
        value = np.clip(value, low, high)
        # interior edges only, so digitize returns 0 .. bins[i]-1
        edges = np.linspace(low, high, bins[i] + 1)[1:-1]
        idx.append(int(np.digitize(value, edges)))
    return tuple(idx)


def linear_decay(start, end, episode, decay_episodes):
    """Linearly interpolate from `start` to `end` over `decay_episodes`, then hold."""
    frac = min(1.0, episode / max(1, decay_episodes))
    return start + frac * (end - start)


def q_policy(q_table, bins):
    """Greedy policy from a Q-table: always take the highest-valued action."""
    return lambda obs: int(np.argmax(q_table[discretize_state(obs, bins)]))


def train_q_learning(seed, num_episodes, cfg=Q_DEFAULTS, eval_every=50, eval_episodes=20):
    """Train a tabular Q-learning agent on CartPole for one random seed.

    Returns the per-episode rewards and success flags, the final Q-table, the
    best greedy checkpoint, and the wall-clock training time.
    """
    rng = np.random.default_rng(seed)
    env = gym.make(ENV_ID)
    n_actions = int(env.action_space.n)
    bins = tuple(cfg["bins"])

    # --- Define the Q-table: one value per (discretised state, action) -------
    q_table = np.zeros(bins + (n_actions,))

    decay_eps = int(cfg["decay_fraction"] * num_episodes)
    rewards, successes, checkpoints = [], [], []
    best = (-1.0, q_table.copy(), 0)
    train_time = 0.0

    for episode in range(num_episodes):
        t0 = time.perf_counter()
        # Exploration rate and learning rate for this episode
        epsilon = linear_decay(cfg["eps_start"], cfg["eps_min"], episode, decay_eps)
        alpha = linear_decay(cfg["alpha_start"], cfg["alpha_min"], episode, decay_eps)

        # --- Episode structure: reset, then step until the episode ends -------
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state = discretize_state(obs, bins)
        total_reward, done, truncated = 0.0, False, False

        while not done:
            # --- Action selection: epsilon-greedy -----------------------------
            if rng.random() < epsilon:
                action = int(rng.integers(n_actions))           # explore
            else:
                action = int(np.argmax(q_table[state]))         # exploit

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = discretize_state(obs, bins)

            # --- Q-value update (Bellman equation / TD target) ----------------
            # If the pole fell (terminated) there is no future reward to add.
            # If the episode was only cut off at 500 steps (truncated) the
            # state is not terminal, so we still bootstrap from Q(s', .).
            future = 0.0 if terminated else cfg["gamma"] * np.max(q_table[next_state])
            td_target = reward + future
            td_error = td_target - q_table[state][action]
            q_table[state][action] += alpha * td_error

            state = next_state
            total_reward += reward

        train_time += time.perf_counter() - t0
        rewards.append(total_reward)
        successes.append(bool(truncated and total_reward >= MAX_STEPS))

        # --- Periodic greedy checkpoint (not counted as training time) -------
        if (episode + 1) % eval_every == 0:
            score = evaluate(q_policy(q_table, bins), eval_episodes, CHECK_SEED).mean()
            checkpoints.append((episode + 1, float(score)))
            if score >= best[0]:
                best = (float(score), q_table.copy(), episode + 1)

    env.close()
    return dict(rewards=np.array(rewards), successes=np.array(successes),
                q_table=q_table, best_q_table=best[1], best_episode=best[2],
                checkpoints=checkpoints, train_time=train_time)


# =============================================================================
# 2. REINFORCE (policy-based)
# =============================================================================

R_DEFAULTS = dict(
    hidden=24,            # hidden units (as in the assignment template)
    learning_rate=0.01,   # Adam learning rate (as in the template)
    gamma=0.99,           # discount factor for the returns
)


def build_policy_model(state_size, action_size, hidden=24):
    """Policy network pi(a|s): state in, one probability per action out."""
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.Input(shape=(state_size,)),
        tf.keras.layers.Dense(hidden, activation="relu"),
        tf.keras.layers.Dense(action_size, activation="softmax"),
    ])


def numpy_policy(weights):
    """Fast forward pass of the policy network in NumPy.

    The weights only change at the end of an episode, so during an episode we
    copy them out once and run the (tiny) network in NumPy. This gives the same
    probabilities as model(state) but avoids TensorFlow's per-call overhead,
    which is large for a single state.
    """
    w1, b1, w2, b2 = weights

    def probs(state):
        h = np.maximum(0.0, state @ w1 + b1)        # ReLU hidden layer
        logits = h @ w2 + b2
        z = np.exp(logits - logits.max())            # numerically stable softmax
        return z / z.sum()
    return probs


def reinforce_policy(weights):
    """Greedy policy from the network: take the most likely action at test time."""
    probs = numpy_policy(weights)
    return lambda obs: int(np.argmax(probs(obs)))


def discounted_returns(rewards, gamma):
    """G_t = r_t + gamma*r_{t+1} + gamma^2*r_{t+2} + ... for every step t."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def train_reinforce(seed, num_episodes, cfg=R_DEFAULTS, eval_every=50, eval_episodes=20):
    """Train a REINFORCE (Monte-Carlo policy gradient) agent for one seed."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)       # seeds Python, NumPy and TF
    rng = np.random.default_rng(seed)
    env = gym.make(ENV_ID)
    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)

    # --- Policy network and optimiser ---------------------------------------
    model = build_policy_model(state_size, action_size, cfg["hidden"])
    optimizer = tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"])

    @tf.function(input_signature=[tf.TensorSpec([None, state_size], tf.float32),
                                  tf.TensorSpec([None], tf.int32),
                                  tf.TensorSpec([None], tf.float32)])
    def train_step(states, actions, returns):
        """One policy-gradient step on a whole episode."""
        with tf.GradientTape() as tape:
            probs = model(states, training=True)                       # pi(.|s_t)
            # probability of the action actually taken at each step
            taken = tf.gather(probs, actions, axis=1, batch_dims=1)
            log_probs = tf.math.log(tf.clip_by_value(taken, 1e-8, 1.0))
            # Gradient ASCENT on E[log pi(a|s) * G] == descent on its negative
            loss = -tf.reduce_mean(log_probs * returns)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    rewards, successes, checkpoints = [], [], []
    best = (-1.0, model.get_weights(), 0)
    train_time = 0.0

    for episode in range(num_episodes):
        t0 = time.perf_counter()
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        policy = numpy_policy(model.get_weights())
        states, actions, ep_rewards = [], [], []
        done, truncated = False, False

        # --- Run one full episode with the current (stochastic) policy -------
        while not done:
            p = policy(obs)
            action = int(rng.choice(action_size, p=p))   # sample a ~ pi(.|s)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            states.append(obs)
            actions.append(action)
            ep_rewards.append(reward)
            obs = next_obs

        # --- Reward processing: discounted, normalised returns ---------------
        returns = discounted_returns(ep_rewards, cfg["gamma"])
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # --- Policy update (backpropagate the policy gradient) ---------------
        train_step(np.asarray(states, dtype=np.float32),
                   np.asarray(actions, dtype=np.int32), returns)

        train_time += time.perf_counter() - t0
        total = float(sum(ep_rewards))
        rewards.append(total)
        successes.append(bool(truncated and total >= MAX_STEPS))

        # --- Periodic greedy checkpoint (not counted as training time) -------
        if (episode + 1) % eval_every == 0:
            weights = model.get_weights()
            score = evaluate(reinforce_policy(weights), eval_episodes, CHECK_SEED).mean()
            checkpoints.append((episode + 1, float(score)))
            if score >= best[0]:
                best = (float(score), weights, episode + 1)

    env.close()
    return dict(rewards=np.array(rewards), successes=np.array(successes),
                weights=model.get_weights(), best_weights=best[1], best_episode=best[2],
                checkpoints=checkpoints, train_time=train_time)


# =============================================================================
# 3. EVALUATION AND METRICS
# =============================================================================

def evaluate(policy, n_episodes, seed):
    """Run a fixed policy (no learning, no exploration) on n new episodes."""
    env = gym.make(ENV_ID)
    scores = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)       # same start states for every agent
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total += r
            done = term or trunc
        scores.append(total)
    env.close()
    return np.array(scores)


def moving_average(x, window):
    """Trailing moving average (uses fewer points at the very start)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    lo = np.maximum(0, np.arange(1, len(x) + 1) - window)
    hi = np.arange(1, len(x) + 1)
    return (c[hi] - c[lo]) / (hi - lo)


def first_episode_reaching(rewards, threshold, window=100):
    """Time to convergence: first episode whose 100-episode average >= threshold.

    Only full windows count (episode >= window), as in the Gym leaderboard rule.
    Returns None if the threshold is never reached.
    """
    ma = moving_average(rewards, window)
    hits = np.where(ma[window - 1:] >= threshold)[0]
    return int(hits[0] + window) if len(hits) else None


def run_job(job):
    """Train one (method, seed, config) and test it. Runs in a worker process."""
    method, seed, episodes, cfg, test_episodes = job
    if method == "Q-Learning":
        r = train_q_learning(seed, episodes, cfg)
        final_pol = q_policy(r["q_table"], cfg["bins"])
        best_pol = q_policy(r["best_q_table"], cfg["bins"])
    else:
        r = train_reinforce(seed, episodes, cfg)
        final_pol = reinforce_policy(r["weights"])
        best_pol = reinforce_policy(r["best_weights"])
    r["test_final"] = evaluate(final_pol, test_episodes, TEST_SEED)
    r["test_best"] = evaluate(best_pol, test_episodes, TEST_SEED)
    r.update(method=method, seed=seed, cfg=cfg)
    return r


def _init_worker():
    """Keep each worker to one CPU thread so parallel seeds don't compete."""
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        pass


def run_jobs(jobs, processes):
    if processes <= 1:
        return [run_job(j) for j in jobs]
    with Pool(processes, initializer=_init_worker) as pool:
        return pool.map(run_job, jobs, chunksize=1)


def summarise(name, runs, window):
    """Aggregate the per-seed metrics of one method into a summary row."""
    rewards = np.stack([r["rewards"] for r in runs])
    conv195 = [first_episode_reaching(r["rewards"], BALANCING, window) for r in runs]
    conv475 = [first_episode_reaching(r["rewards"], SOLVED, window) for r in runs]
    final_avg = rewards[:, -window:].mean(axis=1)

    def mean_reached(values):
        hit = [v for v in values if v is not None]
        return (float(np.mean(hit)) if hit else None), len(hit)

    c195, n195 = mean_reached(conv195)
    c475, n475 = mean_reached(conv475)
    test_final = [r["test_final"].mean() for r in runs]
    test_best = [r["test_best"].mean() for r in runs]
    return {
        "method": name,
        "seeds": len(runs),
        "mean_reward_per_episode": float(rewards.mean()),
        "cumulative_reward_total": float(rewards.sum(axis=1).mean()),
        "final100_avg_reward": float(final_avg.mean()),
        "final100_avg_reward_sd": float(final_avg.std()),
        "episodes_to_avg195": c195, "seeds_reaching_195": n195,
        "episodes_to_avg475": c475, "seeds_reaching_475": n475,
        "successful_episodes": float(np.mean([r["successes"].sum() for r in runs])),
        "successful_episodes_last100": float(np.mean([r["successes"][-window:].sum()
                                                      for r in runs])),
        "reward_sd_last100": float(np.mean(rewards[:, -window:].std(axis=1))),
        "train_time_s": float(np.mean([r["train_time"] for r in runs])),
        "test_final_avg": float(np.mean(test_final)),
        "test_final_avg_sd": float(np.std(test_final)),
        "test_final_success_rate": float(np.mean([(r["test_final"] >= MAX_STEPS).mean()
                                                  for r in runs])),
        "test_best_avg": float(np.mean(test_best)),
        "test_best_success_rate": float(np.mean([(r["test_best"] >= MAX_STEPS).mean()
                                                 for r in runs])),
        "per_seed_episodes_to_195": conv195,
        "per_seed_episodes_to_475": conv475,
        "per_seed_final100": [round(float(v), 1) for v in final_avg],
        "per_seed_test_final": [round(float(v), 1) for v in test_final],
        "per_seed_test_best": [round(float(v), 1) for v in test_best],
        "per_seed_best_episode": [r["best_episode"] for r in runs],
    }


# =============================================================================
# 4. PLOTS
# =============================================================================

def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def threshold_lines(ax, labels=True):
    ax.axhline(SOLVED, color="#16A34A", ls="--", lw=1.1)
    ax.axhline(BALANCING, color="#6B7280", ls=":", lw=1.1)
    if labels:
        ax.text(8, SOLVED + 7, "solved = 475", color="#16A34A", fontsize=9)
        ax.text(8, BALANCING + 7, "balancing = 195", color="#6B7280", fontsize=9)


def plot_learning_curves(results, window, path):
    """Mean 100-episode moving average across seeds, with min-max band."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for name, runs in results.items():
        mas = np.stack([moving_average(r["rewards"], window) for r in runs])
        raw = np.stack([r["rewards"] for r in runs]).mean(axis=0)
        x = np.arange(1, mas.shape[1] + 1)
        ax.plot(x, raw, color=COLORS[name], alpha=0.15, lw=0.8)
        ax.fill_between(x, mas.min(axis=0), mas.max(axis=0), color=COLORS[name], alpha=0.15)
        ax.plot(x, mas.mean(axis=0), color=COLORS[name], lw=2.6,
                label=f"{name} ({window}-episode moving average)")
    threshold_lines(ax)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Cumulative reward per episode")
    ax.set_ylim(0, 520)
    ax.set_title(f"CartPole-v1 learning curves: mean of {len(runs)} seeds "
                 "(band = min-max across seeds, faint line = raw mean)", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_seed(results, window, path):
    """One panel per method showing each seed's moving average."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (name, runs) in zip(axes, results.items()):
        for i, r in enumerate(runs):
            ax.plot(moving_average(r["rewards"], window), lw=1.4, color=COLORS[name],
                    alpha=0.3 + 0.7 * (i + 1) / len(runs), label=f"seed {r['seed']}")
        threshold_lines(ax, labels=False)
        ax.set_title(name)
        ax.set_xlabel("Training episode")
        ax.set_ylim(0, 520)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel(f"{window}-episode average reward")
    fig.suptitle("Seed-to-seed variability of training", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_checkpoints(results, path):
    """Greedy (no-exploration) score every 50 episodes: shows policy stability."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (name, runs) in zip(axes, results.items()):
        for i, r in enumerate(runs):
            ep, sc = zip(*r["checkpoints"])
            ax.plot(ep, sc, marker="o", ms=3, lw=1.2, color=COLORS[name],
                    alpha=0.3 + 0.7 * (i + 1) / len(runs), label=f"seed {r['seed']}")
        threshold_lines(ax, labels=False)
        ax.set_title(f"{name}: greedy test every 50 episodes")
        ax.set_xlabel("Training episode")
        ax.set_ylim(0, 520)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("Average reward, 20 greedy episodes")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_metrics(summaries, path):
    """Bar charts of the headline comparison metrics."""
    names = [s["method"] for s in summaries]
    cols = [COLORS[n] for n in names]
    panels = [
        ("Episodes until 100-ep avg >= 195\n(time to convergence, lower = faster)",
         "episodes_to_avg195", "{:.0f}"),
        ("Successful episodes in training\n(500 steps, out of 1,000)", "successful_episodes", "{:.0f}"),
        ("Final 100 training episodes\n(average reward)", "final100_avg_reward", "{:.0f}"),
        ("Greedy test, final policy\n(100 new episodes)", "test_final_avg", "{:.0f}"),
        ("Training time\n(seconds per seed)", "train_time_s", "{:.0f}s"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.9))
    for ax, (title, key, f) in zip(axes, panels):
        vals = [s[key] if s[key] is not None else 0 for s in summaries]
        bars = ax.bar(names, vals, color=cols, width=0.6)
        for b, v, s in zip(bars, vals, summaries):
            label = f.format(v) if s[key] is not None else "n/a"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), label,
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals + [1]) * 1.2)
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_test_rewards(results, path):
    """Greedy test rewards of the final policy and of the best checkpoint, per seed."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = list(results.keys())
    for k, name in enumerate(names):
        for j, (key, marker, label) in enumerate([("test_final", "o", "final policy"),
                                                  ("test_best", "^", "best checkpoint")]):
            vals = [r[key].mean() for r in results[name]]
            x = k * 2.5 + j + np.linspace(-0.2, 0.2, len(vals))
            ax.scatter(x, vals, s=60, marker=marker, color=COLORS[name],
                       alpha=0.85 if j == 0 else 0.5, edgecolor="black", lw=0.5)
            ax.hlines(np.mean(vals), x[0] - 0.15, x[-1] + 0.15, color="black", lw=2)
            ax.text(k * 2.5 + j, -40, f"{name}\n{label}", ha="center", va="top", fontsize=9)
    ax.axhline(SOLVED, color="#16A34A", ls="--", lw=1)
    ax.set_xticks([])
    ax.set_ylim(0, 520)
    ax.set_xlim(-0.8, 4.3)
    ax.set_ylabel("Average greedy reward (100 test episodes)")
    ax.set_title("Test performance per seed (dot = one seed, bar = mean)", fontsize=11)
    style_axes(ax)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_policy_maps(q_table, bins, weights, path):
    """What each method learned: action choice over pole angle x angular velocity.

    The cart is held at the centre with zero velocity. Q-learning's map is a
    blocky table lookup (one cell per bin); REINFORCE's network produces a
    smooth function of the continuous state.
    """
    angles = np.linspace(-0.2, 0.2, 161)
    angvels = np.linspace(-2.0, 2.0, 161)
    probs = numpy_policy(weights)
    q_map = np.zeros((len(angvels), len(angles)))
    r_map = np.zeros_like(q_map)
    for i, w in enumerate(angvels):
        for j, th in enumerate(angles):
            s = np.array([0.0, 0.0, th, w], dtype=np.float32)
            q_map[i, j] = float(np.argmax(q_table[discretize_state(s, bins)]))
            r_map[i, j] = probs(s)[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    ext = [angles[0], angles[-1], angvels[0], angvels[-1]]
    for ax, m, title in [(axes[0], q_map, "Q-Learning: argmax Q (table lookup)"),
                         (axes[1], r_map, "REINFORCE: P(push right) from network")]:
        im = ax.imshow(m, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r",
                       vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Pole angle (rad, + = leaning right)")
    axes[0].set_ylabel("Pole angular velocity (rad/s)")
    cb = fig.colorbar(im, ax=axes, fraction=0.03)
    cb.set_label("blue = push left    red = push right")
    fig.suptitle("Learned policies, seed 0 (cart centred and still)", fontsize=12)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(rows, path):
    """Final greedy test reward for each design choice (dot = seed, bar = mean)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, method in zip(axes, ["Q-Learning", "REINFORCE"]):
        sub = [r for r in rows if r["method"] == method]
        labels = list(dict.fromkeys(r["setting"] for r in sub))
        for k, lab in enumerate(labels):
            vals = [r["test_final"] for r in sub if r["setting"] == lab]
            ax.bar(k, np.mean(vals), color=COLORS[method], alpha=0.35, width=0.6)
            ax.scatter(k + np.linspace(-0.12, 0.12, len(vals)), vals, color=COLORS[method],
                       edgecolor="black", lw=0.5, s=40, zorder=3)
            ax.text(k, 15, f"mean {np.mean(vals):.0f}", ha="center", fontweight="bold")
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.axhline(SOLVED, color="#16A34A", ls="--", lw=1)
        ax.set_ylim(0, 540)
        ax.set_title({"Q-Learning": "Q-Learning: number of bins per state variable",
                      "REINFORCE": "REINFORCE: Adam learning rate"}[method], fontsize=11)
        style_axes(ax)
    axes[0].set_ylabel("Greedy test reward of final policy")
    fig.suptitle("Sensitivity to the key design choice (1,000 episodes, 3 seeds each)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_gif(policy, path, seed=TEST_SEED, max_frames=500, every=2):
    """Render one greedy episode to an animated GIF (needs pygame + Pillow)."""
    try:
        from PIL import Image
        env = gym.make(ENV_ID, render_mode="rgb_array")
        obs, _ = env.reset(seed=seed)
        frames, total, done, step = [], 0, False, 0
        while not done and step < max_frames:
            if step % every == 0:
                frames.append(Image.fromarray(env.render()).resize((360, 240)))
            obs, r, term, trunc, _ = env.step(policy(obs))
            total += r
            done = term or trunc
            step += 1
        env.close()
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=40, loop=0, optimize=True)
        return total
    except Exception as exc:  # rendering is optional
        print(f"    (GIF skipped: {exc})")
        return None


# =============================================================================
# 5. DEMO MODE: watch the saved agents play
# =============================================================================

def load_agents(seed=0):
    with open(os.path.join(OUT_DIR, "results.json")) as f:
        bins = tuple(json.load(f)["config"]["q_learning"]["bins"])
    q_table = np.load(os.path.join(MODEL_DIR, f"q_learning_seed{seed}.npy"))
    w = np.load(os.path.join(MODEL_DIR, f"reinforce_seed{seed}.npz"))
    weights = [w[k] for k in ("w1", "b1", "w2", "b2")]
    return {"Q-Learning": q_policy(q_table, bins), "REINFORCE": reinforce_policy(weights)}


def demo(episodes=1, seed=0):
    """Render the saved final agents of one seed in a window (for the video)."""
    for name, policy in load_agents(seed).items():
        env = gym.make(ENV_ID, render_mode="human")
        for ep in range(episodes):
            obs, _ = env.reset(seed=TEST_SEED + ep)
            total, done = 0, False
            while not done:
                obs, r, term, trunc, _ = env.step(policy(obs))
                total += r
                done = term or trunc
            print(f"{name:10s} demo episode {ep + 1}: reward = {total:.0f}")
        env.close()


# =============================================================================
# 6. MAIN EXPERIMENT
# =============================================================================

class Tee:
    """Write console output to the screen and to outputs/console_output.txt."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def fmt(v, spec="{:.0f}"):
    return "n/a" if v is None else spec.format(v)


def main():
    parser = argparse.ArgumentParser(description="Q-Learning vs. REINFORCE on CartPole-v1")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--processes", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--demo", action="store_true",
                        help="watch saved agents instead of training")
    parser.add_argument("--demo-seed", type=int, default=0,
                        help="which seed's saved agents --demo shows")
    args = parser.parse_args()

    if args.demo:
        demo(seed=args.demo_seed)
        return

    os.makedirs(MODEL_DIR, exist_ok=True)
    sys.stdout = Tee(os.path.join(OUT_DIR, "console_output.txt"))
    seeds = list(range(args.seeds))
    q_cfg, r_cfg = dict(Q_DEFAULTS), dict(R_DEFAULTS)
    t_start = time.perf_counter()

    print("=" * 78)
    print("Week 3: Q-Learning (value-based) vs. REINFORCE (policy-based) on CartPole-v1")
    print("=" * 78)
    import tensorflow as tf
    print(f"gymnasium {gym.__version__} | tensorflow {tf.__version__} | numpy {np.__version__}")
    print(f"{args.episodes} training episodes x {len(seeds)} seeds per method; "
          f"{args.test_episodes} greedy test episodes per seed; {args.processes} processes")
    print(f"Q-Learning : bins={q_cfg['bins']} ({int(np.prod(q_cfg['bins']))} states x 2 actions), "
          f"gamma={q_cfg['gamma']}, alpha {q_cfg['alpha_start']}->{q_cfg['alpha_min']}, "
          f"epsilon {q_cfg['eps_start']}->{q_cfg['eps_min']} (over first "
          f"{q_cfg['decay_fraction']:.0%} of episodes)")
    print(f"REINFORCE  : 4-{r_cfg['hidden']}-2 network, Adam lr={r_cfg['learning_rate']}, "
          f"gamma={r_cfg['gamma']}, normalised discounted returns")

    # ---------------- 1. main comparison ----------------
    print("\n[1/2] Training both methods ...", flush=True)
    jobs = [("Q-Learning", s, args.episodes, q_cfg, args.test_episodes) for s in seeds] + \
           [("REINFORCE", s, args.episodes, r_cfg, args.test_episodes) for s in seeds]
    out = run_jobs(jobs, args.processes)
    results = {"Q-Learning": [r for r in out if r["method"] == "Q-Learning"],
               "REINFORCE": [r for r in out if r["method"] == "REINFORCE"]}
    for r in out:
        ma = moving_average(r["rewards"], args.window)
        print(f"    {r['method']:10s} seed {r['seed']}: avg100 at ep 250/500/750/1000 = "
              + "/".join(f"{ma[min(e, len(ma)) - 1]:.0f}" for e in (250, 500, 750, 1000))
              + f" | train {r['train_time']:.1f}s | greedy test final = "
              f"{r['test_final'].mean():.1f}, best ckpt (ep {r['best_episode']}) = "
              f"{r['test_best'].mean():.1f}")
        if r["method"] == "Q-Learning":
            np.save(os.path.join(MODEL_DIR, f"q_learning_seed{r['seed']}.npy"), r["q_table"])
        else:
            np.savez(os.path.join(MODEL_DIR, f"reinforce_seed{r['seed']}.npz"),
                     **dict(zip(("w1", "b1", "w2", "b2"), r["weights"])))

    summaries = [summarise(n, results[n], args.window) for n in results]

    print()
    print("=" * 78)
    print(f"RESULTS (mean over {len(seeds)} seeds)")
    print("=" * 78)
    rows = [
        ("Mean reward per training episode", "mean_reward_per_episode", "{:.1f}"),
        (f"Cumulative reward, all {args.episodes:,} episodes", "cumulative_reward_total", "{:,.0f}"),
        ("Episodes to 100-ep avg >= 195", "episodes_to_avg195", "{:.0f}"),
        ("Episodes to 100-ep avg >= 475 (solved)", "episodes_to_avg475", "{:.0f}"),
        ("Successful episodes (500 steps)", "successful_episodes", "{:.1f}"),
        ("Successful episodes, last 100", "successful_episodes_last100", "{:.1f}"),
        ("Final 100-episode average reward", "final100_avg_reward", "{:.1f}"),
        ("Reward s.d. within last 100 episodes", "reward_sd_last100", "{:.1f}"),
        ("Training time per seed (s)", "train_time_s", "{:.1f}"),
        ("Greedy test, final policy", "test_final_avg", "{:.1f}"),
        ("Greedy test, final policy, success rate", "test_final_success_rate", "{:.0%}"),
        ("Greedy test, best checkpoint", "test_best_avg", "{:.1f}"),
        ("Greedy test, best checkpoint, success", "test_best_success_rate", "{:.0%}"),
    ]
    print(f"{'Metric':42s}{'Q-Learning':>16s}{'REINFORCE':>16s}")
    for label, key, spec in rows:
        vals = [fmt(s[key], spec) for s in summaries]
        print(f"{label:42s}{vals[0]:>16s}{vals[1]:>16s}")
    print()
    for s in summaries:
        print(f"  {s['method']}:")
        print(f"    seeds reaching 195: {s['seeds_reaching_195']}/{len(seeds)} "
              f"at episodes {s['per_seed_episodes_to_195']}")
        print(f"    seeds reaching 475: {s['seeds_reaching_475']}/{len(seeds)} "
              f"at episodes {s['per_seed_episodes_to_475']}")
        print(f"    final-100 training avg per seed : {s['per_seed_final100']}")
        print(f"    greedy test, final policy       : {s['per_seed_test_final']}")
        print(f"    greedy test, best checkpoint    : {s['per_seed_test_best']} "
              f"(episodes {s['per_seed_best_episode']})")

    # ---------------- 2. sensitivity study ----------------
    sens_rows = []
    if not args.no_sensitivity:
        print("\n[2/2] Sensitivity study (3 seeds per setting) ...", flush=True)
        variants = [("Q-Learning", "1x1x6x12\n(72 states)", dict(q_cfg, bins=(1, 1, 6, 12))),
                    ("Q-Learning", "3x3x6x12\n(648, default)", q_cfg),
                    ("Q-Learning", "6x6x12x12\n(5,184, template)", dict(q_cfg, bins=(6, 6, 12, 12))),
                    ("REINFORCE", "lr = 0.001", dict(r_cfg, learning_rate=0.001)),
                    ("REINFORCE", "lr = 0.01\n(default)", r_cfg),
                    ("REINFORCE", "lr = 0.05", dict(r_cfg, learning_rate=0.05))]
        sjobs = [(m, s, args.episodes, c, 30) for m, _, c in variants for s in range(3)]
        sout = run_jobs(sjobs, args.processes)
        for (m, lab, _), chunk in zip(variants, [sout[i:i + 3] for i in range(0, len(sout), 3)]):
            for r in chunk:
                sens_rows.append(dict(
                    method=m, setting=lab, seed=r["seed"],
                    final100=float(r["rewards"][-args.window:].mean()),
                    episodes_to_195=first_episode_reaching(r["rewards"], BALANCING, args.window),
                    test_final=float(r["test_final"].mean()),
                    test_best=float(r["test_best"].mean())))
        print(f"    {'Method':11s}{'Setting':26s}{'final100':>10s}{'to 195':>10s}"
              f"{'test final':>12s}{'test best':>11s}")
        for (m, lab, _) in variants:
            sub = [r for r in sens_rows if r["setting"] == lab]
            conv = [r["episodes_to_195"] for r in sub if r["episodes_to_195"] is not None]
            print(f"    {m:11s}{lab.replace(chr(10), ' '):26s}"
                  f"{np.mean([r['final100'] for r in sub]):10.1f}"
                  f"{(f'{np.mean(conv):.0f} ({len(conv)}/3)' if conv else 'never'):>10s}"
                  f"{np.mean([r['test_final'] for r in sub]):12.1f}"
                  f"{np.mean([r['test_best'] for r in sub]):11.1f}"
                  f"   per seed: {[round(r['test_final']) for r in sub]}")
        with open(os.path.join(OUT_DIR, "sensitivity.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
            w.writeheader()
            for r in sens_rows:
                w.writerow({**r, "setting": r["setting"].replace("\n", " ")})
        plot_sensitivity(sens_rows, os.path.join(OUT_DIR, "sensitivity.png"))

    # ---------------- files and plots ----------------
    with open(os.path.join(OUT_DIR, "training_rewards.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "episode", "reward", "success", "moving_avg_100"])
        for name, runs in results.items():
            for r in runs:
                ma = moving_average(r["rewards"], args.window)
                for ep, (rew, suc) in enumerate(zip(r["rewards"], r["successes"]), 1):
                    w.writerow([name, r["seed"], ep, int(rew), int(suc), round(ma[ep - 1], 2)])

    scalar_keys = [k for k in summaries[0] if not k.startswith("per_seed")]
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scalar_keys)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s[k] for k in scalar_keys})

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump({
            "config": {"env": ENV_ID, "episodes": args.episodes, "seeds": seeds,
                       "test_episodes": args.test_episodes, "window": args.window,
                       "q_learning": {**q_cfg, "bins": list(q_cfg["bins"]),
                                      "bounds": Q_BOUNDS.tolist()},
                       "reinforce": r_cfg},
            "summaries": summaries,
            "checkpoints": {n: {r["seed"]: r["checkpoints"] for r in runs}
                            for n, runs in results.items()},
            "sensitivity": [{**r, "setting": r["setting"].replace("\n", " ")} for r in sens_rows],
        }, f, indent=2)

    plot_learning_curves(results, args.window, os.path.join(OUT_DIR, "learning_curves.png"))
    plot_per_seed(results, args.window, os.path.join(OUT_DIR, "learning_curves_per_seed.png"))
    plot_checkpoints(results, os.path.join(OUT_DIR, "greedy_checkpoints.png"))
    plot_metrics(summaries, os.path.join(OUT_DIR, "metrics_comparison.png"))
    plot_test_rewards(results, os.path.join(OUT_DIR, "test_rewards.png"))
    q0, r0 = results["Q-Learning"][0], results["REINFORCE"][0]
    plot_policy_maps(q0["q_table"], q_cfg["bins"], r0["weights"],
                     os.path.join(OUT_DIR, "policy_maps.png"))
    if not args.no_gif:
        # One greedy test episode per GIF. Q-learning seeds 0 and 1 are both
        # saved because seed 0's final Q-table is the one that collapsed.
        q1 = results["Q-Learning"][min(1, len(seeds) - 1)]
        gifs = {"q_learning_seed0.gif": q_policy(q0["q_table"], q_cfg["bins"]),
                f"q_learning_seed{q1['seed']}.gif": q_policy(q1["q_table"], q_cfg["bins"]),
                "reinforce_seed0.gif": reinforce_policy(r0["weights"])}
        print()
        for fname, pol in gifs.items():
            print(f"GIF {fname}: reward = {save_gif(pol, os.path.join(OUT_DIR, fname))}")
    print(f"\nTotal run time {time.perf_counter() - t_start:.0f}s. "
          f"All outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
