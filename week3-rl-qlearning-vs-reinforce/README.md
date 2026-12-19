# Week 3 Assignment: Q-Learning vs. REINFORCE on CartPole-v1

This project implements a value-based method (tabular Q-learning) and a policy-based method (REINFORCE with a TensorFlow policy network) in Python. It trains both on the same environment and compares them on learning speed, final performance, stability, and sensitivity to their main design choice.

## Submission contents

| Deliverable | File |
|---|---|
| Python code (both algorithms, fully commented) | `cartpole_qlearning_vs_reinforce.py` |
| PowerPoint (7 slides, speaker notes on every slide) | `Week3_QLearning_vs_REINFORCE_CartPole.pptx` |
| Video script (about 6:50, same text as the speaker notes, plus code-walkthrough and demo cues) | `video_script.md` |
| Results, graphs, trained agents | `outputs/` (see below) |
| Dependencies | `requirements.txt` |

## How to run

```bash
pip install -r requirements.txt
python cartpole_qlearning_vs_reinforce.py                 # full experiment, about 5-6 min on 8 CPU cores
python cartpole_qlearning_vs_reinforce.py --seeds 2 --episodes 300 --no-sensitivity   # quick check
python cartpole_qlearning_vs_reinforce.py --demo          # watch the saved seed-0 agents (one episode each)
python cartpole_qlearning_vs_reinforce.py --demo --demo-seed 1
```

Options: `--episodes` (1000), `--seeds` (5), `--test-episodes` (100), `--window` (100), `--processes` (up to 8), `--no-sensitivity`, `--no-gif`. Every random stream is seeded, so the defaults reproduce the numbers below. Wall-clock times will differ by machine.

## Environment: CartPole-v1

I used Gymnasium's `CartPole-v1` (Towers et al., 2024), the maintained successor to OpenAI Gym (Brockman et al., 2016). The task goes back to Barto et al. (1983). The agent pushes a cart left or right to keep a hinged pole upright. It earns +1 per step, and an episode ends when the pole tilts past 12°, the cart leaves the track, or 500 steps pass.

- **State:** 4 continuous numbers (cart position, cart velocity, pole angle, pole angular velocity)
- **Actions:** 2 discrete (push left, push right)

**Why this environment:** the action space is small and discrete, so Q-learning can use a table. The state is continuous, so REINFORCE's network can use it directly while Q-learning must discretize it. That is the central trade-off between the two families, and the comparison stays fair.

## Implementation

### Q-learning (value-based; Watkins & Dayan, 1992)

| Component | Choice |
|---|---|
| Q-table | `3 × 3 × 6 × 12` bins = 648 states × 2 actions, initialised to 0 |
| Action selection | ε-greedy, ε decays linearly 1.0 → 0.01 over the first 500 episodes |
| Q-value update | `Q(s,a) += α [r + γ max Q(s′,·) − Q(s,a)]` after every step; α decays 0.5 → 0.05; γ = 0.99 |
| Terminal handling | no bootstrap term when the pole falls (`terminated`); still bootstraps when the episode is only cut off at 500 steps (`truncated`) |

### REINFORCE (policy-based; Williams, 1992)

| Component | Choice |
|---|---|
| Policy network | Keras `4 → Dense(24, ReLU) → Dense(2, softmax)`, as in the template |
| Action selection | sample `a ~ π(·|s)` |
| Reward processing | discounted returns `G_t` (γ = 0.99), normalised to zero mean and unit s.d. per episode |
| Policy update | one Adam step per episode (lr = 0.01; Kingma & Ba, 2015) on `loss = −mean(log π(a_t|s_t) · G_t)` |

During an episode the network's forward pass runs in NumPy, using the weights copied out at the start of the episode. This gives the same probabilities as `model(state)`, but avoids TensorFlow's per-call overhead. The gradient update itself uses `tf.GradientTape`.

### Changes from the assignment's starter code

| Starter code | Problem | Change |
|---|---|---|
| `import gym` | OpenAI Gym is unmaintained | `import gymnasium as gym` (same `reset`/`step` API) |
| `np.linspace(env_low, env_high, ...)` in `discretize_state` | Velocity bounds are ±∞ in Gymnasium, so the bin edges become NaN | Finite clipping bounds (`Q_BOUNDS`) |
| `gamma * max(Q[next_state])` always added | Overvalues failing: the state after the pole falls is terminal | No bootstrap on `terminated` |
| Fixed ε = 0.1, α = 0.1 | Little early exploration, slow late convergence | Decaying ε and α |
| `env.action_space_n` | Typo, raises `AttributeError` | `env.action_space.n` |
| `InputLayer(input_shape=...)` | Deprecated in Keras 3 | `tf.keras.Input(shape=...)` |
| Undiscounted, unnormalised `cumsum` returns | High-variance gradient | Discounted, normalised returns |

### Experiment design

- **Main comparison:** 1,000 training episodes × 5 seeds per method.
- **Checkpoints:** every 50 episodes, each method's current greedy policy (no exploration) is scored on 20 episodes, and the best checkpoint is kept.
- **Test:** each final policy and each best checkpoint is tested greedily on 100 new episodes. Both methods get the same start states, which are separate from the checkpoint episodes.
- **Sensitivity study:** Q-learning with 72, 648 and 5,184 states, and REINFORCE with learning rates 0.001, 0.01 and 0.05, 3 seeds each.

## Results

### Main comparison (mean of 5 seeds)

| Metric | Q-Learning | REINFORCE |
|---|---|---|
| Mean reward per training episode | 247.2 | **389.4** |
| Cumulative reward over 1,000 episodes | 247,181 | **389,399** |
| Episodes until 100-episode average ≥ 195 | 543 (5/5 seeds) | **196** (5/5) |
| Episodes until 100-episode average ≥ 475 (solved) | 641 (5/5) | **351** (5/5) |
| Successful (500-step) training episodes | 369 | **672** |
| Average reward, last 100 training episodes | 432 | **460** |
| Reward s.d., last 100 training episodes | 115 | **37** |
| Greedy test, final policy (100 episodes) | 419 (80% reach 500) | **500 (100%)** |
| Greedy test, best checkpoint | 500 (100%) | 500 (100%) |
| Training time per seed* | 63 s | **43 s** |

\*CPU wall-clock time with 8 runs in parallel, excluding checkpoint tests. Both methods spend most of their time on Python-level environment steps, so this measures implementation overhead more than algorithmic cost.

Per seed:

- **Q-learning:**
  - Reached 195 at episodes 501, 500, 541, 681 and 490.
  - Final greedy test: 95, 500, 500, 500, 500.
- **REINFORCE:**
  - Reached 195 at episodes 161, 255, 179, 195 and 190.
  - Final greedy test: 500 on all five seeds.

### Sensitivity study (final greedy test reward, 3 seeds each)

| Q-learning bins | Test reward (per seed) | | REINFORCE learning rate | Test reward (per seed) |
|---|---|---|---|---|
| 1×1×6×12 (72 states) | **500** (500, 500, 500) | | 0.001 | 460 (500, 488, 391) |
| 3×3×6×12 (648, used above) | 365 (94, 500, 500) | | **0.01** (used above) | **500** (500, 500, 500) |
| 6×6×12×12 (5,184, template) | 434 (493, 500, 309) | | 0.05 | 280 (500, 10, 330) |

### Analysis

- **REINFORCE learned about 2.8× faster** (196 vs. 543 episodes to an average of 195). It had nearly twice as many perfect episodes and 58% more cumulative reward. Its network reads the continuous state directly and generalises between similar states. Each of Q-learning's 648 table cells has to be visited and learned separately, and the first ~500 episodes are heavily exploratory by design.
- **Both methods solved CartPole on every seed** (100-episode average ≥ 475). With best-checkpoint selection, both scored a perfect 500 on the test.
- **Q-learning's final policy was less reliable.** On seed 0, a few late TD updates overwrote key cells, and the final greedy policy collapsed to 95 steps. The episode-950 checkpoint of the same run scored 500. Because the table is coarse, each cell controls a whole region of state space, so one bad update has a large effect (see `outputs/policy_maps.png`). The checkpoint tests (`outputs/greedy_checkpoints.png`) show this is not a one-off. After episode 500, Q-learning's greedy policy keeps flipping between about 100 and 500 on most seeds, so its 4-of-5 perfect final policies partly reflect when training happened to stop. REINFORCE's greedy policy mostly stays at 500 after episode 600 (one dip to 353 on seed 4). It is not immune either: seed 4's training average dropped to 306 near the end, because sampled actions keep exploring. Its greedy policy still scored 500.
- **Both are sensitive to their key design choice.** For Q-learning, the discretization: the coarsest grid (ignoring cart position and velocity) was the most reliable in 1,000 episodes, and the template's fine 5,184-state grid learned too slowly to be consistent. For REINFORCE, the learning rate: 0.05 made one seed collapse to a 10-step policy, while 0.001 was too slow (one seed never reached 195 in training).

### Strengths, weaknesses and applicability

| | Q-Learning (value-based) | REINFORCE (policy-based) |
|---|---|---|
| Strengths | Simple and transparent (every value is readable); learns after every step; off-policy, so it can reuse any experience; no ML framework needed | Works on the raw continuous state; generalises across states; smooth, stochastic policy; extends to continuous actions |
| Weaknesses | Needs discretization; table size grows exponentially with state dimensions; slow start; late updates can flip a good policy | Must finish an episode before learning; high-variance gradients; sensitive to learning rate; on-policy, so each episode is used once |
| Best suited to | Small discrete state spaces: grid worlds, inventory levels, routing tables, simple games | Continuous or high-dimensional states, continuous control (robotics, steering), problems needing stochastic policies |

The natural next steps combine the two ideas. Actor-critic methods add a learned value baseline to REINFORCE to cut its variance. Deep Q-Networks replace the table with a neural network (Sutton & Barto, 2018).

## Output files (`outputs/`)

| File | Contents |
|---|---|
| `console_output.txt` | Full log of the run |
| `summary.csv`, `results.json` | All metrics (`results.json` also has config, per-seed values, checkpoint scores and sensitivity rows) |
| `training_rewards.csv` | Reward, success flag and 100-episode moving average for every episode, method and seed |
| `sensitivity.csv` | Sensitivity-study results |
| `learning_curves.png` | Mean learning curves with min-max band across seeds |
| `learning_curves_per_seed.png` | Each seed's learning curve |
| `greedy_checkpoints.png` | Greedy score every 50 episodes (policy stability) |
| `metrics_comparison.png` | Bar charts of the headline metrics |
| `test_rewards.png` | Test score per seed, final policy vs. best checkpoint |
| `policy_maps.png` | Learned action over pole angle × angular velocity for both methods |
| `sensitivity.png` | Sensitivity-study chart |
| `q_learning_seed0.gif`, `q_learning_seed1.gif`, `reinforce_seed0.gif` | One rendered greedy episode each. Seed 0 Q-learning is the collapsed policy (90 steps); the other two last all 500 steps |
| `models/` | Final Q-tables (`.npy`) and policy-network weights (`.npz`) for every seed, used by `--demo` |

## Limitations

- **Cheap environment:** CartPole is short and cheap to simulate, so sample efficiency matters less here than it would on a real system.
- **Light tuning:** hyperparameters were set once and checked with the small sensitivity study, not tuned exhaustively per method. A different bin layout or learning-rate schedule could change the gap.
- **Few seeds:** five seeds per method (three in the sensitivity study) show the spread but are too few for formal significance tests.

## References

Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE Transactions on Systems, Man, and Cybernetics, SMC-13*(5), 834–846. https://doi.org/10.1109/TSMC.1983.6313077

Brockman, G., Cheung, V., Pettersson, L., Schneider, J., Schulman, J., Tang, J., & Zaremba, W. (2016). *OpenAI Gym*. arXiv. https://doi.org/10.48550/arXiv.1606.01540

Dr. Daniel Soper. (2020, April 25). *Q-Learning: a complete example in Python* [Video]. YouTube. https://www.youtube.com/watch?v=iKdlKYG78j4

GeeksforGeeks. (n.d.). *REINFORCE algorithm*. https://www.geeksforgeeks.org/reinforce-algorithm/

Kingma, D. P., & Ba, J. (2015). *Adam: A method for stochastic optimization*. arXiv. https://doi.org/10.48550/arXiv.1412.6980

LukeTechSpot. (2022, May 12). *Q-Learning example: Q-Table and Bellman equation* [Video]. YouTube. https://www.youtube.com/watch?v=Y_q6tvFEe_k

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H., & Younis, O. G. (2024). *Gymnasium: A standard interface for reinforcement learning environments*. arXiv. https://doi.org/10.48550/arXiv.2407.17032

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698

Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning, 8*(3–4), 229–256. https://doi.org/10.1007/BF00992696
