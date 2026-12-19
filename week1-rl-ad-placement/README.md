# Week 1 Assignment: Q-Learning for Ad Placement Optimization

A tabular Q-learning agent learns which ad to show to each type of user on a simulated digital ad platform. Its goal is to maximize click-through rate (CTR) and return on ad spend (ROI).

## Submission contents

| Deliverable | File |
|---|---|
| PowerPoint (7 slides, speaker notes on every slide) | `Week1_QLearning_Ad_Placement.pptx` |
| Video script (~4 min, matches the speaker notes) | `video_script.md` |
| Python source code | `ad_placement_qlearning.py` |
| Training and test output | `outputs/` (see below) |

## How to run

```bash
pip install numpy matplotlib        # gymnasium is optional
python ad_placement_qlearning.py    # ~30-60 s; writes everything to ./outputs
```

Options: `--episodes`, `--alpha`, `--alpha-end`, `--gamma`, `--eps-start`, `--eps-end`, `--eps-decay`, `--test-episodes`, `--seed`. The defaults reproduce the results below (seed 42).

## Design

**Environment (`AdPlacementEnv`).** The environment follows the Gym/Gymnasium API: `reset()` and `step()` with discrete `observation_space` and `action_space` (Brockman et al., 2016). If `gymnasium` is installed, the environment subclasses `gymnasium.Env`; otherwise a built-in `Discrete` stand-in is used.

- **States (12):** 4 user segments (Tech Enthusiast, Bargain Hunter, Business Professional, Fitness Fan) × 3 engagement levels (Low, Medium, High).
- **Actions (5):** Smartphone, Flash Sale, SaaS Software, Running Shoes, Travel Package.
- **Episode:** one user session of up to 30 ad impressions. It ends early if the user bounces.

**Reward structure.**

| Event | Reward | Effect |
|---|---|---|
| Click | + revenue per click (\$0.80–\$3.00) − \$0.10 impression cost | Engagement goes up one level |
| No click | − \$0.10 | Engagement drops with 50% probability if the ad is irrelevant, 15% if relevant |
| Bounce (a Low-engagement user drops again) | extra − \$1.00 | Session ends |

Engagement scales CTR (×0.5 / ×1.0 / ×1.6). Travel pays the most per click but is relevant to no segment. That makes it a trap for a short-sighted policy.

**Agent.** The Q-table is 12×5 and starts at zeros. Actions are chosen ε-greedily: ε decays from 1.0 to 0.01 by a factor of 0.9995 per episode. The update is the Bellman rule (Watkins & Dayan, 1992; Sutton & Barto, 2018):

```
Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]
```

The run uses γ = 0.95, α decaying linearly from 0.1 to 0.01, and 30,000 training episodes.

**Evaluation.** Exploration is turned off and each policy runs 5,000 test sessions on the same stream of simulated users. The learned policy is compared with these benchmarks:

- random ads
- the single best ad for everyone
- a myopic policy that maximizes immediate CTR × revenue
- the true optimal policy, found by value iteration on the known model (the agent never sees this model)

## Results (seed 42)

| Policy | Avg reward / session | CTR | Impressions / session | Bounce rate | Revenue / session | ROI |
|---|---|---|---|---|---|---|
| Random ads | −1.151 | 4.31% | 5.3 | 100.0% | \$0.38 | −28.3% |
| Single best ad (Travel) | −0.969 | 3.56% | 4.4 | 100.0% | \$0.47 | 6.9% |
| Myopic (CTR × revenue) | 0.127 | 9.57% | 11.1 | 85.7% | \$2.09 | 88.7% |
| **Q-learning (learned)** | **0.816** | **13.89%** | **19.2** | **64.8%** | **\$3.39** | 76.2% |
| Optimal (value iteration) | 0.816 | 13.89% | 19.2 | 64.8% | \$3.39 | 76.2% |

- The learned policy matches the optimal policy in **12 of 12 states**. The mean |V − V\*| is 0.088.
- It earns **62% more revenue per session** than the myopic rule. For Bargain Hunters and Fitness Fans it skips the high-paying but irrelevant Travel ad.
- The myopic rule has a higher ROI per impression only because its sessions end sooner. Measured per user, Q-learning wins.
- **Tuning note:** an earlier run with a constant α = 0.1 and 20,000 episodes matched the optimum in only 8 of 12 states (67%). The noisy click rewards kept the Q-values from settling. Decaying α fixed this.

### Output files (`outputs/`)

- `console_output.txt`: full console log (training progress, test table, learned policy)
- `training_log.csv`: per-episode reward, steps, clicks, CTR, revenue, bounce, ε, α
- `q_table.csv`, `learned_policy.csv`: final Q-table, and the learned, optimal and myopic action for each state
- `results.json`: config, evaluation metrics, learning curve
- `training_progress.png`: cumulative reward, CTR, steps per episode, ε
- `q_table_heatmap.png`: learned Q-values with the chosen ad highlighted
- `policy_comparison.png`: test-time comparison of all policies

## Limitations

The CTRs, payouts, and engagement dynamics are assumptions, not estimates from data. A production system would calibrate them on real impression logs and validate with an A/B test. It would also need function approximation (for example, a DQN or contextual bandits; Li et al., 2010) once richer context such as time, device, or ad fatigue is added.

## References

Brockman, G., Cheung, V., Pettersson, L., Schneider, J., Schulman, J., Tang, J., & Zaremba, W. (2016). *OpenAI Gym*. arXiv. https://doi.org/10.48550/arXiv.1606.01540

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. In *Proceedings of the 19th International Conference on World Wide Web* (pp. 661–670). ACM. https://doi.org/10.1145/1772690.1772758

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698
