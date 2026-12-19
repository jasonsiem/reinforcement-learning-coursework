# Week 2 Assignment: Exploration vs. Exploitation in a Pharmaceutical Supply Chain

A tabular Q-learning agent decides every week how much medication a distribution center ships to a hospital and a pharmacy, and whether to send it by Standard ground or Express courier. The agent is trained with eight exploration settings from three families (ε-greedy, Softmax, UCB). The results show how each setting balances trying new shipment and route options against using the ones that already work.

## Submission contents

| Deliverable | File |
|---|---|
| PowerPoint (7 slides, speaker notes on every slide) | `Week2_Exploration_vs_Exploitation_Supply_Chain.pptx` |
| Video script (about 4 min, same text as the speaker notes) | `video_script.md` |
| Python source code | `supply_chain_exploration.py` |
| Output results and graphs | `outputs/` (see below) |

## How to run

```bash
pip install numpy matplotlib          # gymnasium is optional
python supply_chain_exploration.py    # about 4-5 min; writes everything to ./outputs
python supply_chain_exploration.py --seeds 3 --episodes 1000   # quick check, under 30 s
```

Options: `--episodes` (3000), `--seeds` (10), `--alpha` (0.1), `--gamma` (0.95), `--test-episodes` (1000), `--window` (100). The defaults reproduce the results below exactly; every random stream is seeded.

**Changes from the assignment's starter code:** `gym.env` should be `gym.Env`. Its state is a continuous `Box`, but `q_table[state]` needs an integer index, so this environment uses a discrete observation space instead. `step()` returns the five values of the current Gymnasium API (Brockman et al., 2016). If `gymnasium` is installed the environment subclasses `gymnasium.Env`; otherwise a minimal `Discrete` stand-in is used, so only NumPy and Matplotlib are required (Hunter, 2007).

## Design

**Environment (`PharmaSupplyChainEnv`).**

- **States (50):** hospital stock level (5 bins: 0–9, 10–19, 20–29, 30–44, 45–60 units) × pharmacy stock level (5 bins) × demand regime (Normal or flu-season Surge).
- **Actions (10):** 5 shipment plans × 2 routes. The plans are Hold, Hospital 15, Pharmacy 10, Both (15 + 10), and Both large (30 + 20). The routes are Standard and Express. This matches the template's `Discrete(10)`.
- **Demand:** weekly Poisson demand. The mean is 12 (hospital) and 8 (pharmacy) in the Normal regime, and 20 and 14 in a Surge. Each week the regime switches from Normal to Surge with probability 0.10 and back with probability 0.25.
- **Routes:**
  - Standard: \$2/unit plus \$40 per drop; on time 75% of the time (55% in a Surge).
  - Express: \$4/unit plus \$100 per drop; on time 97% of the time (95% in a Surge).
  - An on-time shipment arrives before that week's demand. A late shipment arrives after it.
- **Episode:** 26 weekly decisions. Starting stock is random.

**Reward structure.** The reward is weekly profit divided by 100:

| Component | Value | Why |
|---|---|---|
| Revenue | +\$8 per unit dispensed | Rewards getting medication to patients |
| Shipping (distribution cost) | \$2–4 per unit + \$40–100 per drop | Makes the route choice matter |
| Stockout | −\$25 per unit of unmet demand | Largest penalty: a patient goes without |
| Holding | −\$0.50 per unit per week | Discourages hoarding |
| Expiry / overstock | −\$10 per unit above the 60-unit capacity | Medication that can't be stored is wasted |
| Late delivery | −\$30 per late shipment | SLA penalty. The late units can't prevent that week's stockout |

**Q-learning.** The Q-table is 50 × 10 and starts at zeros. The update is the Bellman rule `Q[s,a] += α (r + γ max_a' Q[s',a'] − Q[s,a])` with α = 0.1 and γ = 0.95 (Watkins & Dayan, 1992; Sutton & Barto, 2018).

**Exploration strategies.**

| Family | Settings | Rule |
|---|---|---|
| ε-greedy | fixed ε = 0.01, 0.1, 0.3; decaying ε 1.0 → 0.01 over the first 60% of episodes | random action with probability ε, otherwise argmax Q |
| Softmax (Boltzmann) | fixed τ = 0.5; decaying τ 2.0 → 0.02 over the first 60% of episodes | P(a) ∝ exp(Q(s,a)/τ) |
| UCB | c = 0.5, c = 2 | argmax Q(s,a) + c·√(ln N(s) / N(s,a)); untried actions first (Auer et al., 2002) |

**Experiment.** Each setting is trained for 3,000 episodes (78,000 weekly decisions) on 10 seeds. Every strategy sees the same demand stream for a given seed, so differences come from exploration alone. The greedy policies are then tested with exploration off on 1,000 unseen scenarios, using the same scenarios for every policy. Two baselines are included: random actions, and a base-stock rule (top up any site below 20 units, always by Standard route).

## Results (10 seeds, 1,000 test scenarios)

| Policy (greedy at test) | Total cost / 26 wk | Stockout rate | Distribution cost | On-time delivery | Avg training cost / episode |
|---|---|---|---|---|---|
| **ε-greedy ε = 0.3** | **\$3,477** | **1.31%** | \$2,375 | 68.6% | \$4,519 (highest) |
| Softmax decaying τ | \$3,585 | 3.10% | \$2,360 | 68.9% | **\$3,882 (lowest)** |
| Softmax τ = 0.5 | \$3,645 | 3.30% | \$2,425 | 70.4% | \$3,930 |
| ε-greedy decaying ε | \$3,674 | 2.99% | \$2,482 | 71.6% | \$4,087 |
| ε-greedy ε = 0.1 | \$3,758 | 2.81% | \$2,566 | 71.7% | \$4,225 |
| UCB c = 2 | \$3,872 | 2.86% | \$2,695 | 71.8% | \$3,953 |
| UCB c = 0.5 | \$3,966 | 4.04% | \$2,695 | 73.2% | \$4,011 |
| Base-stock rule (no RL) | \$4,107 | 4.47% | \$2,651 | 70.0% | n/a |
| ε-greedy ε = 0.01 | \$4,195 | 4.22% | \$2,877 | 74.5% | \$4,269 |
| Random actions | \$7,125 | 16.73% | \$3,740 | 83.0% | n/a |

Full numbers, including standard deviations across seeds, are in `outputs/test_results.csv` and `outputs/console_output.txt`.

### Analysis

- **There is a clear trade-off.** The setting that explores the most (fixed ε = 0.3) learns the best policy: 15% lower cost than the base-stock rule and 1.3% stockouts instead of 4.5%. It is also the most expensive to train, because 27% of its weekly decisions stay random. This is the cost of exploring on a live supply chain.
- **Too little exploration fails.** ε = 0.01 explores less than 1% of the time and only ever tries about 60% of the Q-table. It locks into its first habits, and its final policy is worse than the simple rule.
- **Value-aware exploration is the best balance.** Decaying Softmax had the lowest cost while training and the second-best final policy, only $107 behind ε = 0.3. Softmax tries near-best actions often and clearly bad ones (such as flooding a full site by Express) rarely, so its exploration costs less than ε-greedy's uniform random choices.
- **UCB learned fastest but stopped too early.** It plateaued within about 300 episodes, but demand is noisy and Q-values keep changing as other states are learned. The confidence bonus shrinks before the estimates are accurate, and the policy locks in at a mediocre level.
- **Delivery efficiency is a means, not the goal.** The best policies have the lowest on-time rates (about 69%). They keep buffer stock, ship by cheap ground most weeks, and pay for Express mainly when stock is critically low during a surge (see `outputs/learned_policy.csv`). Random actions have the highest on-time rate (83%) only because they use Express 40% of the time, at a huge cost.
- **Recommendation:** explore heavily (high or decaying ε) in a simulator, where mistakes cost nothing. If the agent must keep learning on the live supply chain, use decaying Softmax.

### Output files (`outputs/`)

- `console_output.txt`: full log (training summary, test table, learned policy grid)
- `test_results.csv`: test metrics for every policy (mean and s.d. across seeds)
- `training_curves.csv`: per-episode means of reward, distribution cost, total cost, stockout rate, on-time rate, exploration share, and Q-table coverage
- `learned_policy.csv`: best strategy's action in each of the 50 states (seed majority vote), next to the base-stock rule
- `results.json`: config, summaries, test results
- `learning_curves.png`: reward per episode for each strategy (mean ± s.e.)
- `supply_chain_metrics.png`: distribution cost, stockout rate, on-time delivery, and exploration share during training
- `test_comparison.png`: final-policy total cost, distribution cost, stockout rate, and on-time delivery
- `exploration_tradeoff.png`: training cost vs. final policy cost
- `exploration_behaviour.png`: Q-table coverage and cumulative cost of learning

## Limitations

Demand, costs, and delay probabilities are assumptions, not estimates from real data. Inventory is binned into 5 levels, so the agent can't tell 30 units from 44. There is no multi-week lead time or production constraint at the distribution center. Hyperparameters (ε, τ, c) were set once rather than tuned per family, so one family's ranking could change with tuning. A production version would calibrate on real dispensing data, add lead times and more sites, and replace the table with a deep Q-network (Oroojlooyjadid et al., 2022).

## References

Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning, 47*(2–3), 235–256. https://doi.org/10.1023/A:1013689704352

Brockman, G., Cheung, V., Pettersson, L., Schneider, J., Schulman, J., Tang, J., & Zaremba, W. (2016). *OpenAI Gym*. arXiv. https://doi.org/10.48550/arXiv.1606.01540

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Oroojlooyjadid, A., Nazari, M., Snyder, L. V., & Takáč, M. (2022). A deep Q-network for the beer game: Deep reinforcement learning for inventory optimization. *Manufacturing & Service Operations Management, 24*(1), 285–304. https://doi.org/10.1287/msom.2020.0939

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698
