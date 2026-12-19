# Week 5: Multi-Agent Drone Delivery with Hierarchical Reinforcement Learning

A basic multi-agent system (MAS) in Python. Four delivery drones share a city grid, and a three-level hierarchical reinforcement learning (HRL) stack learns **when the fleet should cooperate and when it should compete**, which orders each drone should take, and how to fly there.

| Deliverable | File |
|---|---|
| Python implementation (environment, agents, HRL training, evaluation, configs) | `mas_drone_hrl.py` |
| PowerPoint (7 slides, speaker notes on every slide) | `Week5_MAS_Drone_Delivery_HRL.pptx` |
| Video script (5-7 min, with on-screen cues) | `video_script.md` (plain notes: `speaking_notes.txt`) |
| Training logs, results, charts, demo GIF, trained models | `outputs/` |

## Run it

```powershell
pip install -r requirements.txt
python mas_drone_hrl.py            # train all 3 levels, evaluate, write outputs/ (about 4 min on a laptop CPU)
python mas_drone_hrl.py --quick    # 10-second smoke test
python mas_drone_hrl.py --demo     # watch one shift with the trained models in the terminal
python build_deck.py               # rebuild the deck from outputs/results.json
python write_readme.py             # rebuild this README's numbers
```

Set `$env:REPO_URL` to your GitHub URL before `build_deck.py` so slide 7 shows the right link. All settings (map, battery, rewards, demand profile, HRL hyperparameters) are in the `CFG` dictionary at the top of `mas_drone_hrl.py` and in its command-line flags. Runs are seeded (`--seed`, default 0).

## 1. Application scenario and why a MAS

**Last-mile drone delivery.** Customers post orders (pickup cell, drop-off cell, deadline) on an open order board. Demand arrives in waves: quiet (0.06 orders/step), normal (0.25) and rush (0.60). Drones have 70 units of battery, there are no-fly zones and 10% wind gusts, and two pads recharge them.

A MAS fits because decision-making is naturally **distributed**: each drone acts on its own position, battery and the board, with no central solver. The agents are **coupled**: one drone taking an order changes what the others should do, which is the core MAS coordination problem (Busoniu et al., 2008). All drones share one learned policy (parameter sharing), so the fleet **scales** and **degrades gracefully** when a drone crashes.

## 2. Environment (Gymnasium)

`DroneDeliveryEnv` subclasses `gymnasium.Env` and is registered as `DroneDelivery-v0` (Towers et al., 2024). It uses a PettingZoo-style parallel multi-agent API (Terry et al., 2021): `step({drone_id: action})` returns per-drone observations, rewards, terminations and truncations.

- **State (per drone):** cell, battery, parcel carried, and the shared order board (pickup, drop-off, time to deadline, time to cancellation).
- **Actions:** N, S, E, W, HOVER, INTERACT (pick up / drop off), CHARGE.
- **Transitions:** wind replaces a move with a random one 10% of the time. Moving costs 1 energy (+0.5 when loaded). Battery at 0 is a crash: the drone is out 15 steps and its parcel is lost. Orders cancel if not picked up within 35 steps. If drones race, the first to the pickup gets the parcel.
- **Rewards:** +10 on-time delivery, +4 late, -3 per cancelled order (team), -25 crash, -5 lost parcel, -0.1 per energy unit. A shift is 240 steps.

## 3. Interaction strategies

| | Cooperative | Competitive |
|---|---|---|
| Information shared | Claims board (a claimed order is hidden from teammates) + teammate positions | Nothing |
| Reward each drone learns from | 50% own + 50% team average | Own deliveries and energy only |
| Cost | 2-step consensus round per claim | Duplicate trips when drones race for the same parcel |

This is the classic independent-vs-cooperative agents trade-off (Tan, 1993). The load sweep shows neither mode dominates (team reward per shift, 40 shifts per point):

| Arrival rate | Always cooperate | Always compete | Learned switch |
|---|---|---|---|
| 0.05 | 61.8 | 47.9 | 64.6 |
| 0.1 | 88.0 | 113.5 | 101.7 |
| 0.2 | 154.7 | 165.8 | 168.1 |
| 0.3 | 159.6 | 168.0 | 160.6 |
| 0.45 | 131.0 | 166.8 | 176.6 |
| 0.6 | 99.4 | 160.5 | 154.7 |
| 0.8 | 107.7 | 155.1 | 153.0 |

## 4. Hierarchical RL design

| Level | Decides | When | Learner |
|---|---|---|---|
| 1 `StrategySelector` | Team mode: cooperate or compete | Every 20 steps | Tabular SMDP Q-learning over (backlog, recent arrivals, fleet battery) |
| 2 `OptionPolicy` | Option per drone: serve one of 4 nearest orders, recharge, or wait | When a drone is idle | Linear SMDP Q-learning over options (Sutton et al., 1999), shared weights, one policy per mode |
| 3 `NavController` | Primitive moves to the sub-goal | Every step | Goal-conditioned tabular Q-learning, all goals updated per transition (Kaelbling, 1993) |

Training is bottom-up, as in h-DQN (Kulkarni et al., 2016): Level 3, then Level 2 in each mode (1000 shifts each), then Level 1 (1600 shifts) with the lower levels frozen. The Level 1 checkpoint is chosen on 40 validation shifts whose seeds are disjoint from the test seeds (kept: episode 1200). All levels use Q-learning (Watkins & Dayan, 1992).

**Learning progress.** Level 3 reaches 98% of random sub-goals (1.19× the shortest path, given wind), crossing 95% at episode 750. Level 2 reaches 95% of its final reward after 539 (cooperative) and 646 (competitive) episodes. Total training time: 112 s. Per-episode logs: `outputs/training_log_*.csv`.

## 5. Results (150 held-out shifts, same seeds for every strategy)

| Strategy | Team reward (±95% CI) | Delivered | On-time | Cancelled | Wasted trips | Crashes | Energy / delivery | Time cooperating |
|---|---|---|---|---|---|---|---|---|
| Random dispatch | -49.3 ± 11.4 | 25.2 | 36% | 26.5 | 18.6 | 3.91 | 37.1 | 0% |
| Greedy nearest (rule) | 16.8 ± 10.1 | 30.5 | 42% | 23.3 | 4.4 | 3.89 | 29.6 | 100% |
| HRL - always cooperate | 129.7 ± 8.2 | 32.4 | 46% | 25.9 | 1.0 | 1.09 | 24.0 | 100% |
| HRL - always compete | 147.1 ± 9.6 | 34.4 | 50% | 23.8 | 19.6 | 1.16 | 25.5 | 0% |
| HRL - threshold rule switch | 146.2 ± 8.6 | 34.1 | 49% | 24.5 | 7.2 | 1.14 | 24.0 | 55% |
| HRL - learned switch (full HRL) | 146.9 ± 8.6 | 34.3 | 49% | 24.7 | 8.5 | 1.14 | 24.0 | 50% |

**Findings**
1. **Learning beats hand-written dispatch.** Every HRL variant beats the greedy nearest-order rule by at least 113 team reward per shift. Most of that is Level 2 learning when to recharge and which orders are worth taking (crashes 3.9 → 1.1 per shift).
2. **Cooperation vs. competition is load-dependent.** Cooperation wins when orders are scarce, where competing drones race for the same parcels. Competition wins in rushes, where the consensus overhead is pure lost time.
3. **The learned switch ties the best fixed strategy** (146.9 vs. 147.1 for always compete and 146.2 for a hand-tuned threshold rule), well within the 95% confidence intervals. It needed no prior knowledge of the threshold, and it flies 57% fewer wasted trips than always competing. It competes almost whenever 6+ orders are waiting. At low backlog its choices are mixed, because the two modes score about the same there and its estimates are noisy.

**Limitations.** Grid world, homogeneous drones, noisy Level 1 values, and levels trained in sequence rather than jointly. Results come from one training seed. During development, retraining Level 1 alone moved its test score by several points (about 140-147).

## Files

```
mas_drone_hrl.py                    full implementation (env, 3 HRL levels, baselines, training, evaluation, charts, demo)
build_deck.py                       builds the PowerPoint from outputs/results.json
write_readme.py                     regenerates this README's numbers
Week5_MAS_Drone_Delivery_HRL.pptx   7 slides with speaker notes
video_script.md, speaking_notes.txt narration
outputs/results.json                config, convergence stats, evaluation summary, load sweep, learned Level 1 policy
outputs/training_log_*.csv          per-episode training logs (nav, options, selector, selector validation)
outputs/run_log.txt                 console output of the final training run
outputs/charts/                     PNG charts, demo_episode.gif (animated shift)
outputs/models/                     nav_q.npy, option_weights.npy, selector_q.npy
```

## References

Behaviour Priors in RL [ICRA 2022 Workshop]. (2022, May 30). *What can hierarchical reinforcement learning do for you? [Doina Precup, McGill University | MILA]* [Video]. YouTube. https://www.youtube.com/watch?v=IDJh5e-NEAo

Busoniu, L., Babuska, R., & De Schutter, B. (2008). A comprehensive survey of multiagent reinforcement learning. *IEEE Transactions on Systems, Man, and Cybernetics, Part C (Applications and Reviews), 38*(2), 156-172. https://doi.org/10.1109/TSMCC.2007.913919

Kaelbling, L. P. (1993). Learning to achieve goals. In *Proceedings of the 13th International Joint Conference on Artificial Intelligence* (pp. 1094-1098). Morgan Kaufmann.

Kulkarni, T. D., Narasimhan, K., Saeedi, A., & Tenenbaum, J. (2016). Hierarchical deep reinforcement learning: Integrating temporal abstraction and intrinsic motivation. In *Advances in Neural Information Processing Systems 29* (pp. 3675-3683).

Margarido, J. (2019, April 18). *Multi-agent simulation with Python* [Video]. YouTube. https://www.youtube.com/watch?v=oovLgT2oId4

MATLAB. (2022, August 3). *Introduction to multi-agent reinforcement learning* [Video]. YouTube. https://www.youtube.com/watch?v=qgb0gyrpiGk

SISL. (2022, May 4). *Structured cooperative multi-agent coordination* [Video]. YouTube. https://www.youtube.com/watch?v=8QDhIYay3Uk

Sutton, R. S., Precup, D., & Singh, S. (1999). Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning. *Artificial Intelligence, 112*(1-2), 181-211. https://doi.org/10.1016/S0004-3702(99)00052-1

Tan, M. (1993). Multi-agent reinforcement learning: Independent vs. cooperative agents. In *Proceedings of the Tenth International Conference on Machine Learning* (pp. 330-337). Morgan Kaufmann.

Terry, J. K., Black, B., Grammel, N., Jayakumar, M., Hari, A., Sullivan, R., Santos, L., Dieffendahl, C., Horsch, C., Perez-Vicente, R., Williams, N., Lokesh, Y., & Ravi, P. (2021). PettingZoo: Gym for multi-agent reinforcement learning. In *Advances in Neural Information Processing Systems 34* (pp. 15032-15043).

Towers, M., Kwiatkowski, A., Terry, J. K., Balis, J. U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H., & Younis, O. G. (2024). *Gymnasium: A standard interface for reinforcement learning environments* (arXiv:2407.17032). arXiv. https://doi.org/10.48550/arXiv.2407.17032

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3-4), 279-292. https://doi.org/10.1007/BF00992698
