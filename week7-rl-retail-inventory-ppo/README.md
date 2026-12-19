# Week 7 Assignment: Implement and Evaluate a Reinforcement Learning Solution

This project implements the Week 6 plan (`../week6-rl-retail-inventory-plan`): reinforcement learning for weekly reordering and supplier choice in a six-store retail chain.

- **Algorithm:** PPO (PyTorch) learns a continuous *residual* on top of a tuned base-stock rule. One policy is shared by all six stores.
- **Fairness:** Lagrangian constraints keep every store at ≥ 97% fill and send ≥ 15% of volume to a small regional supplier.
- **SageMaker:** the agent trains as SageMaker training jobs (script mode, PyTorch container) and is deployed as a real-time endpoint.

## Submission contents

| Deliverable | File |
|---|---|
| Project: environment, model, training, evaluation | `src/`, `prepare_data.py`, `evaluate.py` |
| SageMaker notebook (data → S3 → training jobs → CloudWatch → evaluation → endpoint) | `sagemaker_rl_inventory.ipynb` (built by `build_notebook.py`) |
| PowerPoint (7 slides, speaker notes on every slide) | `Week7_RL_Inventory_PPO_Implementation.pptx` |
| Video script (959 words ≈ 6.8 min at 140 wpm; same words as the speaker notes) | `video_script.md` |
| Speaker notes as plain text / JSON | `speaking_notes.txt`, `speaker_notes.json` |
| Dataset (training channel) | `data/pos_history.csv`, `data/supplier_deliveries.csv`, `data/sim_params.json` |
| Trained models, training curves, logs | `outputs/models/<run>/`, `outputs/logs/` |
| Results and charts | `outputs/results.json`, `outputs/charts/*.png` |
| Everything in one upload for SageMaker | `week7_project.zip` |

## Project layout

```
src/inventory_env.py   simulator (vectorised, E worlds x 6 stores), 17-feature state, baselines, Gymnasium wrapper
src/ppo.py             actor-critic network, PPO update, GAE, Lagrangian reward shaper
src/train.py           SageMaker entry point: trains, validates, prints CloudWatch metrics, saves model.pt
src/inference.py       SageMaker endpoint handler: JSON store state -> order quantity per supplier
src/requirements.txt   installed by the SageMaker container (gymnasium)
prepare_data.py        2 years of synthetic POS + delivery history -> calibrated simulator (data/)
evaluate.py            200 held-out true-world years (normal + stress) -> results.json + charts
build_notebook.py      writes sagemaker_rl_inventory.ipynb
build_deck.py          writes the PPTX, speaker notes and video script from results.json
```

## How to run

Locally (about 6 minutes per training run on a laptop CPU):

```bash
pip install -r requirements.txt
python prepare_data.py
python src/train.py --model-dir outputs/models/ppo_v1 --learning-rate 0.01 --gamma 0.95 --epsilon 1.0 \
       --fairness 0 --domain-randomization 0
python src/train.py --model-dir outputs/models/ppo_v2_cost --fairness 0
python src/train.py --model-dir outputs/models/ppo_v2
python src/train.py --model-dir outputs/models/ppo_v3 --learning-rate 0.003 --iterations 400
python evaluate.py
python build_deck.py          # set REPO_URL first so the last slide carries your link
```

On SageMaker:
1. Upload `week7_project.zip` to a notebook instance (kernel `conda_pytorch_p310`).
2. Open `sagemaker_rl_inventory.ipynb` and run the cells top to bottom. It runs 4 training jobs on ml.c5.2xlarge (about $1-2 in total) and deploys one ml.m5.large endpoint.
3. The last cell deletes the endpoint. Run it when you finish recording.

If you see `OMP: Error #15` on Windows, set `KMP_DUPLICATE_LIB_OK=TRUE`. The scripts already do this.

## The RL environment

| | Definition |
|---|---|
| **World** | 6 stores (35-220 units/week). Seasonality, holiday peak, multi-week demand shocks, lost sales. Supplier A: 2-week lead, 88% on time, 1,100 units/week DC cap. Supplier B: 1-week lead, 95% on time, +$0.60/unit. |
| **State (17/store)** | Weeks of cover, on hand, pipeline from A and B, sales trend, recent stockouts, A/B lateness, DC rationing, season now/ahead, week (sin/cos/fraction), store size, small-store flag, running fill vs 97% floor. |
| **Action (2/store)** | `δ = 0.5·a0` scales the base-stock target: order up to 5.25 weeks × (1 + δ) × forecast. `b = clip(a1, 0, 1)` is the share sent to supplier B. `a = 0` is exactly base-stock. |
| **Reward** | −(holding $0.25/unit-week + lost sales $20/unit + $40 per order + overflow $3/unit + B premium) / 1000. The fairness runs add up to 2× weight on small-store stockouts, `λ_fill·(sold − 0.97·demand)` per store and `λ_B·(qB − 0.15·q)`. |
| **Train / test split** | Training uses the simulator **calibrated from sales** (stockout weeks dropped), with domain randomisation. Testing uses the **true world**: 200 normal + 200 stress years (+60% demand weeks 18-29, supplier A 40% on time weeks 20-31), with common random numbers. |

## Training runs

| Run | learning rate | γ | exploration std (ε) | domain rand. | fairness | iterations |
|---|---|---|---|---|---|---|
| v1 (assignment example values) | 0.01 | 0.95 | 1.0 | off | off | 300 |
| v2 cost-only (ablation) | 0.0003 | 0.99 | 0.3 | on | off | 300 |
| v2 + fairness | 0.0003 | 0.99 | 0.3 | on | on | 300 |
| **v3 final** | **0.003** | **0.99** | **0.3** | **on** | **on** | **400** |

Every run uses PPO clip 0.2, GAE λ 0.95, 8 epochs and minibatch 4,096, with 64 simulated years per iteration and a 64-64 tanh MLP. The checkpoint kept is the one with the best validation score (normal + 0.25 × stress cost, constraints met) on 100 fixed simulator years.

**Challenge: the constraint was hidden by exploration noise.** The first v2 run updated λ_B from the *sampled* actions. Clipping that noise at 0 inflates the supplier-B share, so training reported the floor as met while the deployed (mean-action) policy sent about 7%. Measuring the constraint on the mean action over the randomised training worlds still gave only about 10% in a normal year. The fix (`--constraint-estimate deterministic`) is a 32-year deterministic check in a normal year each iteration. The failed runs are kept in `outputs/models/ppo_v2_attempt*` and shown in `outputs/charts/constraint_fix.png`.

## Results (200 held-out true-world years)

| Policy | Cost / yr (95% CI) | Fill | Worst store | Supplier B | Stress-year cost | Stress fill |
|---|---|---|---|---|---|---|
| Legacy min/max (today) | $144.8k ± 2.7k | 81.9% | 80.2% | 0% | $277.5k | 68.8% |
| Tuned base-stock (5.25 wks) | $35.9k ± 0.9k | 99.0% | 98.6% | 0% | $115.4k | 89.3% |
| Base-stock + 15% B | $48.7k ± 0.7k | 99.3% | 99.0% | 15% | $112.1k | 91.5% |
| PPO v1 (assignment defaults) | $31.8k ± 0.5k | 99.4% | 98.9% | 2% | $66.0k | 95.7% |
| PPO v2 cost-only | $36.0k ± 0.4k | 99.7% | 99.4% | 2% | $48.6k | 98.7% |
| PPO v2 + fairness | $36.9k ± 0.4k | 99.8% | 99.6% | 14% | $48.3k | 99.2% |
| **PPO v3 final** | **$34.9k ± 0.4k** | **99.7%** | **99.6%** | **14%** | **$46.3k** | **99.1%** |

Paired differences, v3 minus tuned base-stock (same years):
- Normal year: **−$1,000 ± 692** a year (−2.8%).
- Stress year: **−$69,057 ± 2,275** (−60%).

Against base-stock forced to send 15% to supplier B, v3 is **−$13,722 ± 523** (−28%) cheaper in a normal year.

**Strengths**
- In the stress year the agent raises its cover as the surge starts, and moves up to about 40% of each order to supplier B while A is late (`stress_behaviour.png`). Nobody programmed this.
- Lost sales fall from 379 to 97 units a year, and every store stays above 99.5% fill.

**Weaknesses**
- The normal-year gain is small. v3 is cheaper than base-stock in only 49% of single years.
- The supplier-B share is 13.8% in the true world, just under the 15% floor it met in the simulator. The simulator's supplier-B parameters came from a prior, because the legacy rule never used B.
- The agent holds 26% more stock than base-stock.
- v1 (the assignment's settings, cost-only, one world) is 9% cheaper than v3 in calm years but 42% dearer under stress.

**Suggested improvements**
- Train to a 16% B target as a safety margin.
- Use a curriculum (calm worlds first, then randomise) to get v1's efficiency together with v3's robustness.
- Run the SageMaker HPO job (the cell is in the notebook).
- Use real POS data, and learn supplier B's reliability in shadow mode.
- Add forecast/LSTM features so the agent spots shocks earlier.

**Adapting and scaling**
- Hospital supplies and blood banks share the same structure: order-up-to, a slow cheap vs fast expensive supplier, and a service-level floor.
- Grocery needs a spoilage term in the reward.
- Week 4's pricing model could become a third action.
- The shared policy scales to N stores × M products without a new network per store. The vectorised simulator makes about 8M store-week decisions in 6 CPU-minutes. For thousands of SKUs, use multi-instance SageMaker training, and multi-agent RL for distribution centres plus stores.

The data is synthetic: the same six-store chain as Week 6, seed 6. `prepare_data.py` documents every parameter, and the calibration report is in `data/sim_params.json`.

## References

Altman, E. (1999). *Constrained Markov decision processes*. Chapman & Hall/CRC.

Amazon Web Services. (2024). *Use reinforcement learning with Amazon SageMaker AI*. AWS Documentation. https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html

Boute, R. N., Gijsbrechts, J., van Jaarsveld, W., & Vanvuchelen, N. (2022). Deep reinforcement learning for inventory control: A roadmap. *European Journal of Operational Research, 298*(2), 401–412. https://doi.org/10.1016/j.ejor.2021.07.016

Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management, 24*(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064

Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). *High-dimensional continuous control using generalized advantage estimation*. arXiv. https://doi.org/10.48550/arXiv.1506.02438

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv. https://doi.org/10.48550/arXiv.1707.06347

Stooke, A., Achiam, J., & Abbeel, P. (2020). Responsive safety in reinforcement learning by PID Lagrangian methods. *Proceedings of the 37th International Conference on Machine Learning, PMLR 119*, 9133–9143.

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. *2017 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 23–30. https://doi.org/10.1109/IROS.2017.8202133

Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., … Younis, O. G. (2024). *Gymnasium: A standard interface for reinforcement learning environments*. arXiv. https://doi.org/10.48550/arXiv.2407.17032
