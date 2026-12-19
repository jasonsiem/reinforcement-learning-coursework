# Week 6 Assignment: Applying RL to Optimize Retail Inventory Management

This is a plan for a reinforcement learning system that sets weekly reorder quantities, and chooses the supplier, for each store in a six-store retail chain. It decides from inventory, sales trends, season and supplier reliability. A small working prototype backs the plan with numbers, and it becomes the starting point for Week 7's PPO implementation.

## Submission contents

| Deliverable | File |
|---|---|
| Written analysis and plan (15 pages, APA references) | `Week6_RL_Retail_Inventory_Plan_Report.docx` |
| PowerPoint (7 slides, speaker notes on every slide) | `Week6_RL_Retail_Inventory_Plan.pptx` |
| Video script (about 6.3 min at 140 wpm; same words as the speaker notes) | `video_script.md` |
| Speaker notes as plain text / JSON | `speaking_notes.txt`, `speaker_notes.json` |
| Feasibility prototype (Python) | `inventory_rl_prototype.py` |
| Results, charts, Q-tables, synthetic history | `outputs/` |

## How to run

```bash
pip install -r requirements.txt
python inventory_rl_prototype.py      # ~1-2 min; writes outputs/results.json + charts
python build_deck.py                  # PPTX + notes + video script (set REPO_URL env var first)
python build_report.py                # Word report
```

Options: `--episodes` (3000), `--test-years` (200), `--seed` (6). The defaults reproduce every number below.

## What the prototype does

1. **True world.** Six stores (35–220 units/week) and two suppliers. National supplier A has a 2-week lead time, is 88% on time and has limited capacity. Regional supplier B has a 1-week lead time, is 95% on time and costs $0.60/unit more. Demand has seasonality, a holiday spike and random shocks. Sales are lost, not backordered.
2. **History → simulator.** It generates 2 years of history under the legacy min/max rule. It then fits store means, a seasonal index, demand noise and supplier A's on-time rate from the *sales*, dropping weeks with a stockout because those sales are censored. Supplier B has no history, so it gets a prior.
3. **Policies.**
   - Legacy min/max: reorder at 2.5 weeks of average demand, up to 4.5 weeks, supplier A only.
   - Tuned base-stock: order-up-to level grid-searched in the simulator.
   - Shared tabular Q-learning: 126 states × 16 actions, one table for all stores, trained 3,000 simulated years. A cost-only version and a fairness-weighted version.
4. **Test.** 200 unseen true-world years with common random numbers, in a normal year and in a stress year. The stress year adds +60% demand in weeks 18–29 and has supplier A only 40% on time in weeks 20–31.

## Results (200 held-out years)

| Policy | Cost / yr | Fill | Worst store | Stockout weeks | Supplier B | Stress-year cost |
|---|---|---|---|---|---|---|
| Legacy min/max | $147.1k | 80.8% | 78.6% | 28.4% | 0% | $281.4k |
| Tuned base-stock | $35.7k | 99.6% | 99.4% | 1.1% | 0% | $106.1k |
| Q-learning (cost only) | $47.8k | 97.9% | 97.7% | 4.0% | 21% | $106.7k |
| Q-learning + fairness | $43.9k | 98.2% | 98.0% | 3.5% | 17% | $109.6k |

**Reading the results honestly.**
- RL cuts the legacy rule's cost by about two thirds.
- RL does **not** beat a well-tuned base-stock rule in a normal year. The coarse table is the limit.
- In the stress year the cost-only agent statistically ties base-stock, and it moves 33% of volume to the reliable regional supplier on its own.
- So Week 7 uses PPO with a continuous *residual* action on top of base-stock, and tuned base-stock is the benchmark to beat.

## Key design choices (details in the report)

- **State:** weeks of cover (on hand + on order ÷ forecast), pipeline, sales trend, season/holiday, supplier on-time rate, supplier capacity left, data-quality flags.
- **Action:** an order-up-to level in weeks of cover plus a supplier choice. In Week 7 this becomes a continuous residual δ ∈ [−0.5, 0.5] on the base-stock order.
- **Reward:** the negative of holding + lost-sales + ordering + overflow + supplier-premium cost, with fairness terms:
  - small-store stockout weights of up to 2×
  - a per-store fill floor of 97%
  - a supplier-share floor of 15%
- **Training:** historical data → uncensoring → calibrated simulator → behaviour-cloning warm start → PPO with domain randomisation and stress years → shadow mode → canary rollout.

## References

- Boute, R. N., Gijsbrechts, J., van Jaarsveld, W., & Vanvuchelen, N. (2022). Deep reinforcement learning for inventory control: A roadmap. *European Journal of Operational Research, 298*(2), 401–412. https://doi.org/10.1016/j.ejor.2021.07.016
- Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management, 24*(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064
- Prathima. (2024, September 12). *What is reinforcement learning and how does it work* (Updated 2024). Analytics Vidhya.
- Retail & Marketing Concepts. (2021, May 11). *Inventory management in retail* [Video]. YouTube. https://www.youtube.com/watch?v=8NPW9rn2_X8
- Retail TouchPoints. (2023). *IHL study: Inventory distortion will cost retailers $1.77 trillion in 2023.*
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms.* arXiv. https://doi.org/10.48550/arXiv.1707.06347
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.
- Tomasik, B. (n.d.). *Ethical issues in artificial reinforcement learning.* Reducing Suffering.

The full reference list (19 sources) is in the report.
