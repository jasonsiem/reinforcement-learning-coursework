# Week 4 Assignment: Deploy and Optimize an RL Model on AWS SageMaker

**Business problem:** dynamic pricing of a seasonal e-commerce product. An online gift retailer buys its Christmas stock once and can change the web price every Monday for 13 weeks.
**Model:** tabular Q-learning, trained on a demand simulator fitted to real transactions (UCI Online Retail), then tuned, retrained with a price-stability reward and served from a SageMaker real-time endpoint.

**Headline (1,000 held-out seasons):** the deployed model earns **£48,588 per season, +5.6% vs. the fixed list price** (£46,004). That is 97.8% of a perfect-knowledge benchmark. It leaves 2,396 fewer units to clear after Christmas and changes price 4.6 times per season. With the assignment's example hyperparameters the same algorithm earned **7.6% less** than list price.

## Submission contents

| Deliverable | File |
|---|---|
| SageMaker notebook (S3 upload, training job, CloudWatch metrics, tuning job, final job, endpoint, test, cleanup) | `sagemaker_rl_pricing.ipynb` |
| Upload bundle for the notebook instance (code + processed data, 26 KB) | `week4_project.zip` |
| PowerPoint, 7 slides with speaker notes | `Week4_RL_Dynamic_Pricing_SageMaker.pptx` |
| Video script (same text as the notes, with screen-demo cues and timings) | `video_script.md`, `speaking_notes.txt` |
| Logs and performance documentation | `outputs/console_output.txt`, `outputs/summary.csv`, `outputs/test_results.csv`, `outputs/tuning_trials.csv`, `outputs/model/training_curve.csv`, `outputs/charts/` |
| Deployable model artifact (what SageMaker packs into `model.tar.gz`) | `outputs/model/` |

### Code

| File | Role |
|---|---|
| `prepare_data.py` | Step 3: cleans the raw transactions and fits the demand model, writing `data/processed/weekly_sales.csv` and `demand_params.json` (the files uploaded to S3) |
| `src/pricing_env.py` | Step 4: Gym-style `PricingEnv` (`reset` / `step`), state discretiser, baseline policies, DP benchmark, evaluation |
| `src/train.py` | Steps 5 and 7: SageMaker entry point. Trains Q-learning, logs metrics for CloudWatch, saves the model, and defines the serving hooks (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) |
| `run_local.py` | Steps 5 and 6 locally: baselines, v1, 24-trial tuning, v2/v3 retraining on 3 seeds, test, robustness |
| `make_charts.py`, `write_notes.py`, `build_deck.py`, `build_notebook.py` | Charts, narration, deck and notebook, all generated from `outputs/results.json` |
| `test_inference.py` | Calls the endpoint's serving hooks locally, exactly as the container does |

## How to run

**Locally (reproduces every number in this README, about 8 minutes on 8 cores):**

```bash
pip install -r requirements.txt
python prepare_data.py        # needs data/raw/Online Retail.xlsx (the notebook downloads it if missing)
python run_local.py           # or --quick for a 15-second smoke test
python make_charts.py
python write_notes.py && python build_deck.py
python test_inference.py      # endpoint request/response check
```

**On AWS (this produces the deployed-model link the submission asks for):**

1. SageMaker console > **Notebook instances** > **Create notebook instance**. Use the name `RL-Model-Instance`, type **ml.t3.medium**, and an IAM role with `AmazonSageMakerFullAccess` and access to S3 (the console's "Create a new role" option works).
2. **Open Jupyter**, upload `week4_project.zip` and `sagemaker_rl_pricing.ipynb`, open the notebook (kernel `conda_python3`), and run the cells top to bottom. The notebook:
   - creates the bucket `my-rl-bucket-<account>-<region>` and uploads `data/processed/` to `s3://…/rl-dynamic-pricing/data`
   - runs training job **v1** with the assignment's example hyperparameters; its metrics appear under CloudWatch > `/aws/sagemaker/TrainingJobs`
   - runs a **Bayesian hyperparameter tuning job** (12 jobs, objective `final_val_total`)
   - runs the **final training job** (best hyperparameters + `price_change_penalty=0.1`); SageMaker saves `model.tar.gz` to S3
   - evaluates it against the baselines, deploys the endpoint **`rl-pricing-endpoint`** on ml.t2.medium, and tests it with the SageMaker SDK and boto3
3. Copy the endpoint URL (the notebook prints it) and the S3 path into slide 7. Either set `ENDPOINT_URL` and `S3_URI` and rerun `python build_deck.py`, or edit the slide by hand.
4. Run the last notebook cell to **delete the endpoint** after recording. Expected cost is under about $2: a few ml.m5.large training hours at about $0.12/h, plus the endpoint at about $0.06/h while it is up.

The container is the **scikit-learn framework container** (`framework_version="1.2-1"`), in script mode. The agent is pure NumPy, so the small CPU image starts fastest; the brief's `pip install tensorflow` is not needed. I did not use the older SageMaker RL `RLEstimator` (Coach / Ray) images: a tabular agent doesn't need them, and script mode keeps training and serving in one file. They are the natural route for the deep-RL extension below.

## Step 1: Why RL fits this problem

Each Monday's price changes how much stock is left for every later week, so the decision is **sequential**. **Demand is uncertain**: traffic swings and random week-to-week variation. The objective is a **trade-off over time**, with margin now against the risk of leftover stock or a November sell-out. And there is **no labelled "right price"** for supervised learning to imitate. These are the conditions where a reward-maximizing agent beats static pricing (Gallego & van Ryzin, 1994; den Boer, 2015).

## Step 3: Data

**Source:** UCI *Online Retail* (Chen, 2015): 541,909 order lines, 1 Dec 2010 to 9 Dec 2011, from a UK online gift retailer.

**Cleaning:** removed cancellations (`InvoiceNo` starting with C), quantity ≤ 0, price ≤ 0, non-UK orders and non-product codes (POST, DOT, M, BANK CHARGES…). 481,770 lines remain.

**Product:** 22086 *Paper Chain Kit 50's Christmas*: 18,530 units in total, list price £2.95, 13,446 units in the 13-week season (5 Sep to 4 Dec 2011).

**Fitted demand model** (`demand_params.json`):

| Parameter | Value | How |
|---|---|---|
| Base weekly demand at list price | 457 → 2,839 units (W1 → W11) | observed weekly units, de-priced with the elasticity, 3-week smoothing |
| Price elasticity | −1.53 (s.e. 0.30, 147 days) | log-log regression of daily units on daily average price **with week fixed effects**; without them, the November price rise looks like a demand *increase* |
| Demand noise | negative binomial, k = 17.9 | from residuals around the smoothed curve |
| Traffic regime | ×0.75 / ×1.0 / ×1.25, persistent Markov chain | assumption: web-analytics signal seen before pricing |
| Unit cost / salvage | 50% of list / 25% of cost | assumption: the dataset has no costs |

**Limitations:** the elasticity comes from observational prices, which partly reflect wholesale versus retail customers, so it is uncertain. The robustness test below therefore checks −1.0 and −2.0 as well.

## Step 4: Environment and model

| | Definition |
|---|---|
| State | week (13) × stock bucket (stock ÷ demand still expected at list price) × traffic (3); v3 also adds the current price level (10) |
| Actions | 9 prices: 0.6×, 0.7×, … 1.4× list (£1.77 to £4.13) |
| Reward | weekly revenue (+ salvage at season end), scaled so an average week ≈ 1; v3 subtracts `penalty × |price-level change|` |
| Algorithm | tabular Q-learning (Watkins & Dayan, 1992), ε-greedy, linearly decaying α and ε, best validation checkpoint kept |
| Validation | greedy policy on 200 fixed seasons every 2,000 episodes; printed as `val_total=…` and captured by SageMaker `metric_definitions` |

**Benchmarks:** list price; best single fixed price (chosen on validation: 1.1×); a markdown rule (cut 10% if more than 15% ahead of plan, raise 10% if more than 15% behind); and **dynamic programming** (backward induction on the true demand model, 10-unit inventory grid). The DP is a near-optimal upper bound that no real retailer has.

## Steps 5 and 6: Training, monitoring and optimization

| Version | What changed | Test revenue / season | vs list | Price changes |
|---|---|---|---|---|
| **v1** | assignment example: α = 0.01, γ = 0.95, ε from 1.0, 8 stock buckets, 20k episodes | £42,518 | **−7.6%** | 9.0 |
| tuning | 24 random-search trials, 60k episodes each: α ∈ [0.02, 0.5] (log), γ ∈ [0.9, 1.0], ε-decay share ∈ [0.2, 0.9], buckets ∈ {8…20} | best validation £49,171 | | |
| **v2** | best trial: α 0.17 → 0.01, γ 0.96, ε decays over 75% of training, 20 buckets, 150k episodes; 3 seeds | £48,962 ± 32 | **+6.4%** | 9.7 |
| v3 | v2 + reward shaping, penalty 0.02 / 0.05 / 0.10 per price step (300k episodes, 3 seeds each) | £48,532 / £48,525 / £48,588 | +5.5 / +5.5 / +5.6% | 8.2 / 6.1 / **4.6** |
| **deployed** | v3, penalty 0.10: the steadiest policy within 1% of v2's revenue | £48,588 ± 80 | **+5.6%** | **4.6** |

What mattered, in order:
1. **Learning rate.** Almost every trial with α below about 0.05 finished below list price within 60k episodes (`outputs/charts/tuning_trials.png`).
2. **Decay schedules and a best-checkpoint rule.** These remove late-training noise.
3. **State design.** Measuring stock relative to the demand still expected lets one table cover any opening stock.
4. **Reward shaping.** A small penalty per price move halves the price churn (9.7 → 4.6 changes) for 0.8% of revenue. A weekly-changing web price confuses customers and loads the merchandising team.

## Results on 1,000 held-out seasons

| Policy | Revenue + salvage | vs list | % of DP | Sell-through | Units left | Price changes |
|---|---|---|---|---|---|---|
| List price (fixed) | £46,004 | 0.0% | 92.6% | 85.4% | 3,302 | 0.0 |
| Best fixed price (1.1×) | £46,158 | +0.3% | 92.9% | 78.0% | 4,806 | 0.0 |
| Markdown rule | £44,344 | −3.6% | 89.3% | 95.9% | 560 | 4.6 |
| Q-learning v1 (assignment defaults) | £42,518 | −7.6% | 85.6% | 98.0% | 487 | 9.0 |
| Q-learning v2 (tuned) | £48,962 | +6.4% | 98.6% | 97.7% | 452 | 9.7 |
| **Q-learning v3, penalty 0.1 (deployed)** | **£48,588** | **+5.6%** | **97.8%** | 95.5% | 906 | 4.6 |
| DP benchmark (knows true demand) | £49,664 | +8.0% | 100% | 97.4% | 493 | 3.9 |

**Robustness** (deployed policy, *not* retrained; 300 seasons):

| True demand | List | Markdown rule | RL | RL vs list | RL % of DP |
|---|---|---|---|---|---|
| as fitted (e = −1.53) | £46,319 | £44,538 | £48,915 | +5.6% | 98.2% |
| elasticity −1.0 | £46,319 | £44,003 | £47,330 | +2.2% | 93.7% |
| elasticity −2.0 | £46,319 | £44,530 | £49,322 | +6.5% | 97.1% |
| demand −20% | £40,157 | £38,512 | £42,343 | +5.4% | 98.2% |
| demand +20% | £50,978 | £51,780 | £53,346 | +4.6% | 95.7% |

## Step 7: The endpoint

Request (JSON, one object or a list):

```json
{"week": 9, "inventory": 9000, "traffic": "normal", "current_price": 2.95}
```

Response (from `test_inference.py`, the same hooks the endpoint runs):

```json
{"week": 9, "inventory": 9000, "traffic": "normal", "recommended_price": 3.54, "price_multiplier": 1.2, "list_price": 2.95, "expected_demand_this_week": 1243.1, "inventory_ratio": 0.784, "q_values": {"0.6x": 5.134, "0.7x": 5.51, "0.8x": 6.136, "0.9x": 5.743, "1.0x": 6.443, "1.1x": 6.451, "1.2x": 6.616, "1.3x": 6.237, "1.4x": 5.75}, "state_visits": 511}
```

`current_price` is last week's price (it defaults to the list price). `state_visits` is how often training saw this state. A low count means thin evidence: some rarely reached states, such as very scarce stock early in the season, get recommendations that should be checked by a person. The policy map (`outputs/charts/policy_map.png`) leaves those states blank.

## Step 8: Business impact

- **Revenue.** About +£2,600 per season on one product (+5.6%). That is 70% of the gap between list pricing and the theoretical best. The rule-of-thumb markdown many teams use is 9 points worse than the RL policy and earns 3.6% less than simply holding list price.
- **Inventory.** 2,396 fewer units left over (−73%), so less clearance work and less dead stock in January, without selling out before the November peak (lost sales 266 vs 491 units at list price).
- **Decision process.** The Monday price review turns from a judgement call into an API call that returns a price, the expected demand at that price and an evidence count, followed by a manager's sign-off. The endpoint scales to the whole Christmas range at no extra effort per item.
- **Governance.** The reward makes the business trade-off explicit. The stability penalty is a dial the commercial team can set: revenue against how often customers see the price change.

## Future improvements

1. **Many products at once.** Cross-elasticities and shared budgets need function approximation, such as DQN or PPO via SageMaker RL with Ray RLlib.
2. **Learn elasticity online.** Small randomized price tests, plus weekly retraining on new sales through a SageMaker Pipeline.
3. **Richer state.** Competitor prices, promotions, returns, and days to Christmas.
4. **Monitoring.** SageMaker Model Monitor on request distributions and realized revenue against forecast, with an alarm when states with low `state_visits` become common.

## References

Amazon Web Services. (n.d.). *Sample RL workflow using Amazon SageMaker RL*. https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-rl-workflow.html

Amazon Web Services. (2018, December 19). *AWS Builders' Day | An introduction to reinforcement learning with Amazon SageMaker RL* [Video]. YouTube. https://www.youtube.com/watch?v=xbB0thXcVAo

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

den Boer, A. V. (2015). Dynamic pricing and learning: Historical origins, current research, and new directions. *Surveys in Operations Research and Management Science, 20*(1), 1–18. https://doi.org/10.1016/j.sorms.2015.03.001

Gallego, G., & van Ryzin, G. (1994). Optimal dynamic pricing of inventories with stochastic demand over finite horizons. *Management Science, 40*(8), 999–1020. https://doi.org/10.1287/mnsc.40.8.999

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Touche Bin. (2023, December 20). *Introduction to AWS Sagemaker | Sagemaker Canvas | Sagemaker Studio | Reinforcement Learning | NLP* [Video]. YouTube. https://www.youtube.com/watch?v=fT-q-tJpXck

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698
