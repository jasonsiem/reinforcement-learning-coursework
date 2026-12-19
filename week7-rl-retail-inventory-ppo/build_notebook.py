"""Builds sagemaker_rl_inventory.ipynb, the notebook you run on a SageMaker notebook instance."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Week 7: Implement and Evaluate the RL Inventory Solution on Amazon SageMaker

**Business problem (from Week 6):** a six-store retail chain must decide every week how much to reorder for each store, and from which supplier: national supplier A (cheap, 2-week lead time, 88% on time, capacity-limited) or regional supplier B (+$0.60/unit, 1-week lead time, 95% on time). It must do this without starving its small rural stores.

**Solution:** PPO (PyTorch) with a continuous *residual* action on top of a tuned base-stock rule, one policy shared by all six stores, and Lagrangian fairness constraints: every store at ≥ 97% fill and ≥ 15% of volume to supplier B.

**SageMaker pieces used:** S3 training channel → PyTorch training jobs (script mode, `src/train.py`) → CloudWatch metrics and logs → (optional) Hyperparameter Tuning → model artifacts → real-time endpoint (`src/inference.py`) → clean-up.

Upload `week7_project.zip` to the notebook's Jupyter home, then run the cells top to bottom. A `conda_pytorch_p310` kernel on an ml.t3.medium instance is enough.
**Cost:** each of the 4 training jobs runs on ml.c5.2xlarge (about $0.41 per hour) for about 5-10 minutes, so about $1-2 in total. The endpoint runs on ml.m5.large (about $0.115 per hour). Run the last cell to delete it.
""")

md("## Step 1 - Development environment")
code("""
!pip install -q -U "sagemaker>=2.200,<3" boto3 gymnasium matplotlib
""")
code("""
import os, json, zipfile, tarfile, sys
import boto3, sagemaker
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sagemaker import get_execution_role
from sagemaker.pytorch import PyTorch, PyTorchModel

if os.path.exists("week7_project.zip") and not os.path.exists("src"):
    zipfile.ZipFile("week7_project.zip").extractall(".")

sess = sagemaker.Session()
role = get_execution_role()
region = sess.boto_region_name
bucket = sess.default_bucket()            # sagemaker-<region>-<account>
prefix = "rl-retail-inventory-ppo"
print("region:", region, "| bucket:", bucket)
""")

md("""
## Step 1b - Dataset: synthetic POS history → calibrated simulator → S3

`prepare_data.py` creates 2 years of weekly sales for 6 stores under today's min/max rule, plus the supplier-A delivery log.
It then fits the simulator from **sales**: store means, seasonality, demand noise, and supplier on-time rate. Stockout weeks are dropped, because a stockout hides true demand.
Supplier B has no history (the legacy rule never used it), so it gets a conservative 90% on-time prior.
""")
code("""
!python prepare_data.py
display(pd.read_csv("data/pos_history.csv").head())
train_s3 = sess.upload_data("data", bucket=bucket, key_prefix=f"{prefix}/data")
print("training channel:", train_s3)
""")

md("""
## Step 1c - The RL environment (states, actions, rewards)

| | Definition |
|---|---|
| **State** (17 per store) | weeks of cover, on hand, pipeline from A and from B, sales trend, recent stockouts, supplier A/B lateness, DC rationing, season now/ahead, week of year, store size, small-store flag, running fill vs the 97% floor |
| **Action** (2 per store) | `a0 → δ = 0.5·a0`: residual on the tuned base-stock target (order up to cover·(1+δ)·forecast); `a1 → share to supplier B = clip(a1, 0, 1)`. `a = (0, 0)` is exactly base-stock. |
| **Reward** | −(holding + lost sales + ordering + overflow + B premium) / 1000. v2 adds 2× weight on small-store stockouts, plus Lagrange terms λ_fill·(sold − 0.97·demand) + λ_B·(qB − 0.15·q). |

Check that the environment follows the Gymnasium API, then run one year under the zero action (= base-stock):
""")
code("""
sys.path.insert(0, "src")
from inventory_env import InventoryEnv, WorldParams, tune_base_stock
from gymnasium.utils.env_checker import check_env
p_cal = WorldParams.load("data/sim_params.json")
cover, _ = tune_base_stock(p_cal); print("tuned base-stock cover (weeks):", cover)
env = InventoryEnv(p_cal, p_cal, base_cover=cover); check_env(env, skip_render_check=True)
obs, _ = env.reset(seed=1); total, done = 0, False
while not done:
    obs, r, done, _, info = env.step(np.zeros((6, 2), np.float32)); total += r
print("obs shape", obs.shape, "| one year of base-stock costs $", round(-total * 1000))
""")

md("""
## Step 1d - Hyperparameters

v1 uses the assignment's example values. PPO has no ε-greedy, so `epsilon` = 1.0 becomes the starting std of the Gaussian action noise.
v2 and v3 are the improved runs, made after evaluating v1 (Step 4).
""")
code("""
metric_definitions = [
    {"Name": "train_reward",    "Regex": r"train_reward=(-?[0-9\\.e+]+);"},
    {"Name": "train_cost",      "Regex": r"train_cost=([0-9\\.e+]+);"},
    {"Name": "val_cost",        "Regex": r"val_cost=([0-9\\.e+]+);"},
    {"Name": "val_stress_cost", "Regex": r"val_stress_cost=([0-9\\.e+]+);"},
    {"Name": "val_supB",        "Regex": r"val_supB=([0-9\\.e+-]+);"},
    {"Name": "val_worst_fill",  "Regex": r"val_worst_fill=([0-9\\.e+-]+);"},
    {"Name": "lambda_B",        "Regex": r"lambda_B=([0-9\\.e+-]+);"},
]
rl_hyperparameters = {            # v1 = the assignment's example values
    "learning_rate": 0.01, "gamma": 0.95, "epsilon": 1.0,
    "iterations": 300, "envs": 64, "fairness": 0, "domain_randomization": 0,
}

def make_estimator(hp, name):
    return PyTorch(entry_point="train.py", source_dir="src", framework_version="2.1", py_version="py310",
                   role=role, instance_type="ml.c5.2xlarge", instance_count=1, hyperparameters=hp,
                   metric_definitions=metric_definitions, output_path=f"s3://{bucket}/{prefix}/models",
                   base_job_name=name, sagemaker_session=sess)
""")

md("## Step 2 - Train v1 (the assignment's hyperparameters)")
code("""
rl_estimator = make_estimator(rl_hyperparameters, "ppo-inventory-v1")
rl_estimator.fit({"training": train_s3}, wait=True, logs="Training")
""")
md("""
### Monitor training in CloudWatch
The job prints `name=value;` lines. SageMaker turns them into CloudWatch metrics (`/aws/sagemaker/TrainingJobs`), and the raw log is in CloudWatch Logs.
""")
code("""
from sagemaker.analytics import TrainingJobAnalytics
job_v1 = rl_estimator.latest_training_job.name
print(f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/log-group/$252Faws$252Fsagemaker$252FTrainingJobs$3FlogStreamNameFilter$3D{job_v1}")
TrainingJobAnalytics(job_v1, metric_names=["train_reward", "val_cost", "val_stress_cost"]).dataframe().tail(12)
""")

md("""
## Step 4 - Improve and retrain (v2, then v3)
Evaluating v1 (Step 3 below) gives a surprising result: it is the cheapest policy in a *normal* year. But it has three weaknesses:
1. **Fragile.** It was trained on one calibrated world, so in the stress year (demand surge plus supplier A disruption) it costs about 40% more than the robust agents.
2. **Unfair.** The cost-only reward sends only about 2% of volume to the small regional supplier, against a 15% target.
3. **Unstable updates.** lr = 0.01 gives approx. KL ≈ 0.01-0.02 per update, versus < 0.005 for the later runs.

**v2** adds domain randomisation (random store means, demand noise, supplier reliability, surges and disruptions), the fairness reward and Lagrangian floors. It also uses lr 0.0003, γ 0.99 and exploration std 0.3.
**Challenge found:** the first v2 run updated λ_B from the *sampled* (noisy) actions. Clipping that noise at 0 inflates the B share, so the deployed policy sat at about 7%. The fix was to measure the constraints with a 32-year deterministic check in a normal year (`constraint_estimate=deterministic`).
**v3** keeps all of v2 but uses a higher learning rate (0.003) and 400 iterations. It is the final model.
""")
code("""
rl_hyperparameters_v2 = dict(rl_hyperparameters)
rl_hyperparameters_v2.update({"learning_rate": 0.0003, "gamma": 0.99, "epsilon": 0.3,
                              "fairness": 1, "domain_randomization": 1, "constraint_estimate": "deterministic"})
est_v2 = make_estimator(rl_hyperparameters_v2, "ppo-inventory-v2")
est_v2.fit({"training": train_s3}, wait=True, logs="Training")
# ablation: v2 settings without the fairness constraints (measures the price of fairness)
est_v2c = make_estimator({**rl_hyperparameters_v2, "fairness": 0}, "ppo-inventory-v2-cost")
est_v2c.fit({"training": train_s3}, wait=True, logs="Training")
""")
code("""
rl_hyperparameters_v3 = {**rl_hyperparameters_v2, "learning_rate": 0.003, "iterations": 400}
est_v3 = make_estimator(rl_hyperparameters_v3, "ppo-inventory-v3")
est_v3.fit({"training": train_s3}, wait=True, logs="Training")
TrainingJobAnalytics(est_v3.latest_training_job.name, metric_names=["val_cost", "val_supB", "lambda_B"]).dataframe().tail(10)
""")
code("""
# OPTIONAL: SageMaker Hyperparameter Tuning over lr / gamma / exploration (6 jobs, about $0.60). Set True to run.
RUN_TUNING = False
if RUN_TUNING:
    from sagemaker.tuner import HyperparameterTuner, ContinuousParameter
    tuner = HyperparameterTuner(make_estimator({**rl_hyperparameters_v2, "iterations": 150}, "ppo-hpo"),
                                objective_metric_name="val_cost", objective_type="Minimize",
                                metric_definitions=metric_definitions, max_jobs=6, max_parallel_jobs=3,
                                hyperparameter_ranges={"learning_rate": ContinuousParameter(1e-4, 3e-3, "Logarithmic"),
                                                       "gamma": ContinuousParameter(0.95, 0.995),
                                                       "epsilon": ContinuousParameter(0.15, 0.6)})
    tuner.fit({"training": train_s3})
    display(tuner.analytics().dataframe().sort_values("FinalObjectiveValue").head())
""")

md("## Step 3 - Evaluate on 200 held-out *true-world* years (normal and stress)")
code("""
# download the three trained models into outputs/models/<tag>/ and run the evaluation script
for est, tag in [(rl_estimator, "ppo_v1"), (est_v2c, "ppo_v2_cost"), (est_v2, "ppo_v2"), (est_v3, "ppo_v3")]:
    d = f"outputs/models/{tag}"; os.makedirs(d, exist_ok=True)
    sagemaker.s3.S3Downloader.download(est.model_data, d)
    tarfile.open(f"{d}/model.tar.gz").extractall(d)
!python evaluate.py
R = json.load(open("outputs/results.json"))
pd.DataFrame([{"policy": a["policy"], "cost normal": round(a["total_cost"]), "cost stress": round(b["total_cost"]),
               "fill": round(a["fill_rate"], 4), "worst store": round(a["worst_store_fill"], 4),
               "stress fill": round(b["fill_rate"], 4), "supplier B": round(a["supplierB_share"], 3)}
              for a, b in zip(R["test_normal"], R["test_stress"])])
""")
code("""
reward_history = [r["train_reward"] for r in R["curves"]["PPO v3 final"]]
episodes = range(len(reward_history))
plt.plot(episodes, reward_history)
plt.xlabel('Iterations (64 simulated years each)'); plt.ylabel('Rewards'); plt.title('Reward Over Time')
plt.show()
from IPython.display import Image
for c in ["reward_history", "validation_cost", "cost_comparison", "fill_by_store", "stress_behaviour"]:
    display(Image(f"outputs/charts/{c}.png", width=750))
""")

md("## Step 3b - Deploy the final model (v3) as a real-time endpoint and ask it for this week's orders")
code("""
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer
model = PyTorchModel(model_data=est_v3.model_data, role=role, entry_point="inference.py", source_dir="src",
                     framework_version="2.1", py_version="py310", sagemaker_session=sess)
predictor = model.deploy(initial_instance_count=1, instance_type="ml.m5.large",
                         serializer=JSONSerializer(), deserializer=JSONDeserializer())
request = {"week": 22, "stores": [
    {"store_id": 0, "on_hand": 410, "on_order_A": 260, "recent_sales": [231, 248, 260, 255],
     "stockout_weeks_last4": 1, "late_rate_A": 0.45, "dc_rationing": 0.8, "ytd_sold": 4300, "ytd_demand": 4420},
    {"store_id": 5, "on_hand": 60, "on_order_A": 40, "recent_sales": [36, 41, 39, 44],
     "late_rate_A": 0.45, "ytd_sold": 700, "ytd_demand": 718}]}
pd.DataFrame(predictor.predict(request)["recommendations"])
""")

md("## Clean up (stops the endpoint charges)")
code("""
predictor.delete_endpoint()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "conda_pytorch_p310", "language": "python",
                                                  "name": "conda_pytorch_p310"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(HERE, "sagemaker_rl_inventory.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote sagemaker_rl_inventory.ipynb")
