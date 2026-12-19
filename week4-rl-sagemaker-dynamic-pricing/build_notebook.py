"""Builds sagemaker_rl_pricing.ipynb (run once; the notebook is what you upload to SageMaker)."""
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
# Week 4: Deploy and Optimize an RL Dynamic-Pricing Model on Amazon SageMaker

**Business problem:** weekly pricing of a seasonal Christmas product (UCI Online Retail, item 22086 *Paper Chain Kit 50's Christmas*) with a fixed stock bought before the season.
**Algorithm:** tabular Q-learning (`src/train.py`) trained on a demand simulator fitted to the real transactions (`prepare_data.py`).
**SageMaker pieces used:** S3 data channel → Training Job (script mode, scikit-learn container) → CloudWatch metrics → Hyperparameter Tuning Job → final Training Job → real-time Endpoint.

Run the cells top to bottom on a notebook instance (ml.t3.medium is enough). Upload the whole project folder (or `week4_project.zip`) to the Jupyter home first.
**Cost:** each training job runs on ml.m5.large (about $0.12 per hour, a few minutes each). The tuning job runs 12 jobs. The endpoint is ml.t2.medium (about $0.06 per hour). Run the last cell to delete the endpoint when you finish recording.
""")

md("## Step 2: Set up the environment")
code("""
# The assignment suggests `pip install sagemaker boto3 tensorflow`. TensorFlow is not needed:
# the agent is pure NumPy, so it runs in the lightweight scikit-learn container.
!pip install -q -U "sagemaker>=2.200,<3" boto3
""")
code("""
import os, json, zipfile, tarfile, time
import boto3, sagemaker
import numpy as np, pandas as pd
from sagemaker import get_execution_role
from sagemaker.sklearn.estimator import SKLearn

if os.path.exists("week4_project.zip") and not os.path.exists("src"):
    zipfile.ZipFile("week4_project.zip").extractall(".")

sess = sagemaker.Session()
role = get_execution_role()            # the notebook's IAM role (needs S3 + SageMaker access)
region = sess.boto_region_name
account = boto3.client("sts").get_caller_identity()["Account"]
bucket = f"my-rl-bucket-{account}-{region}"   # S3 bucket names must be globally unique
prefix = "rl-dynamic-pricing"
print("region:", region, "| bucket:", bucket, "| role:", role.split("/")[-1])
""")

md("## Step 3: Select and prepare the dataset, then upload it to S3")
code("""
# If data/processed/ is missing, download the UCI Online Retail data and rebuild it (about 2 minutes).
if not os.path.exists("data/processed/demand_params.json"):
    os.makedirs("data/raw", exist_ok=True)
    !wget -q -O data/raw/online_retail.zip "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
    !cd data/raw && unzip -o -q online_retail.zip
    !pip install -q openpyxl
    !python prepare_data.py
weekly = pd.read_csv("data/processed/weekly_sales.csv", parse_dates=["week_start"])
params = json.load(open("data/processed/demand_params.json"))
print(params["product"], "| list price GBP", params["list_price"], "| elasticity", params["elasticity"])
weekly.tail(14)
""")
code("""
s3 = boto3.client("s3")
existing = [b["Name"] for b in s3.list_buckets()["Buckets"]]
if bucket not in existing:
    if region == "us-east-1":
        s3.create_bucket(Bucket=bucket)
    else:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
train_s3 = sess.upload_data("data/processed", bucket=bucket, key_prefix=f"{prefix}/data")
print("training channel:", train_s3)
!aws s3 ls {train_s3}/
""")
code("""
# Access the dataset from S3 (as in the assignment's Step 3)
s3r = boto3.resource("s3")
dataset_uri = f"{train_s3}/weekly_sales.csv"
obj = s3r.Object(bucket, f"{prefix}/data/weekly_sales.csv").get()
print(dataset_uri); pd.read_csv(obj["Body"]).head()
""")

md("""
## Step 4: The RL environment and model

`src/pricing_env.py` is a Gym-style environment (`reset()` / `step(action)`):

| | Definition |
|---|---|
| **State** | week (1-13), inventory on hand (as a ratio to the demand still expected at list price), site traffic (low / normal / high) |
| **Action** | one of 9 prices: 0.6x to 1.4x the GBP 2.95 list price |
| **Reward** | revenue that week, plus salvage value of leftover stock at season end (optional penalty per price change) |
| **Demand** | negative binomial around `base[week] x traffic x (price/list)^elasticity`, fitted from the transactions |

Quick local check before we pay for any instance:
""")
code("""
import sys; sys.path.insert(0, "src")
from pricing_env import PricingEnv, StaticPolicy, DPPolicy, MarkdownRulePolicy, evaluate, make_scenarios
env = PricingEnv(params, seed=0)
state = env.reset(); print("reset ->", state)
state, reward, done, info = env.step(4); print("step(list price) ->", state, round(reward, 2), info)
scen = make_scenarios(env, 300, seed=2026)
for name, pol in [("list price", StaticPolicy(4)), ("markdown rule", MarkdownRulePolicy()), ("DP benchmark", DPPolicy(env))]:
    print(f"{name:14s} revenue+salvage per season: GBP {evaluate(env, pol, scen)[0]['total']:,.0f}")
""")

md("## Step 5: Train the RL model as a SageMaker training job (v1 = the assignment's example hyperparameters)")
code("""
metric_definitions = [   # SageMaker parses these from the job's stdout and sends them to CloudWatch
    {"Name": "val_total",         "Regex": r" val_total=([0-9\\.]+)"},
    {"Name": "train_reward",      "Regex": r"train_reward=([0-9\\.]+)"},
    {"Name": "val_sell_through",  "Regex": r"val_sell_through=([0-9\\.]+)"},
    {"Name": "val_price_changes", "Regex": r"val_price_changes=([0-9\\.]+)"},
    {"Name": "final_val_total",   "Regex": r"final_val_total=([0-9\\.]+)"},
]
rl_hyperparameters_v1 = {          # the example values from the assignment brief
    "episodes": 20000, "alpha": 0.01, "alpha_min": 0.01, "gamma": 0.95,
    "epsilon": 1.0, "epsilon_min": 0.05, "epsilon_decay_frac": 0.5, "inv_buckets": 8,
}

def make_estimator(hp, job_prefix):
    return SKLearn(entry_point="train.py", source_dir="src", framework_version="1.2-1", py_version="py3",
                   role=role, instance_type="ml.m5.large", instance_count=1,
                   hyperparameters=hp, metric_definitions=metric_definitions,
                   output_path=f"s3://{bucket}/{prefix}/models", base_job_name=job_prefix,
                   enable_sagemaker_metrics=True, sagemaker_session=sess)

est_v1 = make_estimator(rl_hyperparameters_v1, "rl-pricing-v1")
est_v1.fit({"training": train_s3}, wait=True, logs=True)
""")
code("""
# Monitor: the same metrics are in CloudWatch (Metrics > /aws/sagemaker/TrainingJobs) and the raw
# logs in CloudWatch Logs > /aws/sagemaker/TrainingJobs > <job name>/algo-1-...
from sagemaker.analytics import TrainingJobAnalytics
job_v1 = est_v1.latest_training_job.name
print(f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/log-group/$252Faws$252Fsagemaker$252FTrainingJobs$3FlogStreamNameFilter$3D{job_v1}")
TrainingJobAnalytics(job_v1, metric_names=["val_total", "train_reward"]).dataframe().tail(10)
""")

md("""
## Step 6: Optimize: SageMaker Hyperparameter Tuning job

v1 learns too slowly (alpha = 0.01) and its state is too coarse (8 inventory buckets). It ends up *below* a fixed list price.
The tuner searches learning rate, discount factor, exploration schedule and state resolution, and maximizes `final_val_total`: revenue plus salvage on 200 validation seasons.
""")
code("""
from sagemaker.tuner import HyperparameterTuner, ContinuousParameter, IntegerParameter
base_hp = dict(rl_hyperparameters_v1, episodes=60000, alpha_min=0.01, epsilon_min=0.02)
ranges = {
    "alpha": ContinuousParameter(0.02, 0.5, scaling_type="Logarithmic"),
    "gamma": ContinuousParameter(0.90, 1.0),
    "epsilon_decay_frac": ContinuousParameter(0.2, 0.9),
    "inv_buckets": IntegerParameter(8, 20),
}
tuner = HyperparameterTuner(make_estimator(base_hp, "rl-pricing-hpo"), objective_metric_name="final_val_total",
                            objective_type="Maximize", hyperparameter_ranges=ranges, metric_definitions=metric_definitions,
                            strategy="Bayesian", max_jobs=12, max_parallel_jobs=2)   # raise parallel jobs if your quota allows
tuner.fit({"training": train_s3}, wait=True)
hpo = tuner.analytics().dataframe().sort_values("FinalObjectiveValue", ascending=False)
hpo[["TrainingJobName", "alpha", "gamma", "epsilon_decay_frac", "inv_buckets", "FinalObjectiveValue"]]
""")
code("""
best = hpo.iloc[0]
rl_hyperparameters_final = dict(base_hp, alpha=float(best["alpha"]), gamma=float(best["gamma"]),
                                epsilon_decay_frac=float(best["epsilon_decay_frac"]),
                                inv_buckets=int(float(best["inv_buckets"])), episodes=150000)
# Reward shaping (optional, see README): add price_change_penalty to discourage week-to-week price churn.
# FINAL_PENALTY = 0.1 was selected by run_local.py: -0.8% revenue vs. v2 for half the price changes. 0.0 = plain v2.
FINAL_PENALTY = 0.1
if FINAL_PENALTY > 0:
    rl_hyperparameters_final.update(price_change_penalty=FINAL_PENALTY, episodes=300000)
print(rl_hyperparameters_final)
est_final = make_estimator(rl_hyperparameters_final, "rl-pricing-final")
est_final.fit({"training": train_s3}, wait=True, logs=False)
print("model artifact (saved to S3 by SageMaker):", est_final.model_data)
""")

md("### Evaluate the trained model on 1,000 held-out seasons against the business baselines")
code("""
!aws s3 cp {est_final.model_data} model.tar.gz --quiet
os.makedirs("final_model", exist_ok=True); tarfile.open("model.tar.gz").extractall("final_model")
from pricing_env import Discretiser, QPolicy
cfg = json.load(open("final_model/model_config.json"))
q_pol = QPolicy(np.load("final_model/q_table.npy"), Discretiser(env, cfg["inv_buckets"], with_price=cfg["with_price"]))
test = make_scenarios(env, 1000, seed=2026)
rows = {}
for name, pol in [("List price", StaticPolicy(4)), ("Markdown rule", MarkdownRulePolicy()),
                  ("RL (SageMaker)", q_pol), ("DP benchmark", DPPolicy(env))]:
    rows[name] = evaluate(env, pol, test)[0]
res = pd.DataFrame(rows).T[["total", "revenue", "salvage", "sell_through", "leftover", "lost_sales", "price_changes", "avg_price"]]
res["vs_list_%"] = 100 * (res.total / res.loc["List price", "total"] - 1)
res.round(2)
""")

md("## Step 7: Deploy the model to a real-time endpoint")
code("""
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer
endpoint_name = "rl-pricing-endpoint"
predictor = est_final.deploy(initial_instance_count=1, instance_type="ml.t2.medium", endpoint_name=endpoint_name,
                             serializer=JSONSerializer(), deserializer=JSONDeserializer())
print(f"https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/endpoints/{endpoint_name}")
""")
code("""
# Test the endpoint (as in the assignment's Step 7)
predictor = sagemaker.predictor.Predictor(endpoint_name=endpoint_name, serializer=JSONSerializer(),
                                          deserializer=JSONDeserializer())
input_data = {"week": 9, "inventory": 9000, "traffic": "normal", "current_price": 2.95}
result = predictor.predict(input_data)
print(json.dumps(result, indent=2))
""")
code("""
# What-if table for the pricing team: recommended price by stock position in week 9
batch = [{"week": 9, "inventory": int(r * env.remaining_base[8]), "traffic": tr}
         for tr in ["low", "normal", "high"] for r in [0.5, 0.8, 1.0, 1.2, 1.5]]
pd.DataFrame(predictor.predict(batch))[["traffic", "inventory", "inventory_ratio", "recommended_price", "expected_demand_this_week"]]
""")
code("""
# Same call with plain boto3, which is what a pricing service would use
rt = boto3.client("sagemaker-runtime")
resp = rt.invoke_endpoint(EndpointName=endpoint_name, ContentType="application/json",
                          Body=json.dumps({"week": 12, "inventory": 1500, "traffic": "high"}))
print(resp["Body"].read().decode())
""")

md("## Step 8: Business impact: replay one overstocked season week by week through the endpoint")
code("""
env_demo = PricingEnv(params, seed=5)
s = env_demo.reset(initial_inventory=int(1.4 * env.expected_season_demand), traffic=1)
log, done, price = [], False, params["list_price"]
while not done:
    week, inv, tr = s
    rec = predictor.predict({"week": week + 1, "inventory": inv, "traffic": params["traffic_levels"][tr],
                             "current_price": price})
    price = rec["recommended_price"]
    a = int(np.argmin(np.abs(env_demo.prices - rec["recommended_price"])))
    s, r, done, info = env_demo.step(a)
    log.append({"week": week + 1, "traffic": rec["traffic"], "stock_start": inv, "price": rec["recommended_price"],
                "units_sold": info["sold"], "revenue": round(info["revenue"], 2)})
demo = pd.DataFrame(log); print("season revenue GBP", round(demo.revenue.sum()), "| leftover", env_demo.inventory); demo
""")

md("## Cleanup: delete the endpoint when you have finished recording (it bills by the hour)")
code("""
# predictor.delete_endpoint(delete_endpoint_config=True)
# predictor.delete_model()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "conda_python3", "language": "python", "name": "conda_python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(HERE, "sagemaker_rl_pricing.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
print("wrote sagemaker_rl_pricing.ipynb with", len(cells), "cells")
