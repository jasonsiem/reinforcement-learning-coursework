"""Calls the SageMaker serving hooks in src/train.py locally, exactly as the endpoint container does.
Usage: python test_inference.py [model_dir]   (default outputs/model)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import train  # noqa: E402

model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "outputs", "model")
model = train.model_fn(model_dir)
requests = [
    {"week": 9, "inventory": 9000, "traffic": "normal"},
    {"week": 9, "inventory": 4000, "traffic": "normal"},
    {"week": 12, "inventory": 1500, "traffic": "high"},
    {"week": 12, "inventory": 1500, "traffic": "high", "current_price": 3.54},
    {"week": 1, "inventory": 16000, "traffic": "normal"},
    {"week": 3, "inventory": 22000, "traffic": "low"},
]
for req in requests:
    body, ctype = train.output_fn(train.predict_fn(train.input_fn(json.dumps(req), "application/json"), model))
    r = json.loads(body)
    print(f"request {json.dumps(req):55s} -> price GBP {r['recommended_price']:.2f} ({r['price_multiplier']:.1f}x list), "
          f"stock ratio {r['inventory_ratio']:.2f}, expected demand {r['expected_demand_this_week']:.0f}")
body, _ = train.output_fn(train.predict_fn(train.input_fn(json.dumps(requests[:2]), "application/json"), model))
print("batch request returns", len(json.loads(body)), "recommendations")
