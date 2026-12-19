"""Week 8: course-progression figure for the portfolio (the other charts are reused from Weeks 3-7)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "charts")
os.makedirs(OUT, exist_ok=True)

TIER = {
    "Tabular value-based": "#9DB8E0",
    "Policy gradient / deep RL": "#2A7AD6",
    "Hierarchical / multi-agent": "#1BAF7A",
}
WEEKS = [
    (1, "Ad placement", "Q-learning", "NumPy, Gym API", "Tabular value-based", False),
    (2, "Pharma supply", "ε-greedy, softmax, UCB", "NumPy, 10 seeds", "Tabular value-based", False),
    (3, "CartPole", "Q-learning vs REINFORCE", "TensorFlow/Keras", "Policy gradient / deep RL", False),
    (4, "Dynamic pricing", "Tuned Q-learning", "SageMaker endpoint", "Tabular value-based", True),
    (5, "Drone delivery", "3-level HRL, 4 agents", "Custom Gymnasium env", "Hierarchical / multi-agent", False),
    (6, "Inventory plan", "Shared Q-table prototype", "Word report, plan", "Tabular value-based", False),
    (7, "Inventory PPO", "PPO + Lagrangian", "PyTorch, SageMaker", "Policy gradient / deep RL", True),
]

fig, ax = plt.subplots(figsize=(11, 3.6), dpi=200)
ax.set_xlim(0.4, 7.6)
ax.set_ylim(-0.08, 1.12)
ax.axis("off")
ax.plot([0.6, 7.4], [0.0, 0.0], color="#888", lw=1.2, zorder=0)
for wk, title, algo, tools, tier, cloud in WEEKS:
    col = TIER[tier]
    dark = tier != "Tabular value-based"
    box = FancyBboxPatch((wk - 0.45, 0.18), 0.9, 0.9, boxstyle="round,pad=0.01,rounding_size=0.05",
                         fc=col, ec="#333" if cloud else "none", lw=1.6 if cloud else 0)
    ax.add_patch(box)
    tc = "white" if dark else "#1a1a1a"
    ax.text(wk, 0.98, f"Week {wk}", ha="center", va="center", fontsize=8.5, color=tc, weight="bold")
    ax.text(wk, 0.80, title, ha="center", va="center", fontsize=8.5, color=tc, weight="bold")
    ax.text(wk, 0.58, algo, ha="center", va="center", fontsize=7.2, color=tc, wrap=True)
    ax.text(wk, 0.38, tools, ha="center", va="center", fontsize=7.2, color=tc)
    ax.plot([wk], [0.0], "o", color=col, ms=7, mec="#333" if cloud else col)
    ax.plot([wk, wk], [0.0, 0.18], color="#888", lw=0.8, zorder=0)
handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in TIER.values()]
labels = list(TIER.keys())
handles.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec="#333", lw=1.6))
labels.append("Trained and deployed on AWS SageMaker")
ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=8)
ax.set_title("From a 12-state Q-table to a constrained deep-RL agent in the cloud: seven weeks of projects",
             fontsize=11, weight="bold", loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "course_progression.png"), bbox_inches="tight")
print("wrote", os.path.join(OUT, "course_progression.png"))
