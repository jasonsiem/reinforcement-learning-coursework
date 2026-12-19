# Week 8: Career Portfolio

[`Week8_RL_Career_Portfolio.pdf`](Week8_RL_Career_Portfolio.pdf) collects the four strongest projects from this course. Each one covers the business problem, methods and tools, challenges, results and career relevance, with charts and code excerpts. The PDF also has a reflective summary.

| Order | Project | Folder |
|---|---|---|
| 1 | Retail inventory with constrained PPO | [`week7-rl-retail-inventory-ppo`](../week7-rl-retail-inventory-ppo) |
| 2 | Dynamic pricing with Q-learning on SageMaker | [`week4-rl-sagemaker-dynamic-pricing`](../week4-rl-sagemaker-dynamic-pricing) |
| 3 | Multi-agent drone delivery with hierarchical RL | [`week5-rl-multi-agent-drone-hrl`](../week5-rl-multi-agent-drone-hrl) |
| 4 | Q-learning vs. REINFORCE on CartPole | [`week3-rl-qlearning-vs-reinforce`](../week3-rl-qlearning-vs-reinforce) |

## Rebuild

```bash
pip install python-docx matplotlib pywin32
python make_charts.py       # outputs/charts/course_progression.png
python build_portfolio.py   # DOCX, plus a PDF through Microsoft Word on Windows
```

The script reuses charts from the Week 3–7 folders next to this one.
