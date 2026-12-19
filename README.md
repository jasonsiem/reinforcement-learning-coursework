# Reinforcement Learning Coursework

Eight projects from the Reinforcement Learning course in my M.S. in Data Science at Concordia University, St. Paul (Nov–Dec 2026). Each one frames a business decision as an RL problem, builds the environment, trains an agent and tests it on held-out episodes against the rules a business would actually use. Two of the projects are trained and deployed on AWS SageMaker.

![Course progression](week8-rl-career-portfolio/outputs/charts/course_progression.png)

## Highlights

| Project | Method | Result on held-out tests |
|---|---|---|
| [Retail inventory optimization](week7-rl-retail-inventory-ppo) | PPO + Lagrangian constraints, PyTorch, SageMaker | −60% stress-year cost vs. a tuned base-stock rule; every store ≥ 99.6% fill |
| [Dynamic pricing](week4-rl-sagemaker-dynamic-pricing) | Tuned Q-learning, SageMaker endpoint, UCI Online Retail data | +5.6% revenue per season vs. list price; 97.8% of a perfect-knowledge benchmark |
| [Multi-agent drone delivery](week5-rl-multi-agent-drone-hrl) | 3-level hierarchical RL, custom Gymnasium env | +130 team reward per shift vs. greedy dispatch; crashes 3.9 → 1.1 per shift |
| [Q-learning vs. REINFORCE](week3-rl-qlearning-vs-reinforce) | Tabular Q-learning vs. TensorFlow policy gradient | REINFORCE reached the balancing threshold 2.8× faster over 5 seeds |

## All projects

| Week | Folder | Topic |
|---|---|---|
| 1 | [`week1-rl-ad-placement`](week1-rl-ad-placement) | Q-learning for ad placement (CTR and ROI) |
| 2 | [`week2-rl-supply-chain-exploration`](week2-rl-supply-chain-exploration) | Exploration vs. exploitation in a pharmaceutical supply chain |
| 3 | [`week3-rl-qlearning-vs-reinforce`](week3-rl-qlearning-vs-reinforce) | Value-based vs. policy-based methods on CartPole |
| 4 | [`week4-rl-sagemaker-dynamic-pricing`](week4-rl-sagemaker-dynamic-pricing) | Dynamic pricing trained, tuned and deployed on AWS SageMaker |
| 5 | [`week5-rl-multi-agent-drone-hrl`](week5-rl-multi-agent-drone-hrl) | Multi-agent drone delivery: when to cooperate vs. compete |
| 6 | [`week6-rl-retail-inventory-plan`](week6-rl-retail-inventory-plan) | Plan and feasibility prototype for retail inventory RL |
| 7 | [`week7-rl-retail-inventory-ppo`](week7-rl-retail-inventory-ppo) | The Week 6 plan implemented with PPO on SageMaker |
| 8 | [`week8-rl-career-portfolio`](week8-rl-career-portfolio) | Career portfolio of the strongest projects |

Each folder has its own README with the design, how to run it, full results and APA references. Most also include a 7-slide deck with speaker notes and a video script.

## Running the code

Python 3.10+. Each project lists its packages in `requirements.txt` or its README; runs are seeded, so the defaults reproduce the reported numbers. The Week 4 notebook downloads the UCI Online Retail dataset (Chen, 2015) itself; the raw file is not stored here.

All data is synthetic or public. No employer or client data is used.

## About me

Jason Siem · data and machine-learning engineer · Tampa, FL · [github.com/jasonsiem](https://github.com/jasonsiem)
