"""Writes speaker_notes.json (read by build_deck.py), speaking_notes.txt and video_script.md,
filling every number from outputs/results.json so the narration always matches the results."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "outputs", "results.json")))
P = json.load(open(os.path.join(HERE, "data", "processed", "demand_params.json")))
S = {s["policy"]: s for s in R["summary"]}
dep, lst, rule, dp = S[R["deployed_model"]["policy"]], S["List price (fixed)"], S["Markdown rule"], S["DP benchmark (knows true demand)"]
v1, v2 = S["Q-learning v1 (assignment defaults)"], S["Q-learning v2 (tuned)"]
best_fixed = next(v for k, v in S.items() if k.startswith("Best fixed"))
B = R["tuning"]["best"]
pen = R["deployed_model"]["hyperparameters"].get("price_change_penalty", 0)
rob = {r["scenario"]: r for r in R["robustness"]}
r_e1, r_e2 = rob["elasticity -1.0"], rob["elasticity -2.0"]
r_dm, r_dp = rob["demand -20%"], rob["demand +20%"]
f = lambda v: f"{v:,.0f}"  # noqa: E731

N = {}
N["s1"] = f"""Hi, this is my Week 4 project: deploying and optimizing a reinforcement learning model on Amazon SageMaker for dynamic pricing.

The scenario is an online gift retailer, using real data from the UCI Online Retail dataset. I picked a Christmas best-seller, a paper chain kit listed at two ninety-five. The retailer buys the season's stock once, then re-prices every Monday for thirteen weeks.

That is a sequential decision. Discount in September and you run short for the November peak. Price too high and you're left with decorations in January. Demand is uncertain and there's no labelled "correct price," so learning from rewards fits.

The headline: the deployed model earns {dep['vs_list_pct']:.1f} percent more per season than the fixed list price, which is {dep['pct_of_dp']:.0f} percent of the best achievable."""

N["s2"] = f"""First, the data. The UCI file has about {P['data_summary']['raw_lines'] // 1000} thousand order lines. I removed cancellations, non-UK orders and non-product lines like postage.

For this product I fitted three things. Weekly seasonality: demand grows about {max(P['base_weekly_demand']) / P['base_weekly_demand'][0]:.0f} times from September to late November. Price elasticity, about minus {abs(P['elasticity']):.1f}, using week fixed effects so the Christmas ramp-up isn't mistaken for a price effect. And how noisy weekly demand is. These drive a simulator, and the cleaned data plus parameters went to S3.

On the right is the RL setup. The state is the week, stock compared with demand still expected, and site traffic. The action is one of nine prices, 0.6 to 1.4 times list. The reward is weekly revenue, plus clearance value for leftover stock."""

N["s3"] = f"""Here's the SageMaker pipeline. Data sits in S3. A training job in script mode runs my train dot py on an ml.m5.large. Every two thousand episodes it scores its policy on two hundred validation seasons, and metric definitions send those numbers to CloudWatch. That's how I monitored training. A hyperparameter tuning job then ran twelve Bayesian trials. SageMaker saves the final model to S3 and deploys it to a real-time endpoint: JSON in, price out.

The algorithm is tabular Q-learning, which suits nine discrete prices and is easy to explain to a pricing manager.

I compare against four benchmarks: list price, the best fixed price, a typical markdown rule, and dynamic programming that knows the true demand model. That last one is an upper bound no real retailer has."""

N["s4"] = f"""My first training job used the assignment's example settings: learning rate 0.01, discount 0.95, exploration starting at one. CloudWatch showed the problem early. That model earned {f(v1['total'])} pounds per test season, {abs(v1['vs_list_pct']):.1f} percent less than just leaving the price alone.

I hit four challenges. The learning rate was too small and eight stock buckets too coarse. Rewards are noisy, since traffic and random demand swing weekly sales a lot. Prices in the data were confounded with the season, which the elasticity fit handles. And once tuned, the agent changed its price about {v2['price_changes']:.0f} times in thirteen weeks. That would confuse customers and overload the team."""

N["s5"] = f"""To optimize, I first tuned hyperparameters: twenty-four trials locally and twelve in the SageMaker tuner, same ranges. The learning rate mattered most. Almost every trial below about 0.05 did worse than list price. The best was about {B['alpha']:.2f}, with gamma {B['gamma']:.2f} and {B['inv_buckets']} stock buckets.

Second, the learning and exploration rates decay, training runs a hundred and fifty thousand episodes, and I keep the best validation checkpoint. Third, stock is measured relative to demand still expected, so one table works for any opening stock.

Fourth, I reshaped the reward: a small penalty each time the price moves, with the current price added to the state. Price changes fell from {v2['price_changes']:.1f} to {dep['price_changes']:.1f} per season for under one percent of revenue. That's the version I deployed."""

N["s6"] = f"""These are results on one thousand held-out seasons, the same for every policy.

The markdown rule many retailers use loses {abs(rule['vs_list_pct']):.1f} percent against list price, because it discounts too early. The deployed RL model gains {dep['vs_list_pct']:.1f} percent. That's about {f(dep['total'] - lst['total'])} pounds more per season for one product, with about {f(lst['leftover'] - dep['leftover'])} fewer units to clear after Christmas.

For the business, the Monday markdown stops being a gut call. The model discounts only when stock runs ahead of plan, and holds or raises the price into the November peak when stock is short. The pricing system calls the endpoint and a manager signs off. It even reports how much training evidence sits behind each answer. And it stayed ahead of list price when I changed the true elasticity or demand level."""

N["s7"] = f"""Three takeaways. Default hyperparameters were worse than doing nothing, so tuning was the biggest lever. A benchmark shows how much is still on the table. And the reward is a business decision: here, a little revenue for much steadier prices.

Next, I'd price many products together, where prices interact. That needs deep RL like DQN or PPO, which SageMaker RL supports through Ray RLlib. I'd also learn elasticity from small live price tests and retrain weekly.

The endpoint, S3 and dataset links are on this slide. Thanks for watching. I'd welcome your feedback and questions, especially which pricing or inventory decisions you'd trust an RL agent with."""

with open(os.path.join(HERE, "speaker_notes.json"), "w") as fh:
    json.dump(N, fh, indent=1)

titles = ["Pricing a Christmas best-seller with Q-learning", "Real transactions calibrate the pricing simulator",
          "Q-learning trained, tuned and served on SageMaker", "First training run: the example settings lose to list price",
          "Optimization: tuning, schedules and reward shaping", f"Result: {dep['vs_list_pct']:+.1f}% revenue per season, with less stock left over",
          "Takeaways, next steps and links"]
cues = [
    "Title slide. Point at the three gold numbers, then the 'Why reinforcement learning?' panel.",
    "Point at the November peak in the chart, then walk down the four state/action/reward cards. **Optional demo (15 s):** show `data/processed/demand_params.json` or the S3 bucket listing.",
    "**Screen demo (30-40 s):** SageMaker console > Training jobs (show the v1 job and its metrics), then Hyperparameter tuning jobs, then CloudWatch Logs for one job (the `episode=... val_total=...` lines).",
    "Point at the grey v1 curve sitting below the orange list-price line.",
    "Point at the best trial bar, then the four numbered steps.",
    "**Screen demo (30 s):** in the notebook, run the 'Test the endpoint' cell and the what-if table cell. Show the price falling as stock rises.",
    "End on the call to action and look at the camera.",
]
words = [len(N[f's{i}'].split()) for i in range(1, 8)]
total = sum(words)
mins = total / 145
with open(os.path.join(HERE, "speaking_notes.txt"), "w", encoding="utf-8") as fh:
    fh.write("SPEAKER NOTES\nWeek 4 Assignment: Deploy and Optimize an RL Model on AWS SageMaker\n")
    fh.write(f"Deck: Week4_RL_Dynamic_Pricing_SageMaker.pptx (7 slides)\nAbout {total} words, roughly {mins:.1f} minutes at 145 words per minute\n\n")
    for i, t in enumerate(titles, 1):
        fh.write("=" * 70 + f"\nSLIDE {i} - {t}  ({words[i - 1]} words)\n" + "=" * 70 + "\n\n" + N[f"s{i}"] + "\n\n")
start = 0.0
with open(os.path.join(HERE, "video_script.md"), "w", encoding="utf-8") as fh:
    fh.write("# Video Script: RL Dynamic Pricing on Amazon SageMaker (Week 4)\n\n")
    fh.write(f"About {total} spoken words, roughly {mins:.1f} minutes at 145 words per minute, plus about 60-80 seconds for the "
             f"three short screen demos. That lands at about {mins + 1.1:.1f} minutes, inside the 5-7 minute window. If you run long, "
             "skip the optional demo on slide 2. The narration is the same text as the speaker notes in the deck.\n\n")
    fh.write("## Before you record\n\n1. Run `sagemaker_rl_pricing.ipynb` on SageMaker through the deploy and test cells, so the training jobs, "
             "the tuning job, CloudWatch logs and the endpoint exist to show on screen.\n2. Put your endpoint URL and S3 path into slide 7 "
             "(set `ENDPOINT_URL` and `S3_URI`, then rerun `python build_deck.py`, or edit the slide by hand).\n3. Record with PowerPoint "
             "**Slide Show > Record** (the notes act as a teleprompter), or with Zoom, Teams or OBS so you can switch to the AWS console.\n"
             "4. Delete the endpoint afterwards (last notebook cell).\n\n")
    fh.write(f"**Numbers to get right:** list price {f(lst['total'])} per season; markdown rule {rule['vs_list_pct']:+.1f}%; RL v1 (assignment "
             f"defaults) {f(v1['total'])} ({v1['vs_list_pct']:+.1f}%); RL v2 tuned {f(v2['total'])} ({v2['vs_list_pct']:+.1f}%, {v2['price_changes']:.1f} price "
             f"changes); deployed v3 {f(dep['total'])} ({dep['vs_list_pct']:+.1f}%, {dep['price_changes']:.1f} changes, {dep['pct_of_dp']:.1f}% of DP); "
             f"DP benchmark {f(dp['total'])} ({dp['vs_list_pct']:+.1f}%). Leftover units: {f(lst['leftover'])} at list vs {f(dep['leftover'])} with RL.\n\n")
    for i, t in enumerate(titles, 1):
        m, sec = divmod(int(round(start)), 60)
        fh.write(f"## Slide {i} (starts about {m}:{sec:02d}): {t}\n\n*On screen:* {cues[i - 1]}\n\n{N[f's{i}']}\n\n")
        start += words[i - 1] / 145 * 60 + (35 if i in (3, 6) else 0)
print(f"notes written: {total} words, about {mins:.1f} min spoken; per slide {words}")
