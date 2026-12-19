# Week 6 video script: RL plan for retail inventory management

Target length 5–7 minutes. 883 words; at a relaxed 140 words per minute that is about 6.3 minutes, plus pauses. The words match the speaker notes in the PowerPoint.

**Recording tips:** use PowerPoint's *Slide Show → Record* so slides and voice stay in sync. On slide 5, point at the bars as you mention them, and on slide 6 pause briefly between technical and ethical items.

## Slide 1: Title & problem hook  (0:00 – 0:50)

Hi, this is my Week 6 project plan: applying reinforcement learning to retail inventory management. Retailers lose a huge amount of money to inventory that's in the wrong place at the wrong time. IHL Group estimated that out-of-stocks plus overstocks cost retailers about 1.77 trillion dollars worldwide in 2023, and about two thirds of that was out-of-stocks. My scenario is a six-store chain that still reorders with a static min/max rule. In my simulation, that rule loses about 19 percent of demand to stockouts. I'll cover the problem, my RL design, the training plan, a prototype that tests the idea, and the challenges and ethics.

## Slide 2: The business problem  (0:50 – 1:50)

Here's the problem. A downtown flagship sells about 220 units a week, and two rural stores sell 35 to 45. They all order from one national supplier with limited weekly truck capacity, so they compete for stock. Mistakes cost money both ways. A lost sale costs about 20 dollars in margin and goodwill. A unit on the shelf costs 25 cents a week. The national supplier is cheap but late 12 percent of the time. A small regional supplier is faster and more reliable but costs a bit more. Demand is seasonal, with a holiday spike and random shocks the forecast can't see, as the chart shows. The current rule ignores all of this. It reaches only a 81 percent fill rate, with a stockout in 28 percent of store-weeks.

## Slide 3: RL model design  (1:50 – 2:52)

Here's the RL formulation. Each store, each week, is one decision. The state holds what a good planner would check: stock on hand and on order in weeks of cover, recent sales against forecast, the season, the supplier's recent on-time rate, and the distribution center's remaining capacity. The action is how far to top up, as an order-up-to level, plus which supplier to use. That's sixteen choices in the prototype and a continuous adjustment on top of a base-stock order in Week 7. The reward is negative total cost: holding, shortage, ordering, overflow and supplier premium, plus fairness terms. All stores share one policy. Because the state is in weeks of cover, the same policy fits a tiny rural store and the flagship, and a new store starts with a trained policy.

## Slide 4: Training & adaptation plan  (2:52 – 3:57)

Training happens in five steps. First, at least two years of sales, stock and supplier delivery history. Stockouts hide true demand, so that data has to be uncensored. Second, I calibrate a simulator from the history and validate it on a held-out year. Third, I pre-train: first imitate today's rule, then train with PPO over thousands of simulated years. Fourth, shadow mode: the policy only recommends while planners keep deciding. Fifth, a canary rollout in one or two stores with guardrails and an automatic fallback. I chose PPO because its clipped updates are stable and it handles continuous inputs. Published work also shows deep RL can match or beat classic heuristics on lost-sales and dual-sourcing problems. To adapt, season flags are in the state, a trend feature catches sudden shifts, drift monitors trigger re-calibration, and the policy is fine-tuned weekly.

## Slide 5: Prototype evidence  (3:57 – 4:58)

To test the idea, I built a prototype. I generated two years of synthetic sales history, calibrated a simulator from it, and trained a tabular Q-learning agent that shares one Q-table across all six stores. Then I tested it on 200 unseen years. Compared with the legacy rule, it cuts annual cost by about 67 percent and raises fill rate from 81 to 98 percent. But it doesn't yet beat a well-tuned base-stock policy. In a normal year it costs about 34 percent more, because a 126-state table is too coarse. In the stress year, with a demand surge and a supplier disruption, it ties base-stock, and it learns on its own to shift volume to the reliable regional supplier. So tuned base-stock is the bar Week 7 has to clear.

## Slide 6: Challenges & ethical considerations  (4:58 – 5:59)

Now challenges and ethics. Unpredictable demand is handled with trend features, stress-year training, a safety-stock guardrail and planner overrides. Scaling comes from the shared policy and product clustering. Data quality is a real gap: stockouts hide demand, and there's no history for the regional supplier because the old rule never used it, so I'll use uncensoring and conservative priors. Ethically, a cost-only reward is biased toward big stores, because a lost sale at a rural store counts for fewer dollars, so rural customers would quietly get worse service. The reward weights small-store stockouts more, and there's a per-store fill-rate floor. To protect small local suppliers, there's a supplier-share floor and phased changes. Scarce stock is rationed pro-rata, and every order comes with an explanation, an audit log and a kill switch.

## Slide 7: Expected impact & Week 7  (5:59 – 6:53)

Here's what success looks like. Every store, rural ones included, should reach at least a 97 percent fill rate. The RL policy should cost at least 5 percent less than tuned base-stock in a normal year and 10 percent less in a stress year. At least 15 percent of volume should stay with small regional suppliers. In Week 7 I'll turn the prototype into a full Gymnasium environment and train PPO to learn corrections on top of base-stock instead of starting from scratch. Fairness becomes a formal constraint, and I'll test on 200 held-out years plus stress tests. The code, results and full report are in the repository linked here. Thank you for watching.

