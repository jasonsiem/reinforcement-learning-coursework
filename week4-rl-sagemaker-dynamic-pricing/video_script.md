# Video Script: RL Dynamic Pricing on Amazon SageMaker (Week 4)

About 845 spoken words, roughly 5.8 minutes at 145 words per minute, plus about 60-80 seconds for the three short screen demos. That lands at about 6.9 minutes, inside the 5-7 minute window. If you run long, skip the optional demo on slide 2. The narration is the same text as the speaker notes in the deck.

## Before you record

1. Run `sagemaker_rl_pricing.ipynb` on SageMaker through the deploy and test cells, so the training jobs, the tuning job, CloudWatch logs and the endpoint exist to show on screen.
2. Put your endpoint URL and S3 path into slide 7 (set `ENDPOINT_URL` and `S3_URI`, then rerun `python build_deck.py`, or edit the slide by hand).
3. Record with PowerPoint **Slide Show > Record** (the notes act as a teleprompter), or with Zoom, Teams or OBS so you can switch to the AWS console.
4. Delete the endpoint afterwards (last notebook cell).

**Numbers to get right:** list price 46,004 per season; markdown rule -3.6%; RL v1 (assignment defaults) 42,518 (-7.6%); RL v2 tuned 48,962 (+6.4%, 9.7 price changes); deployed v3 48,588 (+5.6%, 4.6 changes, 97.8% of DP); DP benchmark 49,664 (+8.0%). Leftover units: 3,302 at list vs 906 with RL.

## Slide 1 (starts about 0:00): Pricing a Christmas best-seller with Q-learning

*On screen:* Title slide. Point at the three gold numbers, then the 'Why reinforcement learning?' panel.

Hi, this is my Week 4 project: deploying and optimizing a reinforcement learning model on Amazon SageMaker for dynamic pricing.

The scenario is an online gift retailer, using real data from the UCI Online Retail dataset. I picked a Christmas best-seller, a paper chain kit listed at two ninety-five. The retailer buys the season's stock once, then re-prices every Monday for thirteen weeks.

That is a sequential decision. Discount in September and you run short for the November peak. Price too high and you're left with decorations in January. Demand is uncertain and there's no labelled "correct price," so learning from rewards fits.

The headline: the deployed model earns 5.6 percent more per season than the fixed list price, which is 98 percent of the best achievable.

## Slide 2 (starts about 0:53): Real transactions calibrate the pricing simulator

*On screen:* Point at the November peak in the chart, then walk down the four state/action/reward cards. **Optional demo (15 s):** show `data/processed/demand_params.json` or the S3 bucket listing.

First, the data. The UCI file has about 541 thousand order lines. I removed cancellations, non-UK orders and non-product lines like postage.

For this product I fitted three things. Weekly seasonality: demand grows about 6 times from September to late November. Price elasticity, about minus 1.5, using week fixed effects so the Christmas ramp-up isn't mistaken for a price effect. And how noisy weekly demand is. These drive a simulator, and the cleaned data plus parameters went to S3.

On the right is the RL setup. The state is the week, stock compared with demand still expected, and site traffic. The action is one of nine prices, 0.6 to 1.4 times list. The reward is weekly revenue, plus clearance value for leftover stock.

## Slide 3 (starts about 1:43): Q-learning trained, tuned and served on SageMaker

*On screen:* **Screen demo (30-40 s):** SageMaker console > Training jobs (show the v1 job and its metrics), then Hyperparameter tuning jobs, then CloudWatch Logs for one job (the `episode=... val_total=...` lines).

Here's the SageMaker pipeline. Data sits in S3. A training job in script mode runs my train dot py on an ml.m5.large. Every two thousand episodes it scores its policy on two hundred validation seasons, and metric definitions send those numbers to CloudWatch. That's how I monitored training. A hyperparameter tuning job then ran twelve Bayesian trials. SageMaker saves the final model to S3 and deploys it to a real-time endpoint: JSON in, price out.

The algorithm is tabular Q-learning, which suits nine discrete prices and is easy to explain to a pricing manager.

I compare against four benchmarks: list price, the best fixed price, a typical markdown rule, and dynamic programming that knows the true demand model. That last one is an upper bound no real retailer has.

## Slide 4 (starts about 3:12): First training run: the example settings lose to list price

*On screen:* Point at the grey v1 curve sitting below the orange list-price line.

My first training job used the assignment's example settings: learning rate 0.01, discount 0.95, exploration starting at one. CloudWatch showed the problem early. That model earned 42,518 pounds per test season, 7.6 percent less than just leaving the price alone.

I hit four challenges. The learning rate was too small and eight stock buckets too coarse. Rewards are noisy, since traffic and random demand swing weekly sales a lot. Prices in the data were confounded with the season, which the elasticity fit handles. And once tuned, the agent changed its price about 10 times in thirteen weeks. That would confuse customers and overload the team.

## Slide 5 (starts about 3:55): Optimization: tuning, schedules and reward shaping

*On screen:* Point at the best trial bar, then the four numbered steps.

To optimize, I first tuned hyperparameters: twenty-four trials locally and twelve in the SageMaker tuner, same ranges. The learning rate mattered most. Almost every trial below about 0.05 did worse than list price. The best was about 0.17, with gamma 0.96 and 20 stock buckets.

Second, the learning and exploration rates decay, training runs a hundred and fifty thousand episodes, and I keep the best validation checkpoint. Third, stock is measured relative to demand still expected, so one table works for any opening stock.

Fourth, I reshaped the reward: a small penalty each time the price moves, with the current price added to the state. Price changes fell from 9.7 to 4.6 per season for under one percent of revenue. That's the version I deployed.

## Slide 6 (starts about 4:47): Result: +5.6% revenue per season, with less stock left over

*On screen:* **Screen demo (30 s):** in the notebook, run the 'Test the endpoint' cell and the what-if table cell. Show the price falling as stock rises.

These are results on one thousand held-out seasons, the same for every policy.

The markdown rule many retailers use loses 3.6 percent against list price, because it discounts too early. The deployed RL model gains 5.6 percent. That's about 2,584 pounds more per season for one product, with about 2,396 fewer units to clear after Christmas.

For the business, the Monday markdown stops being a gut call. The model discounts only when stock runs ahead of plan, and holds or raises the price into the November peak when stock is short. The pricing system calls the endpoint and a manager signs off. It even reports how much training evidence sits behind each answer. And it stayed ahead of list price when I changed the true elasticity or demand level.

## Slide 7 (starts about 6:15): Takeaways, next steps and links

*On screen:* End on the call to action and look at the camera.

Three takeaways. Default hyperparameters were worse than doing nothing, so tuning was the biggest lever. A benchmark shows how much is still on the table. And the reward is a business decision: here, a little revenue for much steadier prices.

Next, I'd price many products together, where prices interact. That needs deep RL like DQN or PPO, which SageMaker RL supports through Ray RLlib. I'd also learn elasticity from small live price tests and retrain weekly.

The endpoint, S3 and dataset links are on this slide. Thanks for watching. I'd welcome your feedback and questions, especially which pricing or inventory decisions you'd trust an RL agent with.

