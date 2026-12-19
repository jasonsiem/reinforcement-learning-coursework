# Video Script: Q-Learning for Ad Placement (Week 1)

About 598 words, roughly 4.0 minutes at a natural pace of 150 words per minute. These are the same speaker notes stored in the .pptx.

**How to record:** open the deck in PowerPoint and use *Slide Show > Record* (it uses the notes as a teleprompter), or use Zoom, Teams, or OBS. Optionally spend about 20 s at the end of slide 4 showing `python ad_placement_qlearning.py` running, or `outputs/console_output.txt`.

## Slide 1 (starts about 0:00): Teaching an RL Agent Where to Place Ads

Hi, this is my Week 1 project: a reinforcement learning agent that decides which ad to show on a digital platform, with the goal of raising click-through rate and return on investment. I built a simulated ad environment in Python, designed a reward structure, and trained a Q-learning agent. Three headline results: the agent earns 62 percent more revenue per user session than a simple highest-payout rule, its test click-through rate is 13.9 percent versus 4.3 percent for random ads, and its policy matches the optimal policy in every state.

## Slide 2 (starts about 0:36): Q-learning fits a small, discrete ad-placement problem

I chose Q-learning, from Watkins and Dayan, because it is model-free: the agent learns only from observed clicks and never sees the true click rates. The discount factor lets it value keeping a user engaged, not just the next click, and the problem is small enough for a table. Instead of CartPole, I built a custom environment with the same Gym interface, reset and step. The state is one of four user segments times three engagement levels, so twelve states. The action is one of five ads. An episode is one user session of up to thirty impressions.

## Slide 3 (starts about 1:15): Rewards pay for clicks and penalize losing the user

The reward structure turns the business goal into a number. A click earns the ad's revenue minus a ten-cent impression cost and raises engagement. An ignored ad costs ten cents, and if it was irrelevant there's a fifty percent chance engagement drops. If a user already at low engagement drops again, they bounce, and the agent takes an extra one-dollar penalty. Notice the Travel ad: it pays the most per click but isn't relevant to anyone. A short-sighted rule will show it and drive users away.

## Slide 4 (starts about 1:49): A 12 × 5 Q-table, updated after every impression

Here's the core code. The Q-table is twelve by five, initialised to zeros. Each step the agent picks an ad with epsilon-greedy, explores at random with probability epsilon and otherwise exploits the best-known ad, then applies the Bellman update toward reward plus gamma times the best next-state value. I trained for thirty thousand sessions with gamma 0.95 and epsilon decaying to 0.01. One lesson: with a fixed learning rate the noisy rewards kept the policy at only two-thirds optimal; decaying alpha from 0.1 to 0.01 fixed that.

## Slide 5 (starts about 2:24): Reward per session climbed to the optimal level

This chart tracks cumulative reward per session, averaged over five hundred episodes. The orange line is the optimal policy's reward, computed separately with value iteration. Early on, while the agent explores, sessions lose about a dollar. By around twenty thousand episodes it sits on the optimal line. Sessions grew from about six to nineteen impressions because users stayed engaged, and training click-through rate more than tripled.

## Slide 6 (starts about 2:50): Q-learning beats every baseline at test time

For testing I turned exploration off and ran five thousand new users through five policies. Random ads and always showing one ad both lose money. The myopic rule earns $2.09 per session; Q-learning earns $3.39 and matches the optimum exactly. The table shows why: for bargain hunters and fitness fans the agent skips the high-paying Travel ad and shows relevant ads that keep them engaged. One caveat: myopic has a higher ROI per impression because its sessions end early, but per user the agent wins on revenue, CTR and retention.

## Slide 7 (starts about 3:26): Takeaways, next steps and references

To wrap up: reward design drives behaviour. Penalising bounces taught the agent to trade a bigger immediate payout for a longer, more valuable session, and decaying the learning rate was key to reaching the optimum. This is a simulation, so next I'd calibrate click rates on real logs, A/B test against the current ad server, and add context like device and ad fatigue using a deep Q-network or contextual bandit. References are on the slide in APA format. Thanks for watching.
