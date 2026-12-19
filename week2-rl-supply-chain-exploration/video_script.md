# Video Script: Exploration vs. Exploitation in a Pharmaceutical Supply Chain (Week 2)

About 703 words, roughly 4.7 minutes at a natural pace of 150 words per minute. The text is the same as the speaker notes in the .pptx.

**How to record:** open the deck in PowerPoint and use *Slide Show > Record* (the notes act as a teleprompter), or use Zoom, Teams, or OBS. To show the code running, swap a sentence or two on slide 4 for a quick look at `python supply_chain_exploration.py` or `outputs/console_output.txt`, so the video stays under 5 minutes.

## Slide 1 (starts about 0:00): Exploration vs. Exploitation in a Pharmaceutical Supply Chain

Hi, this is my Week 2 project on the exploration–exploitation trade-off, applied to a pharmaceutical supply chain. Each week an agent decides how much medication to ship to a hospital and a pharmacy, and whether to use cheap ground shipping or an express courier. I trained Q-learning with eight exploration settings, ten random seeds each. The best learned policy cuts total cost by 15 percent compared with a standard base-stock rule, and lowers stockouts from 4.5 to 1.3 percent of demand. The more interesting result is what each strategy costs while it is still learning.

## Slide 2 (starts about 0:38): Q-learning fits a small, discrete weekly shipping decision

I used tabular Q-learning, from Watkins and Dayan, because it is model-free: the agent learns from simulated weeks and never sees the true demand or delay probabilities. A discount factor of 0.95 lets it value buffer stock that prevents next week's stockout. The environment uses the Gym reset and step interface. The state is the stock level at each site plus a normal or flu-surge demand regime, fifty states. The action is one of five shipment plans times two routes, ten actions. Ground is cheap but often late, especially in a surge; express costs more but is almost always on time. An episode is 26 weeks.

## Slide 3 (starts about 1:20): Rewards turn profit, stockouts and waste into one score

The reward is weekly profit divided by 100. The agent earns eight dollars per unit dispensed and pays for shipping, with a much higher fixed charge for express. The biggest penalty is a stockout, twenty-five dollars per unit, because a patient goes without medication. Holding stock costs fifty cents a unit per week, and anything above storage capacity expires at ten dollars a unit, so flooding the sites doesn't pay. A late shipment costs thirty dollars and arrives after that week's demand. So express is only worth paying for when stock is critically low.

## Slide 4 (starts about 1:58): Three ways to trade a proven route for an untried one

All strategies share the same Bellman update, with alpha 0.1 and gamma 0.95; only the action-selection rule changes. Epsilon-greedy picks a random action with probability epsilon. I tested 0.01, 0.1 and 0.3, plus epsilon decaying from 1 to 0.01. Softmax samples actions in proportion to the exponential of their Q-values over a temperature, so near-best actions are tried often and bad ones rarely; I used a fixed and a decaying temperature. UCB adds a bonus for rarely tried actions that shrinks with visits, following Auer and colleagues. Every strategy saw the same demand stream, so the differences come from exploration alone.

## Slide 5 (starts about 2:38): Decaying exploration starts slow, then learns the most

This chart shows training reward, averaged over ten seeds. UCB, in purple, and fixed Softmax learn fastest, plateauing within about three hundred episodes. But they stall around 8.8, because exploration stops before the Q-values are accurate. Decaying Softmax, in teal, and decaying epsilon, in orange, start around minus twenty-five because they explore almost every week, then climb past everyone; decaying Softmax finishes at 11.6. Epsilon 0.3, in navy, looks poor here because a quarter of its weeks are still random. That doesn't mean it learned less, as the next slide shows.

## Slide 6 (starts about 3:15): More exploration learns better policies, at a higher cost

Here exploration is switched off and each learned policy is tested on a thousand new scenarios. The x-axis is the cost while learning, the y-axis is the cost of the final policy, so bottom left is ideal. Epsilon 0.3 learns the best policy: $3,477 per half-year with 1.3 percent stockouts. But it is the most expensive to train. Decaying Softmax is the cheapest learner and only $107 behind. Epsilon 0.01 barely explores and ends up worse than the simple base-stock rule. Notice that the best policies have the lowest on-time rate: they keep buffer stock, ship by ground, and pay for express only when stock is critical.

## Slide 7 (starts about 3:58): Explore deliberately, then exploit

Four lessons. First, too little exploration is expensive: epsilon 0.01 locked into its early habits. Second, sustained exploration finds the best policy, but you pay for it while learning. Third, decaying Softmax gives the best balance, because it explores near-best routes rather than random ones. Fourth, UCB stopped exploring too early in this noisy environment. My recommendation is to explore heavily in a simulator, where mistakes are free, and use decaying Softmax if the agent has to keep learning on the live supply chain. Next steps are real demand data, lead times, more sites and a deep Q-network. References are on the slide in APA format. Thanks for watching.
