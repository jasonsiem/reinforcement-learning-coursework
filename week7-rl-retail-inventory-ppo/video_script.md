# Week 7 video script: implementing and evaluating the PPO inventory agent

Target length 5–7 minutes. 959 words; at a relaxed 140 words per minute that is about 6.8 minutes, plus pauses. The words match the speaker notes in the PowerPoint.

**Recording tips:** use PowerPoint's *Slide Show → Record* so slides and voice stay in sync. On slide 4, point at the stress-year bars. On slide 5, trace the green line through the shaded weeks. Optionally, show the SageMaker console (training jobs, CloudWatch metrics, the endpoint) for 20–30 seconds after slide 3.

## Slide 1: Title and headline results  (0:00 – 1:02)

Hi, this is my Week 7 project. In Week 6 I planned a reinforcement learning system for retail inventory; this week I built it, trained it on AWS SageMaker, and tested it. Quick recap: a six-store chain reorders every week. Each store decides how much to order, and whether to buy from a cheap national supplier that takes two weeks and is late twelve percent of the time, or a faster, more reliable regional supplier that costs sixty cents more per unit. A lost sale costs about twenty dollars. Here are the headline results, on two hundred years of demand the agent never saw. Against a well-tuned base-stock rule, my final agent is 3 percent cheaper in a normal year and 60 percent cheaper in a stress year. Every store stays above ninety-nine percent fill, and against the chain's current rule, cost drops 76 percent.

## Slide 2: RL model: environment, algorithm, reward  (1:02 – 2:10)

Here's the model. I wrote a Gymnasium environment, vectorised so one batch simulates sixty-four years for all six stores. Each store sees seventeen features, including weeks of cover, the pipeline from each supplier, the sales trend, how late each supplier has been, the season, its size, and how close it is to the fill floor. In Week 6 a tabular Q-learner couldn't beat a tuned base-stock rule, so this agent learns a residual: a correction of up to fifty percent on the base-stock target, plus the share of the order to send to the regional supplier. An action of zero is exactly base-stock, so training starts from the benchmark. The reward is negative total cost. The fair version doubles the weight of rural stockouts and adds two constraints, ninety-seven percent fill at every store and fifteen percent of volume to the small supplier, enforced by Lagrange multipliers. The algorithm is PPO in PyTorch, with one network shared by all stores.

## Slide 3: Training process, hyperparameters and challenges  (2:10 – 3:11)

Now training. I generate two years of sales history and calibrate the simulator from it. Stockout weeks are dropped, because a stockout hides true demand. That data goes to S3. Each SageMaker training job runs my PyTorch script and logs metrics to CloudWatch, and the model is saved back to S3. Training took three rounds. Version one used the assignment's example settings: learning rate 0.01, gamma 0.95, and exploration 1.0. Version two lowered the learning rate, raised gamma, and added domain randomisation and the fairness constraints. Version three raised the learning rate to 0.003 and trained longer. The biggest challenge was a hidden constraint violation. Training said the supplier floor was met, but only because exploration noise inflated the share. The deployed policy sent about seven percent, and a deterministic check fixed that. All the reward curves rise and level off.

## Slide 4: Evaluation and metrics  (3:11 – 4:00)

For evaluation I tested in the true world, which the agent never saw: two hundred normal years and two hundred stress years, the same years for every policy. I measured annual cost, fill rate for the chain and the worst store, and the share of volume sent to the small supplier. In a normal year the agent costs $34.9k, against $35.9k for base-stock and $144.8k for today's rule, and it sends 14 percent of volume to the small supplier. Base-stock forced to do that costs $48.7k. The stress year is where it pays off. Base-stock's cost triples to $115.4k and fill drops to 89 percent. The agent holds at $46.3k with 99 percent fill.

## Slide 5: Strengths and weaknesses  (4:00 – 4:57)

What did it learn? In the stress year, base-stock keeps the same target all year. The agent raises its target as the surge starts. When the national supplier runs late, it moves up to forty percent of its orders to the regional one, then drops back. I never programmed that. Lost sales also fall by about three quarters. There are weaknesses too. The normal-year gain is small, and it wins in only about half of individual years. In the true world the supplier-B share is 14 percent, just under the floor it met in the simulator, because the simulator's regional-supplier numbers came from a prior, not from data. It also holds more stock. And version one is cheaper in calm years but 42 percent more expensive under stress. So robustness has a price.

## Slide 6: Improvements, adaptation and scaling  (4:57 – 6:00)

Here's what I'd improve next. First, train to a sixteen percent target, so the fifteen percent floor still holds in the real world. Second, use a curriculum, calm worlds first and then randomisation, to combine version one's efficiency with version three's robustness. Third, run a SageMaker tuning job; the cell is in the notebook. And with real data, the regional supplier's reliability can be learned in shadow mode instead of assumed. The design also transfers to other industries. Hospital supplies and blood banks have the same shape: an order-up-to decision, a slow cheap supplier and a fast expensive one, and a service-level floor. Grocery needs a spoilage term, and my Week 4 pricing model could become a third action. To scale, one shared policy covers any number of stores and products. For thousands of products I'd use multi-instance training and a multi-agent setup for distribution centres plus stores.

## Slide 7: Summary, links and call to action  (6:00 – 6:51)

To wrap up: I built a custom environment and a PPO agent with fairness constraints, trained it in four SageMaker jobs, and deployed it as an endpoint that returns each store's order. Learning a correction on top of a good rule beat that rule, especially when things went wrong: 60 percent cheaper under stress. My biggest lesson is to check constraints on the policy you deploy, not on noisy training samples. The code, datasets and model are at the link on this slide. I'd love your feedback. Would you trust an agent that holds more stock in exchange for resilience? What constraint would you add for your industry? Please leave a comment or a question. Thanks for watching.

