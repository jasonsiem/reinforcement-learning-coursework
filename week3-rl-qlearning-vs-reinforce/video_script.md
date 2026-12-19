# Video Script: Q-Learning vs. REINFORCE on CartPole (Week 3)

About 926 spoken words, roughly 6.4 minutes at 145 words per minute, plus about 25 seconds to switch windows. That lands at about 6:50, inside the 5-7 minute window. If you run long, skip the optional `--demo-seed 1` run and stay on the slides for the code walkthrough. The narration is the same text as the speaker notes in `Week3_QLearning_vs_REINFORCE_CartPole.pptx`.

## How to record

1. Run `python cartpole_qlearning_vs_reinforce.py` once beforehand (about 5-6 minutes) so `outputs/` and the saved agents exist. They are already included in this folder.
2. Open the deck and use **Slide Show > Record** (the notes act as a teleprompter), or record the screen with Zoom, Teams or OBS so you can switch to the editor and terminal.
3. Keep your code editor open on `cartpole_qlearning_vs_reinforce.py` and a terminal in the project folder for the code walkthrough and the demo.

**Numbers to get right:** REINFORCE reached a 100-episode average of 195 in 196 episodes, Q-learning in 543 (about 2.8x). Solved (475): 351 vs 641. Perfect episodes: 672 vs 369 of 1,000. Final greedy test: 500 vs 419 (Q seed 0 collapsed to 95; its episode-950 checkpoint scored 500). Sensitivity: Q bins 72 / 648 / 5,184 states scored 500 / 365 / 434; REINFORCE lr 0.001 / 0.01 / 0.05 scored 460 / 500 / 280.

## Slide 1 (starts about 0:00): Q-Learning vs. REINFORCE on CartPole

*On screen:* Title slide. The CartPole animation plays in slide-show mode. Point to the orange "196 vs. 543" at the end.

Hi, this is my Week 3 project. I implemented two reinforcement learning methods in Python: Q-learning, which is value-based, and REINFORCE, which is policy-based. Then I compared them on the same task.

The task is CartPole-v1 from Gymnasium, the maintained successor to OpenAI Gym. The agent pushes a cart left or right to keep a pole upright, and earns one point for every step, up to 500.

I chose CartPole because it's fair to both methods. It has only two discrete actions, which suits a Q-table, but the state is four continuous numbers, which suits a neural network. That difference drives most of the results. The headline: REINFORCE reached a 100-episode average of 195 after 196 episodes, and Q-learning needed 543.

## Slide 2 (starts about 0:50): Q-Learning learns a table of action values

*On screen:* **Code walkthrough:** switch to your editor and open `cartpole_qlearning_vs_reinforce.py` at `train_q_learning()` (search for `Action selection: epsilon-greedy`). Highlight the epsilon-greedy `if/else`, then the `future = ...` / `td_error` lines, while you read this paragraph. Briefly show `discretize_state()` and `Q_BOUNDS` for the first paragraph. Or stay on the slide; the snippet there is the same code.

First, Q-learning. It stores a value for every state and action, so the continuous state has to be cut into bins. The starter code built the bins from the environment's bounds, but in Gymnasium the velocity bounds are infinite, so I clip them to finite ranges. That gives 648 states times 2 actions.

Action selection is epsilon-greedy. With probability epsilon the agent takes a random action; otherwise it takes the action with the highest Q-value. Epsilon decays from 1 to 0.01 over the first 500 episodes.

After every step, the Q-value moves toward the reward plus the discounted best value of the next state. That's the Bellman update at the bottom. One fix to the starter code: when the pole falls there's no future, so I don't add the next state's value.

## Slide 3 (starts about 1:52): REINFORCE learns the policy directly

*On screen:* **Code walkthrough:** in the editor, jump to `train_reinforce()`. Show `build_policy_model()` (first paragraph), the `rng.choice(... p=p)` line (second), `discounted_returns()` and the normalisation line (third), and `train_step()` with the `GradientTape` (fourth).

REINFORCE learns the policy directly. A small TensorFlow network takes the four raw state numbers, passes them through 24 ReLU units, and a softmax gives the probability of pushing left or right. No binning is needed.

The agent samples its action from those probabilities, so exploration is built in.

Learning happens only after a full episode. For each step I compute the discounted return, the sum of future rewards, and normalise the returns to reduce variance. The starter code used raw sums and had a typo, action_space_n, which I fixed.

The update is the policy gradient: the loss is minus the log-probability of each action, times its return. Minimising it with Adam makes actions that led to long episodes more likely.

## Slide 4 (starts about 2:50): REINFORCE learned about 2.8x faster

*On screen:* Point to the orange curve's take-off around episode 150, then the blue curve's climb after 500, then the three stat cards on the right.

Each method was trained for 1,000 episodes on five random seeds. The lines are 100-episode moving averages, averaged across seeds.

REINFORCE, in orange, takes off after about 150 episodes. It reached an average of 195 after 196 episodes and the solved level of 475 after 351.

Q-learning, in blue, is slow for the first 500 episodes. Partly that's by design, because epsilon is still high. But each of the 648 table cells also has to be learned separately. It reached 195 after 543 episodes and 475 after 641.

Both methods solved the task on every seed, but REINFORCE had 672 perfect 500-step episodes, against 369 for Q-learning.

## Slide 5 (starts about 3:35): Q-learning's final policy was less reliable

*On screen:* Point to the 419 vs 500 row in the table, then to the heat maps.

Next I switched exploration off and tested each final policy on the same 100 new episodes.

REINFORCE scored a perfect 500 on every seed. Q-learning averaged 419. Four seeds were perfect, but on seed 0 a few late updates overwrote key table cells, and the policy dropped to 95. Its checkpoint from episode 950 still scored 500, so keeping the best checkpoint fixes this. REINFORCE isn't immune either: on seed 4 its training average fell to 306 near the end, but its greedy policy held.

The heat maps show why Q-learning is fragile. Its policy is made of blocks, one per bin, so one bad cell affects a whole region. REINFORCE learned a smooth boundary: push toward the side the pole is falling.

Training took about a minute per seed for both methods.

**Demo (about 25 seconds, after slide 5):** switch to a terminal in the project folder and run `python cartpole_qlearning_vs_reinforce.py --demo`. A window plays one greedy episode per agent (seed 0). Say:

> Here are the trained agents running live. First, Q-learning from seed 0, the run that collapsed: the pole falls after about 90 steps. Now REINFORCE from the same seed: it balances for the full 500 steps.

(Optional: `--demo-seed 1` shows a Q-learning agent that also balances for all 500 steps. If you'd rather not run code live, open `outputs/q_learning_seed0.gif` and `outputs/reinforce_seed0.gif` instead.)

## Slide 6 (starts about 4:58): Each method has a different weak spot

*On screen:* Point to the two cards for the first half, then to the sensitivity chart.

So, what are the strengths and weaknesses?

Q-learning is simple and transparent. You can read every value off the table, and it learns from every step. But it needs a discretized state, it's slow to start, a late update can break a good policy, and the table grows exponentially as you add state variables.

REINFORCE reads the raw state, generalises between similar states, and extends naturally to continuous actions. But it waits for whole episodes, its gradients are noisy, and it uses each episode only once.

The chart shows that both are sensitive to their main design choice. For Q-learning it's the bins: the coarse 72-state grid scored 500, ours 365, and the template's 5,184-state grid 434. For REINFORCE it's the learning rate: at 0.05 it dropped to 280.

So I'd use Q-learning for small, discrete problems like grid worlds or inventory levels, and REINFORCE for continuous states and actions, like robotics.

## Slide 7 (starts about 6:01): Takeaways and next steps

*On screen:* End on this slide. Pause briefly after "let me know what you find."

To wrap up: on a continuous-state problem, the policy-based method had the edge. REINFORCE learned about 2.8 times faster and ended with a perfect policy on every seed. Q-learning also solved the task, and it's simpler and easier to inspect, but it needs good bins and checkpointing. Neither method is plug-and-play, so test on several seeds.

Next, I'd try actor-critic, which adds a value baseline to REINFORCE, and a Deep Q-Network, which replaces the table with a neural network.

My references are on the right in APA format. Thanks for watching. I'd welcome your questions and feedback, and if you try other bins or learning rates with the code, let me know what you find.

*Estimated end: about 6:49.*
