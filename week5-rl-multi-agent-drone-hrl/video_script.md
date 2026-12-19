# Video Script: Multi-Agent Drone Delivery with Hierarchical RL (Week 5)

About 891 spoken words, roughly 6.1 minutes at 145 words per minute. The screen demos add about 60-90 seconds, which lands at about 6.5-7 minutes, inside the 5-7 minute window. If you run long, skip the optional demo on slide 5. The narration is the same text as the speaker notes in the deck.

## Before you record

1. Models are already trained (`outputs/models/`). For the live demo, open a terminal in this folder and have `python mas_drone_hrl.py --demo` ready (it replays one 240-step shift in about 30 seconds and prints the team mode each step). Make the terminal at least 80 × 16 characters.
2. Slide 7 shows a placeholder repository link (`github.com/drone-fleet-lab/...`). If you publish the code, swap in your real URL: `$env:REPO_URL="https://github.com/<you>/week5-rl-multi-agent-drone-hrl"; python build_deck.py`.
3. Record with PowerPoint **Slide Show > Record** (the notes act as a teleprompter), or with OBS, Zoom or Teams so you can switch to VS Code and the terminal.

**Numbers to get right:** greedy dispatcher 17, random -49; HRL always cooperate 130; always compete 147; threshold rule 146; learned switch 147 ± 9 (a tie with the best fixed modes); wasted trips 8.5 vs 19.6; crashes 3.9 → 1.1; Level 3 reaches 98% of sub-goals.

## Slide 1 (starts about 0:00): Teaching a drone fleet when to cooperate and when to compete

*On screen:* Title slide. Point at the three gold numbers, then the 'Why a multi-agent system?' panel.

Hi, this is my Week 5 project: a multi-agent system for drone delivery, trained with hierarchical reinforcement learning.

The business problem is last-mile delivery. Four drones serve a city. Customers post orders with a pickup point, a drop-off point and a deadline. Batteries are limited, there are no-fly zones and wind, and demand comes in waves.

A multi-agent system fits because each drone decides for itself from local information, but the drones are coupled: they serve the same orders. All drones share one learned policy, so the fleet can grow without retraining.

The headline: the trained system earns 130 more team reward per shift than a greedy dispatcher, delivers 12 percent more parcels and has 71 percent fewer battery crashes.

## Slide 2 (starts about 0:50): A Gymnasium environment: 12 × 12 city, 4 drones, waves of orders

*On screen:* Point at the map frame, then each rule card. **Demo (20 s):** open `mas_drone_hrl.py` at `class DroneDeliveryEnv` (line ~149) and the `gym.register(...)` line, then `step()`.

Here is the environment. It's a Gymnasium environment, registered so you create it with gym dot make, like the example in the brief. Because it's multi-agent, step takes one action per drone and returns one reward per drone.

On the left is a frame from a real run: grey no-fly zones, two charging pads, yellow waiting orders, and coloured drones. A P means the drone is carrying a parcel.

Each drone sees its cell, its battery and the public order board. Actions are four moves, hover, interact and charge, and wind replaces ten percent of moves. If a battery hits zero, the drone crashes and loses its parcel. Unpicked orders cancel after thirty-five steps.

Rewards: plus ten on time, plus four late, minus three per cancelled order, minus twenty-five per crash, plus a small energy cost.

## Slide 3 (starts about 2:00): Two strategies: share a claims board, or race for the parcels

*On screen:* Walk the two columns, then point at the crossover in the chart. **Code (15 s):** `option_candidates()` (line ~429): the `if mode == COOP` filter is the claims board; `start_option()` adds the sync phase.

Next, how the agents interact. I implemented two strategies.

In cooperative mode drones share a claims board, so a claimed order disappears for teammates. They also share positions, and half their reward is the team average. The cost is a 2-step consensus round before each claim.

In competitive mode nothing is shared. Each drone is rewarded only for its own deliveries, and the first to arrive gets the parcel, so losers waste the trip.

The chart shows the trade-off. When orders are scarce, cooperation wins: 62 against 48. In a rush, competition wins, 160 against 99, because races are rare and the coordination overhead is just lost time. Since neither mode wins everywhere, the top of my hierarchy learns when to switch.

## Slide 4 (starts about 3:05): Three levels, three timescales: strategy, task, then flight

*On screen:* Top to bottom through the three levels. **Code (20 s):** `StrategySelector` (line ~514), `OptionPolicy` / `option_candidates` (~400), `NavController.update` (~334); then the Level 1 block at the top of `run_episode()` (~559).

This is the hierarchy: three levels on three timescales.

Level 1 picks the team strategy, cooperate or compete, every 20 steps. It looks at the order backlog, recent demand and fleet battery, and uses tabular Q-learning in the semi-Markov setting, because each decision lasts many steps.

Level 2 runs inside each drone. When the drone is idle it picks an option: one of the four nearest orders, recharge, or wait. A linear Q-function scores options from features like distance, deadline slack and battery margin. This is the options framework from Sutton, Precup and Singh.

Level 3 flies to the chosen sub-goal with primitive moves. It's a goal-conditioned Q-table where each transition updates every goal at once, following Kaelbling.

Goals flow down and rewards flow up. I trained bottom-up, like h-DQN.

## Slide 5 (starts about 4:14): Each level learned bottom-up; team reward rose at every stage

*On screen:* Point at each curve in order: blue/orange (Level 2), green (Level 1). **Optional (10 s):** show `outputs/training_log_options.csv`.

Here's training, measured as cumulative team reward per 240-step shift.

Level 3 reaches 98 percent of sub-goals despite wind, and took a few seconds to train.

Level 2 trained for 1000 shifts per mode. The blue and orange curves start near zero, because untrained drones crash and miss deadlines, then climb. They reached 95 percent of final reward after about 539 and 646 episodes.

The green curve is the strategy selector, with lower levels frozen. It starts high because the drones already know their jobs. It's noisy, so every 200 episodes I scored it on 40 separate validation shifts and kept the best checkpoint, from episode 1200.

Everything trains in under 3 minutes on a laptop, and every episode is logged to CSV.

## Slide 6 (starts about 5:05): HRL beats the rules; learned switching ties the best fixed mode

*On screen:* Bars first, then the table row 'HRL learned switch', then the policy grid. **Demo (25 s):** run `python mas_drone_hrl.py --demo` in a terminal (or play `outputs/charts/demo_episode.gif`) and point out the team mode flipping in the status line.

Now results, on 150 unseen shifts with the same seeds for every strategy.

Learning clearly beats rules: random dispatch scores -49, greedy 17, and every hierarchical variant is above 129. Much of that comes from Level 2 learning when to recharge, so crashes fall from 3.9 to 1.1 per shift.

Always cooperating scores 130 and always competing 147. The learned switch scores 147, plus or minus 9. To be honest, that's a statistical tie with always competing and with my hand-tuned threshold rule at 146. But it found that policy on its own, and with 57 percent fewer wasted trips: 8.5 instead of 19.6.

On the right is its policy. With six or more orders waiting it almost always competes. With a small backlog the choices are mixed, because the modes score about the same there.

## Slide 7 (starts about 6:15): Conclusions, next steps and repository

*On screen:* Read the three columns quickly; end on the repository link and the question.

To wrap up. The hierarchy is what made this learnable. Split by timescale, each level is small enough to train quickly. And cooperation pays off when agents would collide over scarce resources. When work is plentiful, coordination overhead costs more than it saves.

Limitations: it's a grid world with four identical drones, the top level is noisy, and the levels were trained in sequence.

Next steps: neural network levels with PPO or DQN, per-drone strategy choice with learned communication, and lower-variance credit assignment for the top level.

Code, logs, charts and models are in the repository on this slide, with full APA references in the README. I'd welcome your feedback and questions, especially ideas for making the strategy selector more decisive. Thanks for watching.

## If you are asked questions

- **Why not PPO or DQN?** The brief allows either. Tabular and linear Q-learning made each level small enough to train in under two minutes on a CPU, so I could run the full evaluation. Swapping Level 2 for a DQN is the first next step.
- **Why does the learned switch only tie?** In the mixed-demand shifts the two modes score within a few points of each other in most states, so Level 1's value estimates are noisy. It still matches a hand-tuned rule without being told the threshold, and wastes far fewer trips than always competing.
- **Is it really multi-agent?** Yes. Each drone chooses its own options from its own view. The two modes change what the drones share (claims board, positions) and how they are rewarded (team vs. individual).
