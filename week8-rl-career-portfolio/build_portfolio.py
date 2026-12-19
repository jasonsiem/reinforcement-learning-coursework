"""Week 8: build the RL career portfolio (DOCX + PDF)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from docx_helpers import (new_doc, para, bullet, table, code_block, figure, page_break, to_pdf, bottom_border,
                          GREY, ACCENT)  # noqa: E402
from docx.shared import Pt  # noqa: E402

ROOT = os.path.dirname(HERE)
W3 = os.path.join(ROOT, "week3-rl-qlearning-vs-reinforce", "outputs")
W4 = os.path.join(ROOT, "week4-rl-sagemaker-dynamic-pricing", "outputs", "charts")
W5 = os.path.join(ROOT, "week5-rl-multi-agent-drone-hrl", "outputs", "charts")
W7 = os.path.join(ROOT, "week7-rl-retail-inventory-ppo", "outputs", "charts")
OWN = os.path.join(HERE, "outputs", "charts")
OUT_DOCX = os.path.join(HERE, "Week8_RL_Career_Portfolio.docx")

doc = new_doc(margin_in=0.85, size=10.5)


def h1(t):
    return para(doc, t, style="Heading 1")


def h2(t):
    return para(doc, t, style="Heading 2")


def h3(t):
    return para(doc, t, style="Heading 3")


def labelled(label, text):
    p = para(doc, [(label + " ", None, "b"), (text, None)], after=4)
    return p


# ---------------------------------------------------------------- cover
para(doc, "", after=60)
para(doc, [("Reinforcement Learning", None, "b")], size=30, color=ACCENT, after=0)
para(doc, [("Career Portfolio", None, "b")], size=30, color=ACCENT, after=6)
bottom_border(para(doc, "", after=10))
para(doc, [("Jason Siem", None, "b")], size=14, after=2)
para(doc, "Master of Science in Data Science · Concordia University, St. Paul", size=11, color=GREY, after=2)
para(doc, "Reinforcement Learning course · Week 8 portfolio assignment · December 2026", size=11, color=GREY,
     after=2)
para(doc, "Tampa, FL · siemtime@gmail.com · (612) 598-4619 · github.com/jasonsiem", size=11, color=GREY, after=30)

table(doc, ["#", "Portfolio piece", "Headline result"], [
    ["1", "Retail inventory optimization with constrained PPO (Week 7)",
     "−60% stress-year cost vs. a tuned base-stock rule; every store ≥ 99.6% fill"],
    ["2", "Dynamic pricing with Q-learning on AWS SageMaker (Week 4)",
     "+5.6% revenue per season vs. list price; 97.8% of a perfect-knowledge benchmark"],
    ["3", "Multi-agent drone delivery with hierarchical RL (Week 5)",
     "+130 team reward per shift vs. greedy dispatch; crashes 3.9 → 1.1 per shift"],
    ["4", "Q-learning vs. REINFORCE on CartPole (Week 3)",
     "REINFORCE reached the balancing threshold 2.8× faster (196 vs. 543 episodes)"],
], widths=[0.3, 3.0, 3.5], size=9.5)
para(doc, "Supporting materials in this portfolio are taken from the code, logs and held-out test results of "
          "each assignment. All code is public on GitHub, and every number can be regenerated from the repository listed in Appendix A.",
     size=9, color=GREY)
page_break(doc)

# ---------------------------------------------------------------- 1 introduction
h1("1. Introduction")
para(doc, "This portfolio collects my strongest work from the Reinforcement Learning course and shows what it "
          "prepares me to do: build decision systems that learn from a simulator, test them honestly against the "
          "rules a business already uses, and deploy them in the cloud.")
h3("Purpose")
para(doc, "It is written for hiring managers and interviewers for machine-learning and data-engineering roles. "
          "Each piece states the business problem, the method and tools, what went wrong and how I fixed it, "
          "the measured outcome, and why it matters for the job I want.")
h3("Course details")
table(doc, ["Item", "Detail"], [
    ["Program", "Master of Science in Data Science, Concordia University, St. Paul"],
    ["Course", "Reinforcement Learning: eight weekly assignments, November–December 2026"],
    ["Topics", "MDPs and Q-learning; exploration vs. exploitation; value- vs. policy-based methods; "
               "deployment on AWS SageMaker; multi-agent and hierarchical RL; planning, implementing and "
               "evaluating an RL solution for a business problem"],
    ["Weekly format", "Working Python code, results and charts, a 7-slide deck with speaker notes, a "
                      "5–7 minute recorded walkthrough, and a README with APA references"],
    ["Tools used", "Python, NumPy, Gymnasium, TensorFlow/Keras, PyTorch, AWS SageMaker (training jobs, "
                   "tuning, real-time endpoints, CloudWatch), Matplotlib, python-pptx"],
], widths=[1.4, 5.4], bold_first_col=True)
h3("Career goals")
para(doc, "I want a machine-learning engineer or data engineer role in which I build and run decision systems "
          "for operations: pricing, inventory, routing and network capacity. I bring five years at Infosys "
          "supporting production order and network data for Verizon, Brightspeed and Lumen, a data-"
          "engineering foundation from earlier courses, and six years of project management. This course added "
          "the piece I was missing: models that choose actions, not only predictions.")
para(doc, "I chose the four portfolio pieces because together they cover the full arc an employer needs: "
          "a value-based method deployed to production-style infrastructure (Piece 2), a deep policy-gradient "
          "method with business constraints (Piece 1), coordination among many agents (Piece 3) and a careful, "
          "multi-seed comparison of algorithm families (Piece 4).")
figure(doc, os.path.join(OWN, "course_progression.png"), 6.7,
       "Figure 1. Course projects by week. Boxes with a dark outline were trained and deployed on AWS SageMaker.")
h3("Results at a glance")
table(doc, ["Week", "Business problem", "Method", "RL result", "Best non-RL baseline"], [
    ["1", "Ad placement", "Tabular Q-learning", "13.9% CTR, matched the true optimum",
     "Myopic CTR × revenue: 9.6% CTR"],
    ["2", "Pharma supply chain", "Q-learning, 8 exploration settings", "$3,477 cost / 26 wk (ε = 0.3)",
     "Base-stock rule: $4,107"],
    ["3", "CartPole control", "Q-learning vs. REINFORCE", "REINFORCE solved in 351 episodes",
     "Q-learning: 641 episodes"],
    ["4", "Seasonal dynamic pricing", "Tuned Q-learning on SageMaker", "£48,588 / season (+5.6%)",
     "List price: £46,004"],
    ["5", "Drone delivery fleet", "3-level HRL, 4 agents", "146.9 team reward / shift",
     "Greedy dispatch: 16.8"],
    ["6", "Retail inventory (plan)", "Shared Q-table prototype", "$43.9k / yr (fairness version)",
     "Tuned base-stock: $35.7k (RL lost)"],
    ["7", "Retail inventory (build)", "PPO + Lagrangian, SageMaker", "$34.9k normal / $46.3k stress yr",
     "Tuned base-stock: $35.9k / $115.4k"],
], widths=[0.45, 1.35, 1.6, 1.8, 1.6], size=8.5)
para(doc, "All results are on held-out test episodes the agents never trained on. Week 6 is included on purpose: "
          "the prototype lost to a well-tuned rule, and that finding shaped the Week 7 design.", size=9,
     color=GREY)

# ---------------------------------------------------------------- piece 1
h1("2. Portfolio pieces")
h2("Piece 1 · Retail inventory optimization with constrained PPO (Week 7)")
labelled("Objective.", "Set weekly reorder quantities and choose between two suppliers for a six-store chain that "
         "still reorders with a static min/max rule. Keep every store, including the smallest, at 97% fill or "
         "better, and send at least 15% of volume to a small regional supplier.")
labelled("Methods and models.", "Proximal Policy Optimization (Schulman et al., 2017) with generalized advantage "
         "estimation, learning a continuous residual on top of a tuned base-stock rule, so an action of zero is "
         "exactly the rule the business trusts. One 64-64 actor-critic network is shared by all stores. The two "
         "business rules are Lagrangian constraints (Altman, 1999): each multiplier rises while its constraint "
         "is violated and relaxes when it is met. Domain randomization trains the agent on many plausible "
         "worlds, not only the one fitted from history.")
labelled("Tools.", "Python, PyTorch, Gymnasium, a vectorized NumPy simulator (about 8 million store-week "
         "decisions in 6 CPU-minutes), AWS SageMaker script-mode training jobs in the PyTorch container, "
         "CloudWatch metrics and a real-time inference endpoint.")
labelled("Challenges and how I solved them.", "")
bullet(doc, [("The constraint was hidden by exploration noise. ", None, "b"),
             ("My first run measured the supplier-B share on sampled actions. Clipping that noise at zero inflated "
              "the share, so training reported the 15% floor as met while the deployed policy sent about 7%. I "
              "replaced it with a deterministic 32-year check each iteration (Figure 3). The failed runs are kept "
              "in the project for transparency.", None)])
bullet(doc, [("Assignment defaults overfit one world. ", None, "b"),
             ("v1 (learning rate 0.01, one world, cost only) was 9% cheaper than the final model in calm years but "
              "42% more expensive under stress. I kept the robust model and documented the trade-off.", None)])
bullet(doc, [("Censored history. ", None, "b"),
             ("Stockout weeks under-report demand, so I dropped them when calibrating the simulator.", None)])
labelled("Outcome.", "Across 200 held-out years with common random numbers, the final agent cost $34.9k a year "
         "versus $35.9k for the tuned base-stock rule (−2.8%) and $144.8k for the legacy rule. In a stress year "
         "(+60% demand, main supplier only 40% on time) it cost $46.3k versus $115.4k (−60%). Lost sales fell "
         "from 379 to 97 units a year and every store stayed above 99.5% fill. Without being programmed to, it "
         "raised its cover as the surge began and moved up to 40% of each order to the reliable supplier "
         "(Figure 2).")
labelled("What I learned.", "A strong rule is the right baseline, and a residual design lets RL improve on it "
         "safely. The normal-year gain is small (the agent wins in only 49% of single years), and I report that "
         "plainly; the value is resilience under stress.")
labelled("Career alignment.", "This is the shape of real operations work: a legacy rule, business constraints "
         "that must hold, cloud training and an endpoint other systems call. It is the project I would walk "
         "through first in an ML-engineering interview.")
figure(doc, os.path.join(W7, "stress_behaviour.png"), 5.8,
       "Figure 2. In the stress year the PPO agent raises its order-up-to level and shifts volume to supplier B.")
figure(doc, os.path.join(W7, "constraint_fix.png"), 5.4,
       "Figure 3. Only the deterministic normal-year check (green) holds the deployed policy at the 15% floor.")
code_block(doc, '''
class RewardShaper:
    def reward(self, out):
        r = -(out["cost"] + (self.w_short - 1) * COST["short"] * out["lost"])  # small stores x2
        if self.fair:
            r = r + self.lam_fill * (out["sold"] - FILL_FLOOR * out["demand"])     # >= 97% fill per store
            r = r + self.lam_B * (out["qB"] - B_FLOOR * (out["qA"] + out["qB"]))   # >= 15% to supplier B
        return r * self.scale

    def update(self, fill_by_store, b_share):
        """Dual ascent: raise a multiplier while its constraint is violated, relax it when satisfied."""
        self.lam_fill = np.clip(self.lam_fill + self.lr * (FILL_FLOOR - fill_by_store), 0, self.max)
        self.lam_B = float(np.clip(self.lam_B + self.lr * (B_FLOOR - b_share), 0, self.max))
''', "Code excerpt 1 (src/ppo.py). The Lagrangian reward shaper that turns two business rules into training signal.")

# ---------------------------------------------------------------- piece 2
h2("Piece 2 · Dynamic pricing with Q-learning on AWS SageMaker (Week 4)")
labelled("Objective.", "An online gift retailer buys its Christmas stock once and can change the web price every "
         "Monday for 13 weeks. Find a pricing policy that earns more than the fixed list price without changing "
         "price so often that it confuses customers.")
labelled("Methods and models.", "Tabular Q-learning (Watkins & Dayan, 1992) over week, inventory ratio and traffic "
         "level, with nine price multipliers (0.6×–1.4×). The demand simulator was fitted to real transactions in "
         "the UCI Online Retail dataset (Chen, 2015), including a price-elasticity estimate of −1.53. Benchmarks: "
         "list price, best fixed price, a markdown rule and a dynamic-programming optimum that knows the true "
         "demand.")
labelled("Tools.", "Python, NumPy, pandas, AWS SageMaker (S3 data channels, training job, 24-trial "
         "hyperparameter tuning job, CloudWatch metrics, real-time endpoint with custom model_fn / predict_fn "
         "hooks).")
labelled("Challenges and how I solved them.", "")
bullet(doc, [("Defaults lost money. ", None, "b"),
             ("With the assignment's example settings the agent earned 7.6% less than list price. CloudWatch showed "
              "it early. Tuning the learning rate and the inventory buckets turned it into a +6.4% model.", None)])
bullet(doc, [("Too many price changes. ", None, "b"),
             ("The tuned agent changed price about 10 times in 13 weeks. I added a price-change penalty to the "
              "reward, trading 0.8 points of revenue for half as many changes (4.6 per season).", None)])
bullet(doc, [("Prices confounded with season. ", None, "b"),
             ("Historical prices moved with the holiday calendar, so the elasticity fit controls for seasonality.",
              None)])
labelled("Outcome.", "Over 1,000 held-out seasons the deployed model earned £48,588 per season, +5.6% over list "
         "price and 97.8% of the perfect-knowledge benchmark. It left 2,396 fewer units to clear after Christmas "
         "(−73%). It stayed ahead of list price, without retraining, when true elasticity (−1.0 to −2.0) or the "
         "demand level (±20%) was changed (+2.2% to +6.5%).")
labelled("What I learned.", "Hyperparameters and reward design matter as much as the algorithm, and a reward is "
         "a business policy: the stability penalty is a dial the commercial team can set. The endpoint returns "
         "an evidence count, so rarely visited states are sent to a person for review.")
labelled("Career alignment.", "This piece shows the full MLOps path an employer expects: data to S3, training "
         "job, tuning, monitoring and a deployed API, with a clear revenue number for business stakeholders.")
figure(doc, os.path.join(W4, "test_comparison.png"), 4.7,
       "Figure 4. Held-out revenue vs. list price for every policy. The deployed model is the dark blue bar.")
code_block(doc, '''
POST /invocations   {"week": 9, "inventory": 9000, "traffic": "normal", "current_price": 2.95}

200 OK  {"recommended_price": 3.54, "price_multiplier": 1.2, "list_price": 2.95,
         "expected_demand_this_week": 1243.1, "inventory_ratio": 0.784,
         "q_values": {"1.0x": 6.443, "1.1x": 6.451, "1.2x": 6.616, "1.3x": 6.237, ...},
         "state_visits": 511}
''', "Code excerpt 2. A request to the SageMaker endpoint and its response (from test_inference.py). "
     "state_visits tells the pricing manager how much evidence backs the recommendation.")

# ---------------------------------------------------------------- piece 3
h2("Piece 3 · Multi-agent drone delivery with hierarchical RL (Week 5)")
labelled("Objective.", "Four delivery drones share a city grid with limited batteries, wind, no-fly zones and "
         "waves of demand. Learn when the fleet should cooperate (share a claims board, avoid duplicate trips) "
         "and when it should compete (race for orders), which orders each drone should take, and how to fly.")
labelled("Methods and models.", "A three-level hierarchy (Kulkarni et al., 2016). Level 1 is an SMDP Q-learning "
         "selector that picks cooperate or compete every 20 steps from backlog, recent demand and fleet battery. "
         "Level 2 learns option values for which order to take or when to recharge. Level 3 is tabular "
         "navigation to sub-goals. All drones share parameters, so the fleet scales and degrades gracefully when "
         "a drone crashes.")
labelled("Tools.", "Python, NumPy, a custom Gymnasium environment registered as DroneDelivery-v0 with a "
         "PettingZoo-style parallel multi-agent API (Towers et al., 2024), Matplotlib (including an animated "
         "demo shift).")
labelled("Challenges and how I solved them.", "")
bullet(doc, [("Non-stationary teammates. ", None, "b"),
             ("Every drone's choice changes what the others should do. Training the levels bottom-up (navigation, "
              "then options, then the selector) gave each level a stable layer beneath it.", None)])
bullet(doc, [("Noisy high-level values. ", None, "b"),
             ("At low backlog the two modes score about the same, so I added recent arrivals to the selector "
              "state to tell a quiet period from a busy one the drones are keeping up with.", None)])
labelled("Outcome.", "Over 150 held-out shifts, every HRL variant beat a greedy nearest-order rule by at least 113 "
         "team reward per shift, and crashes fell from 3.9 to 1.1 per shift. The learned switch tied the best "
         "fixed strategy (146.9 vs. 147.1, within the 95% confidence intervals) with no hand-set threshold, and "
         "flew 57% fewer wasted trips than always competing.")
labelled("What I learned.", "Whether agents should cooperate depends on load: cooperation wins when orders are "
         "scarce, competition wins in rushes. I also learned to report a tie as a tie, with confidence intervals "
         "and the single-seed limitation stated.")
labelled("Career alignment.", "Fleet dispatch, field-technician routing and network capacity are all multi-agent "
         "problems. My work grooming IP circuits at Lumen is a capacity and routing problem of the same family.")
figure(doc, os.path.join(W5, "strategy_comparison.png"), 4.6,
       "Figure 5. Team reward per shift on 150 held-out shifts (whiskers are 95% confidence intervals).")
code_block(doc, '''
class StrategySelector:                      # Level 1: cooperate vs. compete (SMDP Q-learning)
    def state(self, env):
        horizon = env.t - env.cfg["segment_len"]
        arrivals = sum(1 for o in env.orders.values() if o["created"] > horizon)
        load = int(np.digitize(len(env.open_orders()), self.LOAD_BINS))
        arr = int(np.digitize(arrivals, self.ARR_BINS))
        batt = int(np.digitize(env.battery.mean() / env.cfg["battery_cap"], self.BATT_BINS))
        return load, arr, batt

    def update(self, s, a, R, s2, done):
        self.visits[s][a] += 1
        alpha = max(self.min_alpha, min(self.alpha, 1.0 / self.visits[s][a]))   # sample-average start
        target = R + (0.0 if done else self.gamma * self.Q[s2].max())
        self.Q[s][a] += alpha * (target - self.Q[s][a])
''', "Code excerpt 3 (mas_drone_hrl.py). The high-level selector's state and its semi-Markov Q-update.")

# ---------------------------------------------------------------- piece 4
h2("Piece 4 · Q-learning vs. REINFORCE on CartPole (Week 3)")
labelled("Objective.", "Compare a value-based method and a policy-based method on the same control task, and "
         "explain when each one is the right tool.")
labelled("Methods and models.", "Tabular Q-learning over a discretized 4-D state (648 states) and REINFORCE "
         "(Williams, 1992) with a Keras policy network (4 → 24 ReLU → 2 softmax) and normalized discounted "
         "returns. Five seeds per method, a sensitivity study on each method's key setting, and greedy checkpoint "
         "tests during training.")
labelled("Tools.", "Python, Gymnasium CartPole-v1, TensorFlow/Keras with tf.function and GradientTape, NumPy, "
         "multiprocessing across 8 CPU cores, Matplotlib.")
labelled("Challenges and how I solved them.", "")
bullet(doc, [("A good policy collapsed late in training. ", None, "b"),
             ("On one seed, a few late updates overwrote key Q-table cells and the final policy fell to 95 steps. "
              "Checkpoint tests showed the episode-950 policy scored 500, so I added best-checkpoint selection and "
              "reported both numbers.", None)])
bullet(doc, [("Slow training loop. ", None, "b"),
             ("Running the network's forward pass in NumPy during each episode and one compiled gradient step per "
              "episode kept REINFORCE to 43 seconds per seed.", None)])
labelled("Outcome.", "Both methods solved CartPole on all five seeds. REINFORCE reached the balancing threshold "
         "about 2.8× faster (196 vs. 543 episodes), earned 58% more cumulative reward, and its final greedy "
         "policy scored a perfect 500 on every seed (Q-learning: 4 of 5).")
labelled("What I learned.", "Generalization across continuous states is why policy-gradient methods learn "
         "faster here, while tables are transparent but brittle. Each family has one setting it is most "
         "sensitive to: discretization for Q-learning, learning rate for REINFORCE.")
labelled("Career alignment.", "Choosing the right algorithm, and proving the choice with multiple seeds, is a "
         "core skill for an ML engineer. This experiment is why I moved to PPO in Week 7.")
figure(doc, os.path.join(W3, "learning_curves.png"), 5.0,
       "Figure 6. Learning curves, mean of five seeds (bands show the range across seeds).")
code_block(doc, '''
@tf.function
def train_step(states, actions, returns):
    """One policy-gradient step on a whole episode."""
    with tf.GradientTape() as tape:
        probs = model(states, training=True)                          # pi(.|s_t)
        taken = tf.gather(probs, actions, axis=1, batch_dims=1)       # pi(a_t|s_t)
        log_probs = tf.math.log(tf.clip_by_value(taken, 1e-8, 1.0))
        loss = -tf.reduce_mean(log_probs * returns)                   # ascent on E[log pi * G]
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss
''', "Code excerpt 4 (cartpole_qlearning_vs_reinforce.py). The REINFORCE update in TensorFlow.")

# ---------------------------------------------------------------- supporting work
h2("Supporting work (Weeks 1, 2 and 6)")
table(doc, ["Week", "Deliverable", "What it shows", "Career relevance"], [
    ["1", "Q-learning for ad placement: 12 states × 5 ads, Gym-style environment, value-iteration check",
     "The learned policy matched the true optimum (13.9% CTR vs. 9.6% for a myopic rule) by avoiding a "
     "high-paying ad that drives users away",
     "Marketing and recommendation problems where the next click matters less than the session"],
    ["2", "Exploration vs. exploitation in a pharmaceutical supply chain: 8 strategies, 10 seeds",
     "ε = 0.3 cut cost 15% vs. a base-stock rule and kept stockouts to 1.3%, but cost the most to train",
     "Explaining the cost of learning on a live system before recommending it"],
    ["6", "RL plan for retail inventory: 15-page report, deck and a NumPy prototype",
     "RL cut the legacy rule's cost by two thirds but lost to a tuned base-stock rule; the plan changed "
     "because of it",
     "Writing a feasibility study and letting evidence change the design"],
], widths=[0.45, 2.1, 2.45, 1.8], size=8.5)

# ---------------------------------------------------------------- skills
h1("3. Skills developed and evidence")
table(doc, ["Skill", "Evidence in this portfolio"], [
    ["Building and optimizing RL models",
     "Q-learning (Weeks 1, 2, 4), REINFORCE (3), hierarchical multi-agent RL (5), PPO with GAE and Lagrangian "
     "constraints (7); hyperparameter tuning turned a −7.6% pricing model into +5.6%"],
    ["Simulation environments", "Five custom Gym/Gymnasium environments, including a multi-agent API and a "
                                "vectorized simulator calibrated from sales history"],
    ["Integrating learning into systems", "SageMaker training jobs, a tuning job, CloudWatch metrics and two "
                                          "real-time endpoints with JSON contracts"],
    ["Experiment design", "Held-out tests, common random numbers, multiple seeds, 95% confidence intervals, "
                          "ablations and sensitivity studies"],
    ["Ethical decision-making", "Fairness floor for small stores, human review of low-evidence pricing states, a "
                                "price-stability penalty for customers, and honest reporting where RL lost"],
    ["Adaptability", "Changed the Week 7 design after the Week 6 prototype lost to a tuned rule; recovered "
                     "from a hidden constraint bug"],
    ["Communication", "Weekly decks with speaker notes and recorded walkthroughs for non-technical "
                      "audiences, building on years of teaching music"],
    ["Leadership", "Six years directing 10–20-person project teams; in this course, owning every project end "
                   "to end from problem framing to deployment"],
], widths=[1.9, 4.9], size=9, bold_first_col=True)

# ---------------------------------------------------------------- resume summary
h1("4. Resume updates")
para(doc, "My resume was last revised in September 2025. The updated version adds a reinforcement-learning skills "
          "group, a Projects section led by four course projects with measured results, a summary rewritten "
          "around decision systems, and fixes to dated details and typos. I also audited the projects from every "
          "course in my Master's program and added the skills they show: deep learning, NLP and generative AI, "
          "big data and streaming, cloud infrastructure, databases, enterprise architecture and project "
          "management. The side-by-side comparison was submitted with the course "
          "assignment.")
table(doc, ["Area", "Before (Sep 2025)", "After (Dec 2026)"], [
    ["Summary", "Generic: “10+ years”, “positive attitude”, “drive to learn”",
     "Decision systems end to end, with two measured RL results"],
    ["Skills", "No reinforcement learning; “Ai Development” line with typos",
     "11 groups: RL, machine and deep learning, NLP and generative AI, MLOps, big data and streaming, databases, "
     "cloud, visualization, architecture and delivery"],
    ["Projects", "None", "Six projects, each with a quantified outcome; the top four from this course; code on GitHub"],
    ["Experience", "Duty lists of 7–8 bullets per role", "Outcome-focused bullets; one Infosys block with the current Lumen role"],
    ["Length and accuracy", "3 pages; old address; Master's dated 12/2024", "2 pages; Tampa; GitHub link; Master's dated Dec 2026"],
], widths=[1.3, 2.6, 2.9], size=9, bold_first_col=True)

# ---------------------------------------------------------------- reflection
h1("5. Reflective summary")
para(doc, "I started this course knowing supervised learning and data pipelines. I am finishing it able to frame "
          "a business decision as a Markov decision process, build the simulator, train value-based, policy-"
          "based and hierarchical agents, and deploy one behind an API on SageMaker.")
para(doc, "The most useful lesson was not an algorithm. Three times, my first model lost or broke: −7.6% revenue in Week 4, a collapsed Q-table in Week 3, and a Week 7 agent that "
          "looked cheap in calm years and fell apart under stress. Each time the fix came from measuring "
          "properly: validation curves in CloudWatch, checkpoint tests, held-out stress scenarios. I now treat a "
          "strong baseline and an honest test as part of the model, not an afterthought.")
para(doc, "Week 6 changed how I think about my own results. My prototype beat the legacy rule by two thirds but lost "
          "to a well-tuned base-stock rule, and I said so in the report. That finding led directly to the Week 7 "
          "residual design, which kept the rule the business trusts and learned only the correction. In a job, "
          "that is how a new model earns adoption.")
para(doc, "The course also connected to work I already do. My Infosys roles have been about keeping orders and "
          "network routes correct under real constraints, and grooming IP circuits at Lumen is a capacity "
          "problem. Constrained RL gives me a way to put fairness, service levels and stability directly into "
          "the objective instead of patching them on afterwards, which matters most where decisions affect "
          "customers and smaller stores.")
para(doc, "Professionally, I am more confident presenting technical trade-offs: every week ended with a deck and a "
          "recorded walkthrough for a business audience. I have published every project from this course on "
          "GitHub (github.com/jasonsiem), with personal data and credentials removed first. Next, I plan to add "
          "short videos to the Week 4 and Week 7 projects, try a curriculum-trained version of the inventory "
          "agent, and target ML and data-engineering roles in operations, logistics and telecom.")

# ---------------------------------------------------------------- references
h1("References")
refs = [
    "Altman, E. (1999). Constrained Markov decision processes. Chapman & Hall/CRC.",
    "Amazon Web Services. (2024). Use reinforcement learning with Amazon SageMaker AI. AWS Documentation. "
    "https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html",
    "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33",
    "Kulkarni, T. D., Narasimhan, K., Saeedi, A., & Tenenbaum, J. (2016). Hierarchical deep reinforcement "
    "learning: Integrating temporal abstraction and intrinsic motivation. In Advances in Neural Information "
    "Processing Systems 29 (pp. 3675–3683).",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization "
    "algorithms. arXiv. https://doi.org/10.48550/arXiv.1707.06347",
    "Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.",
    "Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., … Younis, O. G. (2024). "
    "Gymnasium: A standard interface for reinforcement learning environments. arXiv. "
    "https://doi.org/10.48550/arXiv.2407.17032",
    "Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8(3–4), 279–292. "
    "https://doi.org/10.1007/BF00992698",
    "Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement "
    "learning. Machine Learning, 8(3–4), 229–256. https://doi.org/10.1007/BF00992696",
]
for r in refs:
    p = para(doc, r, size=9.5, after=4)
    p.paragraph_format.left_indent = Pt(24)
    p.paragraph_format.first_line_indent = Pt(-24)

# ---------------------------------------------------------------- appendix
page_break(doc)
h1("Appendix A. Where each piece lives")
para(doc, "All projects are in one public repository: " + "https://github.com/jasonsiem/reinforcement-learning-coursework" + ". Each row below is a folder in it.")
table(doc, ["Piece", "Folder (github.com/jasonsiem/reinforcement-learning-coursework)", "Key files"], [
    ["1", "week7-rl-retail-inventory-ppo", "src/ppo.py, src/train.py, sagemaker_rl_inventory.ipynb, outputs/results.json"],
    ["2", "week4-rl-sagemaker-dynamic-pricing", "src/train.py, sagemaker_rl_pricing.ipynb, outputs/charts/"],
    ["3", "week5-rl-multi-agent-drone-hrl", "mas_drone_hrl.py, outputs/charts/demo_episode.gif"],
    ["4", "week3-rl-qlearning-vs-reinforce", "cartpole_qlearning_vs_reinforce.py, outputs/learning_curves.png"],
    ["–", "week1, week2, week6 folders", "Code, outputs and decks for the supporting work"],
], widths=[0.5, 2.6, 3.7], size=8.5)
para(doc, "The folders also hold each week's deck, speaker notes and video script. The repository README links every week.", size=9,
     color=GREY)

# footer page numbers
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
fp = doc.sections[0].footer.paragraphs[0]
fp.alignment = 1
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fp.add_run()
    if kind:
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), kind)
        r._r.append(fc)
    else:
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = text
        r._r.append(it)
    r.font.size = Pt(8)
doc.sections[0].different_first_page_header_footer = True

doc.core_properties.author = "Jason Siem"
doc.core_properties.title = "Reinforcement Learning Career Portfolio"
doc.save(OUT_DOCX)
print("saved", OUT_DOCX)
if "--no-pdf" not in sys.argv:
    print(to_pdf([OUT_DOCX]))
