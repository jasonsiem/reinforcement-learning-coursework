"""Builds Week5_MAS_Drone_Delivery_HRL.pptx (7 slides + speaker notes) from outputs/.
Run after mas_drone_hrl.py.  Set REPO_URL (env var) to your GitHub link before the final build."""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")
R = json.load(open(os.path.join(OUT, "results.json")))
REPO_URL = os.environ.get("REPO_URL", "https://github.com/drone-fleet-lab/week5-rl-multi-agent-drone-hrl")

NAVY = RGBColor(0x13, 0x23, 0x3F)
NAVY2 = RGBColor(0x1E, 0x35, 0x5C)
SKY = RGBColor(0xE8, 0xF0, 0xF8)
SKY_T = RGBColor(0xBF, 0xD3, 0xEA)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
AQUA = RGBColor(0x1B, 0xAF, 0x7A)
AQUA_D = RGBColor(0x0E, 0x7A, 0x55)
AMBER = RGBColor(0xF2, 0xB1, 0x34)
INK = RGBColor(0x1B, 0x1B, 0x1B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
WARM = RGBColor(0xFD, 0xF0, 0xE9)
HEAD, BODY, MONO = "Segoe UI Semibold", "Segoe UI", "Consolas"

S = {s["strategy"]: s for s in R["summary"]}
rnd, greedy = S["Random dispatch"], S["Greedy nearest (rule)"]
coop, comp = S["HRL - always cooperate"], S["HRL - always compete"]
thr, learn = S["HRL - threshold rule switch"], S["HRL - learned switch (full HRL)"]
best_fixed = max((coop, comp), key=lambda r: r["team_reward"])
best_fixed_name = "always compete" if best_fixed is comp else "always cooperate"
sweep = R["load_sweep"]
sw = lambda strat, rate: next(x for x in sweep if x["strategy"] == strat and x["rate"] == rate)  # noqa: E731
lo_rate, hi_rate = 0.05, 0.60
lo_c, lo_k, lo_l = (sw(s_, lo_rate)["team_reward"] for s_ in ("HRL - always cooperate", "HRL - always compete", "HRL - learned switch (full HRL)"))
hi_c, hi_k, hi_l = (sw(s_, hi_rate)["team_reward"] for s_ in ("HRL - always cooperate", "HRL - always compete", "HRL - learned switch (full HRL)"))
conv = R["episodes_to_converge_95pct"]
nav_sr = 100 * R["nav_final"]["success_rate"]
nav_ratio = R["nav_final"]["path_ratio"]
C = R["config"]
uplift_vs_greedy = learn["team_reward"] - greedy["team_reward"]
del_gain = 100 * (learn["delivered"] / greedy["delivered"] - 1)
crash_cut = 100 * (1 - learn["crashes"] / greedy["crashes"])
gap_best = learn["team_reward"] - best_fixed["team_reward"]
gap_ci = learn["team_reward_ci95"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ------------------------------------------------------------------ helpers
def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        segs = para if isinstance(para, list) else [(para, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=14, color=INK, gap=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.2))))
        pPr.set("indent", str(-int(Inches(0.2))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        segs = it if isinstance(it, list) else [(it, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.name = o.get("font", BODY)
            r.font.color.rgb = o.get("color", color)
    return tb


def card(slide, x, y, w, h, fill=SKY, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    s.shadow.inherit = False
    return s


def bar(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, big, small, big_color=AMBER, small_color=SKY_T, fill=NAVY2, h=1.5):
    card(slide, x, y, w, h, fill)
    text(slide, x + 0.22, y + 0.12, w - 0.44, 0.75, big, size=32, bold=True, color=big_color, font=HEAD)
    text(slide, x + 0.22, y + 0.85, w - 0.44, h - 0.9, small, size=12, color=small_color)


def title(slide, kicker, headline, n):
    bar(slide, 0, 0, 13.333, 0.12, NAVY)
    text(slide, 0.6, 0.35, 12, 0.35, kicker.upper(), size=12, bold=True, color=BLUE, font=HEAD)
    text(slide, 0.6, 0.68, 12.2, 0.9, headline, size=28, bold=True, color=NAVY, font=HEAD)
    text(slide, 0.6, 7.05, 10, 0.3, "Week 5  |  Multi-agent drone delivery with hierarchical reinforcement learning",
         size=10, color=INK2)
    text(slide, 12.2, 7.05, 0.55, 0.3, str(n), size=10, color=INK2, align=PP_ALIGN.RIGHT)


def pic(slide, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def arrow(slide, x1, y1, x2, y2, color=INK2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    return c


NOTES = {}

# ================================================== 1. Title
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.6, 0.55, 8.6, 0.4, "WEEK 5 ASSIGNMENT  |  MULTI-AGENT SYSTEMS + HIERARCHICAL RL", size=13, bold=True, color=AMBER, font=HEAD)
text(s, 0.6, 1.05, 8.6, 1.9, "Teaching a drone fleet when to cooperate and when to compete", size=40, bold=True, color=WHITE, font=HEAD)
text(s, 0.6, 3.05, 8.2, 1.5,
     f"Four delivery drones share a city with no-fly zones, gusty wind, limited batteries and two charging pads. "
     f"Orders arrive in waves: quiet spells, normal trade and lunch rushes. Each drone decides for itself which "
     f"order to take, when to recharge and how to fly there.", size=16, color=SKY_T)
stat(s, 0.6, 4.75, 2.65, f"+{uplift_vs_greedy:.0f}", "team reward per shift vs. a greedy nearest-order dispatcher")
stat(s, 3.45, 4.75, 2.65, f"{del_gain:+.0f}%", "more parcels delivered than the greedy dispatcher")
stat(s, 6.3, 4.75, 2.65, f"-{crash_cut:.0f}%", "fewer battery crashes: drones learned when to recharge")
card(s, 9.55, 0.55, 3.2, 5.7, fill=NAVY2)
text(s, 9.8, 0.75, 2.8, 0.4, "Why a multi-agent system?", size=15, bold=True, color=AMBER, font=HEAD)
bullets(s, 9.8, 1.25, 2.75, 4.9, [
    [("Distributed: ", {"bold": True, "color": WHITE}), ("each drone acts on its own position, battery and the order board. No central solver is needed.", {"color": SKY_T})],
    [("Coupled: ", {"bold": True, "color": WHITE}), ("drones serve the same orders, so one drone's choice changes what the others should do.", {"color": SKY_T})],
    [("Scalable: ", {"bold": True, "color": WHITE}), ("all drones share one learned policy, so adding a drone needs no retraining.", {"color": SKY_T})],
    [("Robust: ", {"bold": True, "color": WHITE}), ("if one drone crashes the rest keep working.", {"color": SKY_T})],
], size=13, gap=8)
text(s, 0.6, 6.6, 9, 0.4, "Python 3.13  |  Gymnasium environment  |  3-level HRL trained from scratch with Q-learning",
     size=12, color=SKY_T)
NOTES[1] = (
    "Hi, this is my Week 5 project: a multi-agent system for drone delivery, trained with hierarchical reinforcement learning.\n\n"
    "The business problem is last-mile delivery. A small fleet of four drones serves a city. Customers post orders, "
    "each with a pickup point, a drop-off point and a deadline. Drones have limited batteries, there are no-fly zones, "
    "wind pushes them off course, and demand comes in waves: quiet periods, normal trade and lunch rushes.\n\n"
    "Why a multi-agent system? Each drone makes its own decisions from local information. That is distributed decision-making, and "
    "the drones are coupled because they compete for the same orders. "
    "It also scales: every drone runs the same learned policy, so adding a fifth drone needs no retraining.\n\n"
    f"The headline: the full hierarchical system earns {uplift_vs_greedy:.0f} more team reward per shift than a greedy "
    f"nearest-order dispatcher. It delivers {del_gain:.0f} percent more parcels and has {crash_cut:.0f} percent fewer battery crashes.")

# ================================================== 2. Environment
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Environment setup", "A Gymnasium environment: 12 × 12 city, 4 drones, waves of orders", 2)
pic(s, os.path.join(CH, "demo_episode_frame.png"), 0.6, 1.6, h=5.3)
X = 5.65
cards = [
    ("State (per drone)", f"Grid cell, battery (0-{C['battery_cap']:.0f}), parcel carried, and the shared order board: pickup, drop-off, time to deadline, time to cancellation."),
    ("Actions (primitive)", "N, S, E, W, hover, interact (pick up or drop off), charge on a pad. A gust replaces a move "
                            f"{100 * C['wind_prob']:.0f}% of the time."),
    ("Transitions + rules", f"Moves cost {C['e_move']:.0f} energy (+{C['e_carry']} if loaded). A battery at 0 is a crash: the drone is out for "
                            f"{C['crash_downtime']} steps and its parcel is lost. Unclaimed orders cancel after {C['pickup_patience']} steps. "
                            f"First drone at the pickup gets the parcel."),
    ("Rewards", f"+{C['r_ontime']:.0f} on-time delivery, +{C['r_late']:.0f} late, {C['r_cancel']:.0f} per cancelled order, "
                f"{C['r_crash']:.0f} crash, {C['r_lost']:.0f} lost parcel, -{C['energy_cost']} per energy unit."),
]
y = 1.6
for head, body in cards:
    card(s, X, y, 7.1, 1.13, fill=SKY)
    text(s, X + 0.22, y + 0.08, 6.7, 0.35, head, size=14, bold=True, color=NAVY, font=HEAD)
    text(s, X + 0.22, y + 0.4, 6.7, 0.75, body, size=12, color=INK)
    y += 1.22
text(s, X, 6.5, 7.2, 0.3, 'gym.make("DroneDelivery-v0"): step() takes {drone_id: action}, PettingZoo parallel style',
     size=10, color=INK2, font=MONO)
NOTES[2] = (
    "Here is the environment. I built it as a Gymnasium environment and registered it, so it is created with gym dot make, "
    "DroneDelivery v0, like the example in the brief. Because it is multi-agent, step takes a dictionary with one action per "
    "drone and returns a reward per drone, in the PettingZoo parallel style.\n\n"
    "On the left is a frame from a real run. Grey blocks are no-fly zones, the two outlined squares are charging pads, "
    "yellow squares are orders waiting to be picked up, and the coloured circles are drones. A P on a drone means it is carrying a parcel.\n\n"
    "On the right are the rules. Each drone sees its own cell and battery plus the public order board. "
    "The primitive actions are the four moves, hover, interact and charge, and wind randomly replaces ten percent of moves. "
    "Moving costs energy, more when loaded. If a battery hits zero the drone crashes, is out for fifteen steps and loses its parcel. "
    "Orders that nobody picks up cancel after thirty-five steps.\n\n"
    "Rewards: plus ten for an on-time delivery, four if late, minus three for each cancelled order, minus twenty-five for a crash, "
    "and a small cost per unit of energy. So the fleet has to balance speed, coverage and energy.")

# ================================================== 3. Cooperation vs competition
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Agent interaction strategies", "Two strategies: share a claims board, or race for the parcels", 3)
cw = 3.05
for i, (head, col, fill, items) in enumerate([
    ("Cooperative mode", BLUE, SKY, [
        "Shared claims board: a claimed order disappears for teammates, so no two drones chase one parcel",
        "Shared positions: a drone sees how many idle teammates are closer",
        f"Reward: {100 * (1 - C['coop_team_share']):.0f}% own + {100 * C['coop_team_share']:.0f}% team average",
        f"Cost: every claim needs a {C['sync_steps']}-step consensus round (hover, sync)",
    ]),
    ("Competitive mode", ORANGE, WARM, [
        "No information sharing: every drone sees every open order",
        "Reward: only its own deliveries and energy",
        "First to the pickup wins and the others have wasted the trip",
        "No coordination overhead: drones commit and fly at once",
    ]),
]):
    x = 0.6 + i * (cw + 0.2)
    card(s, x, 1.6, cw, 3.3, fill=fill)
    bar(s, x, 1.6, cw, 0.1, col)
    text(s, x + 0.2, 1.8, cw - 0.4, 0.4, head, size=15, bold=True, color=NAVY, font=HEAD)
    bullets(s, x + 0.2, 2.25, cw - 0.4, 2.8, items, size=12, gap=5)
card(s, 0.6, 5.1, 2 * cw + 0.2, 1.55, fill=SKY)
text(s, 0.82, 5.22, 2 * cw - 0.2, 1.55, [
    [("The trade-off. ", {"bold": True, "color": NAVY}),
     (f"Competing drones pile onto the same parcels: {comp['wasted_trips']:.0f} wasted trips per shift vs. "
      f"{coop['wasted_trips']:.0f} when cooperating, which hurts most when orders are scarce. In a rush there is enough work for everyone, so "
      f"the consensus round becomes pure lost time. ", {}),
     ("Neither mode wins everywhere. ", {"bold": True, "color": NAVY}),
     ("That is why the top HRL level learns when to switch.", {})]], size=12.5)
pic(s, os.path.join(CH, "load_sweep.png"), 7.15, 1.6, w=5.65)
text(s, 7.2, 4.72, 5.6, 1.6, [
    [(f"Arrival rate {lo_rate}: ", {"bold": True}), (f"cooperate {lo_c:.0f} vs. compete {lo_k:.0f}", {})],
    [(f"Arrival rate {hi_rate}: ", {"bold": True}), (f"cooperate {hi_c:.0f} vs. compete {hi_k:.0f}", {})],
    [("Each point is the mean of ", {"color": INK2}), (f"{R['args']['sweep_episodes']} shifts at a fixed demand level.", {"color": INK2})],
], size=12)
NOTES[3] = (
    "Next, how the agents interact. I implemented two strategies.\n\n"
    "In cooperative mode the drones share information. There is a claims board: when a drone takes an order, it disappears for "
    "its teammates, so two drones never chase the same parcel. Drones also share positions, so each knows whether a teammate is closer. "
    "The reward is half its own result and half the team average. The price of cooperating is a short consensus round: "
    f"before committing to an order, a drone hovers for {C['sync_steps']} steps while the claim is synchronised.\n\n"
    "In competitive mode nothing is shared. Every drone sees every order, is rewarded only for its own deliveries and energy, and the "
    "first one to arrive gets the parcel. A drone that loses the race has wasted the trip.\n\n"
    f"The chart shows the trade-off. When orders are scarce, at an arrival rate of {lo_rate}, cooperation scores {lo_c:.0f} against "
    f"{lo_k:.0f} for competition, because competing drones all chase the same few parcels. In a rush, at {hi_rate}, competition wins, "
    f"{hi_k:.0f} against {hi_c:.0f}. There is plenty of work, races are rare, and the coordination overhead is just lost time. "
    "Because neither strategy is best everywhere, I let the top level of the hierarchy learn when to switch.")

# ================================================== 4. HRL architecture
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Hierarchical reinforcement learning", "Three levels, three timescales: strategy, task, then flight", 4)
levels = [
    ("LEVEL 1  ·  StrategySelector", "Team strategy: cooperate or compete?", AQUA,
     f"Every {C['segment_len']} steps · state = order backlog, recent demand, fleet battery · tabular SMDP Q-learning on team reward"),
    ("LEVEL 2  ·  OptionPolicy (per drone)", "Task: serve order k, recharge, or wait?", BLUE,
     f"When a drone is idle · features: distance, deadline slack, battery margin, teammates closer · linear SMDP Q-learning, one shared policy per mode"),
    ("LEVEL 3  ·  NavController (per drone)", "Flight: N / S / E / W to the sub-goal", NAVY2,
     "Every step · goal-conditioned tabular Q-learning, all goals updated from each transition (Kaelbling, 1993)"),
]
y = 1.6
for i, (head, q, col, body) in enumerate(levels):
    card(s, 0.6, y, 7.4, 1.5, fill=SKY)
    bar(s, 0.6, y, 0.14, 1.5, col)
    text(s, 0.95, y + 0.12, 6.9, 0.3, head, size=11, bold=True, color=col if col != NAVY2 else NAVY, font=HEAD)
    text(s, 0.95, y + 0.42, 6.9, 0.4, q, size=16, bold=True, color=NAVY, font=HEAD)
    text(s, 0.95, y + 0.86, 6.9, 0.6, body, size=11.5, color=INK2)
    if i < 2:
        arrow(s, 4.3, y + 1.5, 4.3, y + 1.78)
    y += 1.78
card(s, 8.4, 1.6, 4.35, 5.2, fill=NAVY)
text(s, 8.65, 1.75, 3.9, 0.35, "How the levels talk", size=15, bold=True, color=AMBER, font=HEAD)
bullets(s, 8.65, 2.2, 3.9, 2.7, [
    [("Down: ", {"bold": True, "color": WHITE}), ("Level 1 sets the mode, which decides what Level 2 sees and how it is rewarded. Level 2 hands Level 3 a sub-goal cell.", {"color": SKY_T})],
    [("Up: ", {"bold": True, "color": WHITE}), ("rewards collected while an option runs are discounted and summed into one SMDP update (Sutton et al., 1999).", {"color": SKY_T})],
    [("Training: ", {"bold": True, "color": WHITE}), ("bottom-up, as in h-DQN (Kulkarni et al., 2016). Flight first, then tasks in each mode, then strategy with lower levels frozen.", {"color": SKY_T})],
], size=12, gap=7)
text(s, 8.65, 5.05, 3.9, 1.7, [
    [("# every 20 steps", {"color": SKY_T})],
    [("mode = selector.select(state)", {"color": WHITE})],
    [("# when a drone is idle", {"color": SKY_T})],
    [("option = pols[mode].argmax(φ)", {"color": WHITE})],
    [("# every step", {"color": SKY_T})],
    [("a = nav.act(cell, subgoal)", {"color": WHITE})],
], size=11, font=MONO, space_after=1)
NOTES[4] = (
    "This is the hierarchy, which is the core of the project. Each decision is split across three levels running on different timescales.\n\n"
    f"Level 1, the strategy selector, answers the question from the brief: cooperate or compete? Every {C['segment_len']} steps it looks at the "
    "order backlog, how many orders arrived recently, and the fleet's average battery, then picks a team mode. "
    "It is tabular Q-learning in the semi-Markov setting, because one decision lasts many steps.\n\n"
    "Level 2 is the task allocator inside each drone. When a drone is idle it picks an option: serve one of the four nearest orders, recharge, or wait. "
    "It scores each option with a linear Q-function over features like distance, deadline slack, battery margin after the trip, and "
    "how many teammates are closer. All drones share the weights, one policy per mode. This is the options framework from Sutton, Precup and Singh.\n\n"
    "Level 3 is the flight controller. Given a sub-goal cell it chooses the primitive moves. It is a goal-conditioned Q-table, and every "
    "transition updates the values for all 124 goals at once, a trick from Kaelbling's 1993 paper. That makes it train in seconds.\n\n"
    "Information flows down as goals and back up as rewards. I trained bottom-up, like h-DQN: flying first, then task choice in each mode, "
    "then the strategy selector with the lower levels frozen.")

# ================================================== 5. Training
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Training and monitoring", "Each level learned bottom-up; team reward rose at every stage", 5)
pic(s, os.path.join(CH, "training_curves.png"), 0.5, 1.5, w=8.0)
X = 8.85
stat(s, X, 1.6, 3.9, f"{nav_sr:.0f}%", f"of sub-goals reached by Level 3, in {nav_ratio:.2f}× the shortest path "
                                         f"despite wind", big_color=NAVY, small_color=INK2, fill=SKY, h=1.45)
stat(s, X, 3.2, 3.9, f"{conv['cooperative']} / {conv['competitive']}", "episodes for Level 2 (cooperative / competitive) to reach 95% of final reward",
     big_color=BLUE, small_color=INK2, fill=SKY, h=1.45)
stat(s, X, 4.8, 3.9, f"ep. {R['selector_best_episode']}", "Level 1 checkpoint kept: best of 8 checks on 40 validation shifts "
     "(seeds disjoint from test)", big_color=AQUA_D, small_color=INK2, fill=SKY, h=1.45)
text(s, 0.6, 6.4, 8.0, 0.5,
     f"Training time: {R['training_seconds']:.0f} s on a laptop CPU (NumPy only). Per-episode logs: outputs/training_log_*.csv. "
     "Time to convergence = episodes until the 50-episode average closes 95% of the gap from start to final.",
     size=11, color=INK2)
NOTES[5] = (
    "Here's the training. I tracked cumulative team reward per shift as the main learning metric. A shift is 240 steps.\n\n"
    f"Level 3 trained first, on random start and goal pairs. It reaches {nav_sr:.0f} percent of sub-goals, taking about {nav_ratio:.2f} times the "
    f"shortest path because wind keeps pushing it off course. It passed 95 percent after {R['nav_episodes_to_95pct']} episodes.\n\n"
    f"Level 2 then trained for {R['args']['option_episodes']} shifts in each mode, with exploration decaying from 30 percent to 2 percent. The blue and orange "
    "curves start near zero, because untrained drones crash and miss deadlines, and climb steadily. "
    f"Using 95 percent of the final reward as my convergence point, that took about {conv['cooperative']} episodes in cooperative mode "
    f"and {conv['competitive']} in competitive mode.\n\n"
    f"Finally the green curve is the strategy selector, trained for {R['args']['selector_episodes']} shifts with the lower levels frozen. "
    "It starts high, because the drones already know their jobs, and the remaining gains come from choosing the right mode at the right time. "
    "This curve is noisy, so every 200 episodes I scored the greedy policy on 40 separate validation shifts and kept the best checkpoint, "
    f"which came from episode {R['selector_best_episode']}. The test shifts were never used for that choice. "
    f"The whole pipeline trains in about {R['training_seconds'] / 60:.0f} minutes on a laptop CPU, and every episode is logged to CSV.")

# ================================================== 6. Results
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
headline = ("HRL beats the rules; learned switching "
            + ("beats every fixed mode" if learn["team_reward"] > max(comp["team_reward"], thr["team_reward"]) + gap_ci
               else "ties the best fixed mode"))
title(s, f"Evaluation on {R['args']['eval_episodes']} held-out shifts (same seeds for every strategy)", headline, 6)
pic(s, os.path.join(CH, "strategy_comparison.png"), 0.45, 1.55, w=7.4)
# metric table
rows = [("Strategy", "Delivered", "On-time", "Wasted trips", "Crashes"),
        ("Greedy nearest", greedy), ("HRL cooperate", coop), ("HRL compete", comp), ("HRL learned switch", learn)]
tx, ty, cwid = 0.6, 5.45, [2.2, 1.2, 1.2, 1.4, 1.1]
tbl = s.shapes.add_table(len(rows), 5, Inches(tx), Inches(ty), Inches(sum(cwid)), Inches(1.45)).table
for j, wd in enumerate(cwid):
    tbl.columns[j].width = Inches(wd)
for i, row in enumerate(rows):
    vals = row if i == 0 else (row[0], f"{row[1]['delivered']:.1f}", f"{100 * row[1]['ontime_rate']:.0f}%",
                               f"{row[1]['wasted_trips']:.1f}", f"{row[1]['crashes']:.2f}")
    for j, v in enumerate(vals):
        cell = tbl.cell(i, j)
        cell.text = v
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if i == 0 else (SKY if i % 2 else WHITE)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        r = p.runs[0]
        r.font.size = Pt(11)
        r.font.name = BODY
        r.font.bold = i == 0 or i == len(rows) - 1
        r.font.color.rgb = WHITE if i == 0 else INK
pic(s, os.path.join(CH, "selector_policy.png"), 8.15, 1.55, w=4.65)
card(s, 8.15, 4.35, 4.65, 2.3, fill=NAVY)
bullets(s, 8.38, 4.52, 4.25, 2.45, [
    [("Learning beats rules: ", {"bold": True, "color": WHITE}),
     (f"every HRL variant scores > {coop['team_reward'] - 1:.0f} vs. {greedy['team_reward']:.0f} (greedy) and {rnd['team_reward']:.0f} (random).", {"color": SKY_T})],
    [("Learned switch: ", {"bold": True, "color": WHITE}),
     (f"{learn['team_reward']:.0f} ± {gap_ci:.0f}, vs. {best_fixed['team_reward']:.0f} for {best_fixed_name} and {thr['team_reward']:.0f} for the threshold rule. "
      f"It cooperates {100 * learn['coop_share']:.0f}% of the time.", {"color": SKY_T})],
    [("Same reward, less waste: ", {"bold": True, "color": WHITE}),
     (f"{learn['wasted_trips']:.1f} wasted trips per shift vs. {comp['wasted_trips']:.1f} when always competing "
      f"({100 * (1 - learn['wasted_trips'] / comp['wasted_trips']):.0f}% fewer empty flights).", {"color": SKY_T})],
], size=11.5, gap=5)
NOTES[6] = (
    f"Now the results. I evaluated every strategy on the same {R['args']['eval_episodes']} unseen shifts, with the same random seeds, so the "
    "comparison is fair. The bars show mean team reward with 95 percent confidence intervals.\n\n"
    f"First, learning clearly beats hand-written rules. Random dispatch scores {rnd['team_reward']:.0f} and the greedy nearest-order "
    f"dispatcher {greedy['team_reward']:.0f}. Every hierarchical variant scores above {coop['team_reward'] - 1:.0f}. Most of that gain comes from "
    f"Level 2 learning when to recharge and which orders are worth it, so crashes drop from about {greedy['crashes']:.1f} to {learn['crashes']:.1f} per shift.\n\n"
    f"Second, cooperation versus competition. Always cooperating scores {coop['team_reward']:.0f}. It almost never wastes a trip, "
    f"{coop['wasted_trips']:.0f} per shift compared with {comp['wasted_trips']:.0f} when competing, but it pays the consensus overhead in every rush. "
    f"Always competing scores {comp['team_reward']:.0f}.\n\n"
    f"Third, the full HRL system with the learned switch scores {learn['team_reward']:.0f}, plus or minus {gap_ci:.0f}, and cooperates "
    f"{100 * learn['coop_share']:.0f} percent of the time. "
    + ("That is better than every fixed strategy. "
       if learn["team_reward"] > max(comp["team_reward"], thr["team_reward"]) + gap_ci else
       f"That is statistically tied with the best fixed strategy and with my hand-tuned threshold rule, which scored {thr['team_reward']:.0f}. "
       "I want to be honest that the learned switch did not clearly beat them on reward. Its value is that it found a comparable policy on its own, "
       "without me knowing in advance which mode is better or where the threshold should sit. And it gets there with "
       f"{learn['wasted_trips']:.1f} wasted trips per shift instead of {comp['wasted_trips']:.1f}, about "
       f"{100 * (1 - learn['wasted_trips'] / comp['wasted_trips']):.0f} percent fewer empty flights, which means less congestion and less risk in shared airspace. ")
    + "On the right is the policy it learned. Once six or more orders are waiting, it almost always competes, which matches the trade-off from slide 3. "
    "With a small backlog its choices are mixed. There the two modes score about the same, so the value estimates are noisy. "
    "Even so, at the quietest demand level in the sweep it scored "
    f"{lo_l:.0f}, close to always cooperating at {lo_c:.0f} and well above always competing at {lo_k:.0f}.")

# ================================================== 7. Conclusion
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.6, 0.45, 12, 0.4, "CONCLUSIONS, NEXT STEPS AND REPOSITORY", size=13, bold=True, color=AMBER, font=HEAD)
text(s, 0.6, 0.85, 12.2, 0.9, "Hierarchy made the problem learnable; switching strategy is a learned decision, not a guess",
     size=26, bold=True, color=WHITE, font=HEAD)
cols3 = [
    ("What I learned", [
        "Splitting by timescale turned one huge problem into three small ones that each trained in seconds to minutes",
        "Cooperation helps most when agents would collide over scarce resources. When resources are plentiful, coordination overhead dominates",
        "A learned high-level policy matched a hand-tuned rule without me knowing the threshold in advance",
    ]),
    ("Limitations", [
        "Grid world with 4 homogeneous drones; real airspace is 3D and continuous",
        "Level 1 values are noisy: segment rewards vary a lot from shift to shift",
        "Levels are trained in sequence and frozen; joint fine-tuning was not explored",
    ]),
    ("Next steps", [
        "Replace tabular/linear levels with neural nets (PPO or DQN), e.g. via RLlib or PettingZoo",
        "Per-drone strategy choice and learned communication instead of a fixed claims board",
        "Variance reduction for Level 1: difference rewards or a centralised critic (MAPPO-style)",
    ]),
]
for i, (h, items) in enumerate(cols3):
    x = 0.6 + i * 4.1
    card(s, x, 1.95, 3.9, 2.85, fill=NAVY2)
    text(s, x + 0.2, 2.07, 3.5, 0.35, h, size=15, bold=True, color=AMBER, font=HEAD)
    bullets(s, x + 0.2, 2.5, 3.5, 2.7, items, size=11.5, color=SKY_T, gap=5)
text(s, 0.6, 5.05, 12.2, 0.4, [[("Repository: ", {"bold": True, "color": AMBER}), (REPO_URL, {"color": WHITE, "font": MONO, "size": 13})]], size=14)
text(s, 0.6, 5.45, 12.2, 0.35, "mas_drone_hrl.py (environment, 3 HRL levels, training, evaluation)  ·  outputs/ (results.json, training logs, charts, demo GIF, models)  ·  build_deck.py  ·  README.md",
     size=11, color=SKY_T)
text(s, 0.6, 5.95, 12.2, 1.0, [
    "References: Busoniu, Babuska & De Schutter (2008); Kaelbling (1993); Kulkarni et al. (2016); Sutton, Precup & Singh (1999); "
    "Tan (1993); Terry et al. (2021); Towers et al. (2024); Watkins & Dayan (1992). Full APA list in README.md.",
    [("Questions and feedback welcome: which strategy would you trust with your lunch order?", {"bold": True, "color": WHITE})]],
    size=10.5, color=SKY_T, space_after=4)
NOTES[7] = (
    "To wrap up.\n\n"
    "What I learned: the hierarchy is what made this tractable. One flat agent would have to learn flying, task choice and team strategy "
    "from a single reward. Split by timescale, each level is small enough to learn quickly, and the whole thing trains in a few minutes on a laptop.\n\n"
    "On cooperation versus competition, the lesson is that cooperation pays off when agents would otherwise collide over scarce "
    "resources. When there is plenty to go around, the coordination overhead costs more than it saves. And the learned "
    "high-level policy discovered that trade-off on its own.\n\n"
    "Limitations: it's a grid world with four identical drones, the top level's estimates are noisy, and I trained the levels in sequence "
    "rather than jointly.\n\n"
    "Next steps would be neural network levels trained with PPO or DQN, per-drone strategy choices with learned communication, and "
    "lower-variance credit assignment for the top level, for example difference rewards or a centralised critic.\n\n"
    "The code, training logs, charts and models are all in the repository linked here, with full APA references in the README. "
    "I'd really welcome your feedback and questions, especially ideas for making the strategy selector more decisive. Thanks for watching.")

# ------------------------------------------------------------------ concise speaker notes (video narration)
# ~850 words total: about 6 minutes at 145 words/min, leaving ~60 s for the screen demos.
tied = not (learn["team_reward"] > max(comp["team_reward"], thr["team_reward"]) + gap_ci)
waste_cut = 100 * (1 - learn["wasted_trips"] / comp["wasted_trips"])
NOTES = {
    1: ("Hi, this is my Week 5 project: a multi-agent system for drone delivery, trained with hierarchical reinforcement learning.\n\n"
        "The business problem is last-mile delivery. Four drones serve a city. Customers post orders with a pickup point, a drop-off point "
        "and a deadline. Batteries are limited, there are no-fly zones and wind, and demand comes in waves.\n\n"
        "A multi-agent system fits because each drone decides for itself from local information, but the drones are coupled: they serve the same orders. "
        "All drones share one learned policy, so the fleet can grow without retraining.\n\n"
        f"The headline: the trained system earns {uplift_vs_greedy:.0f} more team reward per shift than a greedy dispatcher, "
        f"delivers {del_gain:.0f} percent more parcels and has {crash_cut:.0f} percent fewer battery crashes."),
    2: ("Here is the environment. It's a Gymnasium environment, registered so you create it with gym dot make, like the example in the brief. "
        "Because it's multi-agent, step takes one action per drone and returns one reward per drone.\n\n"
        "On the left is a frame from a real run: grey no-fly zones, two charging pads, yellow waiting orders, and coloured drones. A P means the drone is carrying a parcel.\n\n"
        "Each drone sees its cell, its battery and the public order board. Actions are four moves, hover, interact and charge, and wind replaces ten percent of moves. "
        "If a battery hits zero, the drone crashes and loses its parcel. Unpicked orders cancel after thirty-five steps.\n\n"
        "Rewards: plus ten on time, plus four late, minus three per cancelled order, minus twenty-five per crash, plus a small energy cost."),
    3: ("Next, how the agents interact. I implemented two strategies.\n\n"
        "In cooperative mode drones share a claims board, so a claimed order disappears for teammates. They also share positions, and half their reward is the team average. "
        f"The cost is a {C['sync_steps']}-step consensus round before each claim.\n\n"
        "In competitive mode nothing is shared. Each drone is rewarded only for its own deliveries, and the first to arrive gets the parcel, so losers waste the trip.\n\n"
        f"The chart shows the trade-off. When orders are scarce, cooperation wins: {lo_c:.0f} against {lo_k:.0f}. "
        f"In a rush, competition wins, {hi_k:.0f} against {hi_c:.0f}, because races are rare and the coordination overhead is just lost time. "
        "Since neither mode wins everywhere, the top of my hierarchy learns when to switch."),
    4: ("This is the hierarchy: three levels on three timescales.\n\n"
        f"Level 1 picks the team strategy, cooperate or compete, every {C['segment_len']} steps. It looks at the order backlog, recent demand and fleet battery, "
        "and uses tabular Q-learning in the semi-Markov setting, because each decision lasts many steps.\n\n"
        "Level 2 runs inside each drone. When the drone is idle it picks an option: one of the four nearest orders, recharge, or wait. "
        "A linear Q-function scores options from features like distance, deadline slack and battery margin. This is the options framework from Sutton, Precup and Singh.\n\n"
        "Level 3 flies to the chosen sub-goal with primitive moves. It's a goal-conditioned Q-table where each transition updates every goal at once, following Kaelbling.\n\n"
        "Goals flow down and rewards flow up. I trained bottom-up, like h-DQN."),
    5: ("Here's training, measured as cumulative team reward per 240-step shift.\n\n"
        f"Level 3 reaches {nav_sr:.0f} percent of sub-goals despite wind, and took a few seconds to train.\n\n"
        f"Level 2 trained for {R['args']['option_episodes']} shifts per mode. The blue and orange curves start near zero, because untrained drones crash and miss deadlines, then climb. "
        f"They reached 95 percent of final reward after about {conv['cooperative']} and {conv['competitive']} episodes.\n\n"
        "The green curve is the strategy selector, with lower levels frozen. It starts high because the drones already know their jobs. "
        f"It's noisy, so every 200 episodes I scored it on 40 separate validation shifts and kept the best checkpoint, from episode {R['selector_best_episode']}.\n\n"
        f"Everything trains in under {R['training_seconds'] / 60 + 1:.0f} minutes on a laptop, and every episode is logged to CSV."),
    6: (f"Now results, on {R['args']['eval_episodes']} unseen shifts with the same seeds for every strategy.\n\n"
        f"Learning clearly beats rules: random dispatch scores {rnd['team_reward']:.0f}, greedy {greedy['team_reward']:.0f}, and every hierarchical variant is above {coop['team_reward'] - 1:.0f}. "
        f"Much of that comes from Level 2 learning when to recharge, so crashes fall from {greedy['crashes']:.1f} to {learn['crashes']:.1f} per shift.\n\n"
        f"Always cooperating scores {coop['team_reward']:.0f} and always competing {comp['team_reward']:.0f}. "
        f"The learned switch scores {learn['team_reward']:.0f}, plus or minus {gap_ci:.0f}. "
        + ("That beats every fixed strategy. " if not tied else
           f"To be honest, that's a statistical tie with always competing and with my hand-tuned threshold rule at {thr['team_reward']:.0f}. ")
        + f"But it found that policy on its own, and with {waste_cut:.0f} percent fewer wasted trips: {learn['wasted_trips']:.1f} instead of {comp['wasted_trips']:.1f}.\n\n"
        "On the right is its policy. With six or more orders waiting it almost always competes. With a small backlog the choices are mixed, because the modes score about the same there."),
    7: ("To wrap up. The hierarchy is what made this learnable. Split by timescale, each level is small enough to train quickly. "
        "And cooperation pays off when agents would collide over scarce resources. When work is plentiful, coordination overhead costs more than it saves.\n\n"
        "Limitations: it's a grid world with four identical drones, the top level is noisy, and the levels were trained in sequence.\n\n"
        "Next steps: neural network levels with PPO or DQN, per-drone strategy choice with learned communication, and lower-variance credit assignment for the top level.\n\n"
        "Code, logs, charts and models are in the repository on this slide, with full APA references in the README. "
        "I'd welcome your feedback and questions, especially ideas for making the strategy selector more decisive. Thanks for watching."),
}

for i, slide in enumerate(prs.slides, start=1):
    slide.notes_slide.notes_text_frame.text = NOTES[i]

path = os.path.join(HERE, "Week5_MAS_Drone_Delivery_HRL.pptx")
prs.save(path)
with open(os.path.join(HERE, "speaker_notes.json"), "w", encoding="utf-8") as f:
    json.dump(NOTES, f, indent=2, ensure_ascii=False)
with open(os.path.join(HERE, "speaking_notes.txt"), "w", encoding="utf-8") as f:
    for i in range(1, 8):
        f.write(f"--- Slide {i} ---\n{NOTES[i]}\n\n")
print("saved", path)
