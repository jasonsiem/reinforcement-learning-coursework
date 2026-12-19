"""Builds Week6_RL_Retail_Inventory_Plan.pptx (7 slides + speaker notes) from outputs/results.json.
Also writes speaker_notes.json, speaking_notes.txt and video_script.md (same words as the notes).
Set REPO_URL (env var) to your GitHub link before the final build."""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")
R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
REPO_URL = os.environ.get("REPO_URL", "https://github.com/<your-username>/week6-rl-retail-inventory-plan")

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
MINT = RGBColor(0xE6, 0xF6, 0xEF)
HEAD, BODY = "Segoe UI Semibold", "Segoe UI"

N = {r["policy"]: r for r in R["test_normal"]}
S = {r["policy"]: r for r in R["test_stress"]}
leg, bs, ql, qf = (N[k] for k in ("Legacy min/max", "Tuned base-stock", "Q-learning (cost only)", "Q-learning + fairness"))
legS, bsS, qlS, qfS = (S[k] for k in ("Legacy min/max", "Tuned base-stock", "Q-learning (cost only)", "Q-learning + fairness"))
k = lambda v: f"${v / 1000:,.0f}k"  # noqa: E731
pct = lambda a, b: 100 * (1 - a / b)  # noqa: E731
cut_q_vs_leg = pct(ql["total_cost"], leg["total_cost"])
cut_bs_vs_leg = pct(bs["total_cost"], leg["total_cost"])
gap_q_vs_bs = 100 * (ql["total_cost"] / bs["total_cost"] - 1)
gap_qS_vs_bsS = 100 * (qlS["total_cost"] / bsS["total_cost"] - 1)
cal = R["calibration"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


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
            r.font.name = BODY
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
    text(slide, x + 0.22, y + 0.12, w - 0.44, 0.75, big, size=30, bold=True, color=big_color, font=HEAD)
    text(slide, x + 0.22, y + 0.85, w - 0.44, h - 0.9, small, size=12, color=small_color)


def title(slide, kicker, headline, n):
    bar(slide, 0, 0, 13.333, 0.12, NAVY)
    text(slide, 0.6, 0.35, 12, 0.35, kicker.upper(), size=12, bold=True, color=BLUE, font=HEAD)
    text(slide, 0.6, 0.68, 12.2, 0.9, headline, size=28, bold=True, color=NAVY, font=HEAD)
    text(slide, 0.6, 7.05, 10, 0.3, "Week 6  |  Reinforcement learning plan for multi-store retail inventory",
         size=10, color=INK2)
    text(slide, 12.2, 7.05, 0.55, 0.3, str(n), size=10, color=INK2, align=PP_ALIGN.RIGHT)


NOTES = []


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t
    NOTES.append(t)


# ---------------------------------------------------------------- 1 title / problem hook
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
bar(s, 0.6, 0.9, 0.9, 0.08, AMBER)
text(s, 0.6, 1.15, 8.2, 0.4, "WEEK 6  |  RL PROJECT PLAN", size=14, bold=True, color=AMBER, font=HEAD)
text(s, 0.6, 1.6, 8.0, 2.2, "Teaching a retail chain when, how much and from whom to reorder",
     size=38, bold=True, color=WHITE, font=HEAD)
text(s, 0.6, 3.85, 7.6, 1.2, "A reinforcement learning plan that sets weekly reorder quantities for every store "
     "from live sales, stock, supplier reliability and season, with fairness built in.", size=17, color=SKY_T)
stat(s, 8.9, 1.15, 3.8, "$1.77T", "global cost of out-of-stocks + overstocks in 2023, per IHL Group (Retail TouchPoints, 2023)")
stat(s, 8.9, 2.85, 3.8, "~2 / 3", "of that cost is out-of-stocks; ~1/3 is overstock (Retail TouchPoints, 2023)")
stat(s, 8.9, 4.55, 3.8, f"{100 * (1 - leg['fill_rate']):.0f}%", "of demand lost to stockouts under the chain's static "
     "min/max rule in our 6-store simulation", big_color=ORANGE)
text(s, 0.6, 6.55, 9, 0.4, "Problem  →  RL design  →  training plan  →  prototype evidence  →  challenges & ethics  →  Week 7",
     size=13, color=SKY_T)
notes(s, "Hi, this is my Week 6 project plan: applying reinforcement learning to retail inventory management. "
      "Retailers lose a huge amount of money to inventory that's in the wrong place at the wrong time. IHL Group estimated "
      "that out-of-stocks plus overstocks cost retailers about 1.77 trillion dollars worldwide in 2023, and about two thirds "
      "of that was out-of-stocks. "
      "My scenario is a six-store chain that still reorders with a static min/max rule. In my simulation, that rule loses "
      f"about {100 * (1 - leg['fill_rate']):.0f} percent of demand to stockouts. "
      "I'll cover the problem, my RL design, the training plan, a prototype that tests the idea, and the challenges and ethics.")

# ---------------------------------------------------------------- 2 business problem
s = prs.slides.add_slide(BLANK)
title(s, "The business problem", "Six stores, two suppliers, one rule that ignores the season", 2)
s.shapes.add_picture(os.path.join(CH, "demand_profile.png"), Inches(0.6), Inches(1.7), width=Inches(6.6))
text(s, 0.6, 4.75, 6.6, 0.3, "One simulated year of chain demand vs. the seasonal forecast: shocks the forecast cannot see.",
     size=11, color=INK2)
bullets(s, 7.6, 1.75, 5.2, 3.6, [
    [("Balancing stores: ", {"bold": True}), ("a 220-unit/week flagship and two 35–45-unit rural stores compete for "
                                               "one supplier's weekly truck capacity.", {})],
    [("Costly errors both ways: ", {"bold": True}), ("a lost sale costs $20 (margin + goodwill); a unit sitting on the "
                                                     "shelf costs $0.25 a week.", {})],
    [("Unreliable supply: ", {"bold": True}), ("national supplier A is cheap but late 12% of the time; small regional "
                                               "supplier B is faster but costs $0.60/unit more.", {})],
    [("Season + shocks: ", {"bold": True}), ("±30% seasonality, a 55% holiday spike and random demand swings.", {})],
], size=14)
stat(s, 0.6, 5.2, 3.0, f"{100 * leg['fill_rate']:.1f}%", "fill rate under the legacy min/max rule", big_color=ORANGE, h=1.45)
stat(s, 3.8, 5.2, 3.0, f"{100 * leg['stockout_week_share']:.0f}%", "of store-weeks have a stockout", big_color=ORANGE, h=1.45)
stat(s, 7.0, 5.2, 2.75, k(leg["total_cost"]), "annual holding + shortage + ordering cost", h=1.45)
stat(s, 9.95, 5.2, 2.8, "Fixed rule", "no seasonality, no supplier choice, no learning", big_color=SKY_T, h=1.45)
notes(s, "Here's the problem. A downtown flagship sells about 220 units a week, and two rural stores sell 35 to 45. "
      "They all order from one national supplier with limited weekly truck capacity, so they compete for stock. "
      "Mistakes cost money both ways. A lost sale costs about 20 dollars in margin and goodwill. A unit on the shelf costs "
      "25 cents a week. The national supplier is cheap but late 12 percent of the time. A small regional supplier is faster "
      "and more reliable but costs a bit more. Demand is seasonal, with a holiday spike and random shocks the forecast "
      "can't see, as the chart shows. "
      f"The current rule ignores all of this. It reaches only a {100 * leg['fill_rate']:.0f} percent fill rate, with a "
      f"stockout in {100 * leg['stockout_week_share']:.0f} percent of store-weeks.")

# ---------------------------------------------------------------- 3 RL design
s = prs.slides.add_slide(BLANK)
title(s, "RL model design", "An MDP per store-week, one shared policy for the whole chain", 3)
cols = [
    ("STATE  s", BLUE, SKY, [
        "Inventory on hand + on order, in weeks of cover",
        "Sales trend: last 4 weeks vs. forecast",
        "Season / holiday phase, promotions",
        "Supplier on-time rate (rolling) and lead times",
        "Store size, DC capacity left this week",
    ]),
    ("ACTION  a", ORANGE, WARM, [
        "Order-up-to level: 0 (skip) or 3–7 weeks of cover",
        "Supplier: national A or regional B",
        "Prototype: 8 × 2 = 16 discrete actions",
        "Week 7: continuous residual on top of a base-stock order",
        "Hard limits: shelf space, DC capacity, budget",
    ]),
    ("REWARD  r = − cost", AQUA_D, MINT, [
        "Holding cost ($0.25/unit/week)",
        "Shortage cost ($20/lost unit)",
        "Ordering ($40/order) and overflow ($3/unit)",
        "Supplier premium ($0.60/unit from B)",
        "Fairness: + weight on small-store stockouts, supplier-share floor",
    ]),
]
for i, (h, c, f, items) in enumerate(cols):
    x = 0.6 + i * 4.1
    card(s, x, 1.75, 3.85, 3.65, f)
    bar(s, x, 1.75, 3.85, 0.1, c)
    text(s, x + 0.25, 1.98, 3.4, 0.4, h, size=17, bold=True, color=c, font=HEAD)
    bullets(s, x + 0.25, 2.5, 3.4, 2.9, items, size=12.5, gap=5)
card(s, 0.6, 5.6, 12.1, 1.0, NAVY)
text(s, 0.85, 5.75, 11.7, 1.1, [
    [("Objective: ", {"bold": True, "color": AMBER}),
     ("maximise E[ Σ γᵗ rₜ ] with γ = 0.95 over a 52-week horizon.  ", {"color": WHITE}),
     ("Policy: ", {"bold": True, "color": AMBER}),
     ("π(a | s) shared by all stores (parameter sharing); state is scale-free, so one policy serves "
      "a 35-unit and a 220-unit store and new stores start with a trained policy.", {"color": WHITE})]], size=14)
notes(s, "Here's the RL formulation. Each store, each week, is one decision. "
      "The state holds what a good planner would check: stock on hand and on order in weeks of cover, recent sales against "
      "forecast, the season, the supplier's recent on-time rate, and the distribution center's remaining capacity. "
      "The action is how far to top up, as an order-up-to level, plus which supplier to use. That's sixteen choices in the "
      "prototype and a continuous adjustment on top of a base-stock order in Week 7. "
      "The reward is negative total cost: holding, shortage, ordering, overflow and supplier premium, plus fairness terms. "
      "All stores share one policy. Because the state is in weeks of cover, the same policy fits a tiny rural store and the "
      "flagship, and a new store starts with a trained policy.")

# ---------------------------------------------------------------- 4 training + adaptation
s = prs.slides.add_slide(BLANK)
title(s, "Training & adaptation plan", "Learn from history in a simulator, then adapt to live data safely", 4)
steps = [
    ("1", "Historical data", "2+ years of POS, stock, receipts, supplier ASNs. Uncensor demand hidden by stockouts."),
    ("2", "Calibrated simulator", "Fit store demand, season index, noise, lead-time distributions. Validate on a held-out year."),
    ("3", "Pre-train", "Behaviour-clone today's rule, then train PPO in the simulator on thousands of simulated years."),
    ("4", "Shadow mode", "Policy recommends, planners decide. Compare cost and fill on live data for 8–12 weeks."),
    ("5", "Canary rollout", "Live in 1–2 stores with guardrails and a fallback to base-stock; widen when KPIs hold."),
]
for i, (n, h, d) in enumerate(steps):
    x = 0.6 + i * 2.47
    card(s, x, 1.75, 2.3, 2.45, SKY)
    text(s, x + 0.2, 1.88, 0.6, 0.5, n, size=26, bold=True, color=BLUE, font=HEAD)
    text(s, x + 0.2, 2.45, 1.95, 0.4, h, size=14, bold=True, color=NAVY, font=HEAD)
    text(s, x + 0.2, 2.9, 1.95, 1.3, d, size=11.5, color=INK)
card(s, 0.6, 4.4, 6.0, 2.45, WARM)
text(s, 0.85, 4.52, 5.6, 0.4, "Why PPO (Week 7 algorithm)", size=15, bold=True, color=ORANGE, font=HEAD)
bullets(s, 0.85, 4.95, 5.6, 1.9, [
    "Stable, clipped policy updates: no wild order swings between retrains (Schulman et al., 2017)",
    "Handles continuous state and actions, so no coarse discretisation",
    "Deep RL has matched or beaten heuristics on lost-sales and dual-sourcing problems (Gijsbrechts et al., 2022)",
], size=12.5, gap=4)
card(s, 6.75, 4.4, 5.95, 2.45, MINT)
text(s, 7.0, 4.52, 5.5, 0.4, "Adapting to change", size=15, bold=True, color=AQUA_D, font=HEAD)
bullets(s, 7.0, 4.95, 5.5, 1.9, [
    "Seasonality: season phase and holiday flags are in the state",
    "Sudden shifts: the trend feature reacts within weeks; drift monitors trigger re-calibration",
    "Weekly incremental fine-tuning on fresh data; full retrain each quarter",
], size=12.5, gap=4)
notes(s, "Training happens in five steps. First, at least two years of sales, stock and supplier delivery history. "
      "Stockouts hide true demand, so that data has to be uncensored. "
      "Second, I calibrate a simulator from the history and validate it on a held-out year. "
      "Third, I pre-train: first imitate today's rule, then train with PPO over thousands of simulated years. "
      "Fourth, shadow mode: the policy only recommends while planners keep deciding. "
      "Fifth, a canary rollout in one or two stores with guardrails and an automatic fallback. "
      "I chose PPO because its clipped updates are stable and it handles continuous inputs. Published work also shows deep RL "
      "can match or beat classic heuristics on lost-sales and dual-sourcing problems. "
      "To adapt, season flags are in the state, a trend feature catches sudden shifts, drift monitors trigger "
      "re-calibration, and the policy is fine-tuned weekly.")

# ---------------------------------------------------------------- 5 prototype evidence
s = prs.slides.add_slide(BLANK)
title(s, "Prototype evidence", "A small tabular agent already cuts cost by two thirds, but has not beaten a tuned heuristic yet", 5)
s.shapes.add_picture(os.path.join(CH, "cost_comparison.png"), Inches(0.6), Inches(1.75), width=Inches(7.3))
text(s, 0.6, 5.62, 7.3, 0.6, f"{R['config']['test_years']} held-out years in the true world, common random numbers, 95% CI bars. "
     f"Agent trained {R['config']['episodes']:,} simulated years in the calibrated simulator.", size=11, color=INK2)
stat(s, 8.2, 1.75, 4.5, f"−{cut_q_vs_leg:.0f}%", f"Q-learning cost vs. legacy rule ({k(ql['total_cost'])} vs {k(leg['total_cost'])}); "
     f"fill {100 * leg['fill_rate']:.0f}% → {100 * ql['fill_rate']:.0f}%", big_color=AQUA, h=1.45)
stat(s, 8.2, 3.35, 4.5, f"+{gap_q_vs_bs:.0f}%", f"still above a tuned base-stock rule ({k(bs['total_cost'])}) in a normal year: "
     "the coarse 126-state table is the limit", big_color=AMBER, h=1.45)
stat(s, 8.2, 4.95, 4.5, f"{gap_qS_vs_bsS:+.1f}%", f"vs. base-stock in the stress year: a statistical tie, with "
     f"{100 * qlS['supplierB_share']:.0f}% of volume moved to supplier B", big_color=SKY_T, h=1.45)
text(s, 8.2, 6.5, 4.5, 0.45, "Takeaway: tuned base-stock is the benchmark Week 7 must beat.", size=12.5, bold=True, color=NAVY)
notes(s, "To test the idea, I built a prototype. I generated two years of synthetic sales history, calibrated a simulator from "
      "it, and trained a tabular Q-learning agent that shares one Q-table across all six stores. Then I tested it on "
      f"{R['config']['test_years']} unseen years. "
      f"Compared with the legacy rule, it cuts annual cost by about {cut_q_vs_leg:.0f} percent and raises fill rate from "
      f"{100 * leg['fill_rate']:.0f} to {100 * ql['fill_rate']:.0f} percent. "
      f"But it doesn't yet beat a well-tuned base-stock policy. In a normal year it costs about {gap_q_vs_bs:.0f} percent more, "
      "because a 126-state table is too coarse. "
      "In the stress year, with a demand surge and a supplier disruption, it ties base-stock, and it learns on its own to shift "
      "volume to the reliable regional supplier. "
      "So tuned base-stock is the bar Week 7 has to clear.")

# ---------------------------------------------------------------- 6 challenges + ethics
s = prs.slides.add_slide(BLANK)
title(s, "Challenges & ethical considerations", "What can go wrong, and what the plan does about it", 6)
rows = [
    ("Unpredictable demand", "Shocks, promotions, viral items", "Trend features, stress-year training, safety-stock guardrail, human override"),
    ("Scaling to many stores", "Hundreds of stores × thousands of SKUs", "Shared policy (parameter sharing), SKU clustering, batched inference"),
    ("Data quality", f"Stockouts hide demand; no history for supplier B (prior {cal['supplierB_ontime_prior']:.0%})",
     "Demand uncensoring, data-quality checks, Bayesian priors, exploration only in sim"),
    ("Bias in ordering", "Cost-only reward favours high-volume stores", "Size-normalised state, extra weight on small-store stockouts, per-store fill floor"),
    ("Small suppliers", "Optimiser may drop slower or pricier local vendors", "Supplier-share floor, phased volume changes, supplier scorecards"),
    ("Fair allocation", "Scarce stock in a disruption goes to big stores", "Pro-rata DC rationing, report fill by store and region"),
    ("Transparency", "Planners won't trust a black box", "Explain each order: cover, trend, supplier risk; audit log, kill switch"),
]
y0 = 1.7
text(s, 0.6, y0, 2.7, 0.35, "Issue", size=12, bold=True, color=BLUE, font=HEAD)
text(s, 3.4, y0, 4.0, 0.35, "Risk", size=12, bold=True, color=BLUE, font=HEAD)
text(s, 7.5, y0, 5.2, 0.35, "Mitigation in the plan", size=12, bold=True, color=BLUE, font=HEAD)
for i, (a, b, c) in enumerate(rows):
    y = y0 + 0.42 + i * 0.64
    card(s, 0.5, y - 0.05, 12.3, 0.6, SKY if i < 3 else WARM)
    text(s, 0.65, y + 0.06, 2.7, 0.5, a, size=13, bold=True, color=NAVY if i < 3 else ORANGE, font=HEAD)
    text(s, 3.4, y + 0.06, 4.0, 0.5, b, size=11.5)
    text(s, 7.5, y + 0.06, 5.2, 0.5, c, size=11.5)
text(s, 0.6, 6.68, 12, 0.3, "Blue = technical challenges   ·   Orange = ethical considerations", size=10.5, color=INK2)
notes(s, "Now challenges and ethics. Unpredictable demand is handled with trend features, stress-year training, a "
      "safety-stock guardrail and planner overrides. Scaling comes from the shared policy and product clustering. "
      "Data quality is a real gap: stockouts hide demand, and there's no history for the regional supplier because the old "
      "rule never used it, so I'll use uncensoring and conservative priors. "
      "Ethically, a cost-only reward is biased toward big stores, because a lost sale at a rural store counts for fewer "
      "dollars, so rural customers would quietly get worse service. The reward weights small-store stockouts more, and "
      "there's a per-store fill-rate floor. To protect small local suppliers, there's a supplier-share floor and phased "
      "changes. Scarce stock is rationed pro-rata, and every order comes with an explanation, an audit log and a kill switch.")

# ---------------------------------------------------------------- 7 outcomes + week 7
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
bar(s, 0, 0, 13.333, 0.12, AMBER)
text(s, 0.6, 0.35, 12, 0.35, "EXPECTED IMPACT & NEXT STEP", size=12, bold=True, color=AMBER, font=HEAD)
text(s, 0.6, 0.68, 12.2, 0.9, "What success looks like, and what Week 7 will build", size=28, bold=True, color=WHITE, font=HEAD)
stat(s, 0.6, 1.75, 3.9, "≥ 97%", "fill rate in every store, rural included (legacy: "
     f"{100 * leg['worst_store_fill']:.0f}% worst store)", big_color=AQUA)
stat(s, 4.7, 1.75, 3.9, "≥ 5% / 10%", "lower cost than tuned base-stock in normal / stress years", big_color=AMBER)
stat(s, 8.8, 1.75, 3.9, "≥ 15%", "of volume kept with small regional suppliers, with no fill-rate loss", big_color=SKY_T)
card(s, 0.6, 3.5, 7.4, 2.9, NAVY2)
text(s, 0.85, 3.62, 7, 0.4, "Week 7 build plan", size=16, bold=True, color=AMBER, font=HEAD)
bullets(s, 0.85, 4.08, 7.0, 2.7, [
    "Gymnasium environment from this prototype (multi-SKU, lead-time pipeline, DC capacity)",
    "PPO (Stable-Baselines3) with residual action on top of base-stock",
    "Fairness: Lagrangian penalty for per-store fill floor + supplier-share floor",
    "Evaluate vs. legacy, tuned base-stock, Q-learning on 200 held-out years + stress tests",
    "Training logs, charts and an explainability report per order",
], size=13, color=WHITE, gap=5)
card(s, 8.2, 3.5, 4.5, 2.9, NAVY2)
text(s, 8.45, 3.62, 4.1, 0.4, "Project repository", size=16, bold=True, color=AMBER, font=HEAD)
text(s, 8.45, 4.08, 4.1, 1.0, REPO_URL, size=12, color=SKY_T)
bullets(s, 8.45, 4.75, 4.1, 1.8, [
    "inventory_rl_prototype.py",
    "outputs/results.json, charts/, Q-tables",
    "Week6_RL_Retail_Inventory_Plan_Report.docx",
], size=12, color=WHITE, gap=4)
notes(s, "Here's what success looks like. Every store, rural ones included, should reach at least a 97 percent fill rate. "
      "The RL policy should cost at least 5 percent less than tuned base-stock in a normal year and 10 percent less in a "
      "stress year. At least 15 percent of volume should stay with small regional suppliers. "
      "In Week 7 I'll turn the prototype into a full Gymnasium environment and train PPO to learn corrections on top of "
      "base-stock instead of starting from scratch. Fairness becomes a formal constraint, and I'll test on 200 held-out years "
      "plus stress tests. "
      "The code, results and full report are in the repository linked here. Thank you for watching.")

prs.save(os.path.join(HERE, "Week6_RL_Retail_Inventory_Plan.pptx"))

# ---------------------------------------------------------------- notes exports
TITLES = ["Title & problem hook", "The business problem", "RL model design", "Training & adaptation plan",
          "Prototype evidence", "Challenges & ethical considerations", "Expected impact & Week 7"]
json.dump([dict(slide=i + 1, title=t, notes=n) for i, (t, n) in enumerate(zip(TITLES, NOTES))],
          open(os.path.join(HERE, "speaker_notes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
with open(os.path.join(HERE, "speaking_notes.txt"), "w", encoding="utf-8") as f:
    for i, (t, n) in enumerate(zip(TITLES, NOTES)):
        f.write(f"SLIDE {i + 1}: {t}\n{n}\n\n")
words = [len(n.split()) for n in NOTES]
total = sum(words)
with open(os.path.join(HERE, "video_script.md"), "w", encoding="utf-8") as f:
    f.write("# Week 6 video script: RL plan for retail inventory management\n\n")
    f.write(f"Target length 5–7 minutes. {total} words; at a relaxed 140 words per minute that is about "
            f"{total / 140:.1f} minutes, plus pauses. The words match the speaker notes in the PowerPoint.\n\n")
    f.write("**Recording tips:** use PowerPoint's *Slide Show → Record* so slides and voice stay in sync. On slide 5, "
            "point at the bars as you mention them, and on slide 6 pause briefly between technical and ethical items.\n\n")
    t_acc = 0.0
    for i, (t, n, w) in enumerate(zip(TITLES, NOTES, words)):
        dur = w / 140 * 60 + 5
        f.write(f"## Slide {i + 1}: {t}  ({int(t_acc // 60)}:{int(t_acc % 60):02d} – "
                f"{int((t_acc + dur) // 60)}:{int((t_acc + dur) % 60):02d})\n\n{n}\n\n")
        t_acc += dur
print("deck + notes written;", total, "words, ~%.1f min" % (total / 140))
