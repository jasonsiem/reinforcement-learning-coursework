"""Builds Week7_RL_Inventory_PPO_Implementation.pptx (7 slides + speaker notes) from outputs/results.json.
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
REPO_URL = os.environ.get("REPO_URL", "https://github.com/<your-username>/week7-rl-retail-inventory-ppo")
FILE = "Week7_RL_Inventory_PPO_Implementation.pptx"

NAVY = RGBColor(0x13, 0x23, 0x3F)
NAVY2 = RGBColor(0x1E, 0x35, 0x5C)
ICE = RGBColor(0xEE, 0xF3, 0xF9)
ICE_T = RGBColor(0xBF, 0xD3, 0xEA)
TEAL = RGBColor(0x00, 0xB8, 0x94)
TEAL_D = RGBColor(0x00, 0x7A, 0x62)
MINT = RGBColor(0xE3, 0xF6, 0xF1)
AMBER = RGBColor(0xF2, 0xA6, 0x00)
WARM = RGBColor(0xFD, 0xEF, 0xE7)
CORAL = RGBColor(0xC2, 0x41, 0x0C)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
INK = RGBColor(0x1B, 0x1B, 0x1B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
GRAY = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Segoe UI Semibold", "Segoe UI"

N = {r["policy"]: r for r in R["test_normal"]}
S = {r["policy"]: r for r in R["test_stress"]}
LEG, BS, B15, V1, V2C, V2, V3 = ("Legacy min/max", "Tuned base-stock", "Base-stock + 15% B",
                                 "PPO v1 (assignment defaults)", "PPO v2 cost-only", "PPO v2 + fairness", "PPO v3 final")
k = lambda v: f"${v / 1000:,.1f}k"  # noqa: E731
pc = lambda v: f"{100 * v:.1f}%"  # noqa: E731
cut = lambda a, b: 100 * (1 - a / b)  # noqa: E731
P = R["paired_vs_base_stock"]
d_norm = P["test_normal"][V3]
cut_n_bs = cut(N[V3]["total_cost"], N[BS]["total_cost"])
cut_s_bs = cut(S[V3]["total_cost"], S[BS]["total_cost"])
cut_n_leg = cut(N[V3]["total_cost"], N[LEG]["total_cost"])
cut_n_b15 = cut(N[V3]["total_cost"], N[B15]["total_cost"])
v1_vs_v3_stress = 100 * (S[V1]["total_cost"] / S[V3]["total_cost"] - 1)
v1_vs_v3_norm = cut(N[V1]["total_cost"], N[V3]["total_cost"])
cal = R["calibration"]
hp3 = R["models"][V3]["hyperparameters"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
NOTES, TITLES = [], []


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


def card(slide, x, y, w, h, fill=ICE, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    return s


def chevron(slide, x, y, w, h, label, fill, color=WHITE, size=12):
    s = slide.shapes.add_shape(MSO_SHAPE.CHEVRON if x > 0.7 else MSO_SHAPE.PENTAGON, Inches(x), Inches(y),
                               Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = Inches(0.28)
    tf.margin_right = Inches(0.12)
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.name, r.font.color.rgb, r.font.bold = Pt(size), BODY, color, False
    return s


def stat(slide, x, y, w, big, small, big_color=AMBER, small_color=ICE_T, fill=NAVY2, h=1.55):
    card(slide, x, y, w, h, fill)
    text(slide, x + 0.22, y + 0.12, w - 0.44, 0.75, big, size=32, bold=True, color=big_color, font=HEAD)
    text(slide, x + 0.22, y + 0.86, w - 0.44, h - 0.9, small, size=12, color=small_color)


def title(slide, kicker, headline, n):
    text(slide, 0.6, 0.38, 12, 0.35, kicker.upper(), size=12, bold=True, color=TEAL_D, font=HEAD)
    text(slide, 0.6, 0.7, 12.2, 0.9, headline, size=28, bold=True, color=NAVY, font=HEAD)
    text(slide, 0.6, 7.05, 10, 0.3, "Week 7  |  Implementing and evaluating a PPO inventory agent on AWS SageMaker",
         size=10, color=INK2)
    text(slide, 12.2, 7.05, 0.6, 0.3, str(n), size=10, color=INK2, align=PP_ALIGN.RIGHT)


def pic(slide, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(os.path.join(CH, name), Inches(x), Inches(y), **kw)


def table(slide, x, y, w, rows, col_w, size=12, header_fill=NAVY, hi_row=None, row_h=0.34):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    style = tblPr.find(qn("a:tableStyleId"))
    if style is None:
        style = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(style)
    style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (MINT if i == hi_row else (WHITE if i % 2 else GRAY))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = HEAD if (i == 0 or i == hi_row) else BODY
            r.font.color.rgb = WHITE if i == 0 else INK
            r.font.bold = False
    return shp


def notes(slide, t, ttl):
    slide.notes_slide.notes_text_frame.text = t
    NOTES.append(t)
    TITLES.append(ttl)


# ============================================================ 1. title
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.7, 0.6, 12, 0.4, "WEEK 7  |  IMPLEMENT AND EVALUATE AN RL SOLUTION", size=13, bold=True, color=TEAL, font=HEAD)
text(s, 0.7, 1.05, 11.8, 1.6, "A PPO inventory agent for a six-store chain: trained on SageMaker, "
     "tested on 200 unseen years", size=36, bold=True, color=WHITE, font=HEAD)
text(s, 0.7, 2.75, 11.6, 0.9, "Continues the Week 6 plan. One PPO policy shared by all stores sets each store's weekly "
     "order-up-to level and splits the order between a cheap national supplier and a reliable regional one, "
     "with fairness floors for small stores and the small supplier.", size=16, color=ICE_T)
w, gap, x0 = 2.85, 0.2, 0.7
stat(s, x0, 4.05, w, f"−{cut_s_bs:.0f}%", f"stress-year cost vs tuned base-stock ({k(S[BS]['total_cost'])} → "
     f"{k(S[V3]['total_cost'])})", big_color=TEAL)
stat(s, x0 + (w + gap), 4.05, w, f"−{cut_n_bs:.1f}%", f"normal-year cost vs tuned base-stock, and "
     f"{pc(N[V3]['supplierB_share'])} of volume to supplier B")
stat(s, x0 + 2 * (w + gap), 4.05, w, pc(N[V3]["worst_store_fill"]), "worst store's fill rate (floor 97%; "
     f"rural stores included). Base-stock: {pc(N[BS]['worst_store_fill'])}")
stat(s, x0 + 3 * (w + gap), 4.05, w, f"−{cut_n_leg:.0f}%", f"cost vs today's min/max rule "
     f"({k(N[LEG]['total_cost'])} → {k(N[V3]['total_cost'])} a year)")
text(s, 0.7, 6.0, 12, 0.8, [[("Business problem: ", {"bold": True, "color": WHITE}),
                             ("weekly reorder quantity + supplier choice for 6 stores (35-220 units/week each), seasonal "
                              "demand with shocks, lost sales at $20/unit, 2-week national vs 1-week regional supplier.",
                              {"color": ICE_T})]], size=14)
notes(s, ("Hi, this is my Week 7 project. In Week 6 I planned a reinforcement learning system for retail inventory; "
      "this week I built it, trained it on AWS SageMaker, and tested it. Quick recap: a six-store chain reorders every "
      "week. Each store decides how much to order, and whether to buy from a cheap national supplier that takes two weeks "
      "and is late twelve percent of the time, or a faster, more reliable regional supplier that costs sixty cents more "
      "per unit. A lost sale costs about twenty dollars. Here are the headline results, on two hundred years of demand the agent never saw. "
      f"Against a well-tuned base-stock rule, my final agent is {cut_n_bs:.0f} percent cheaper in a normal year and "
      f"{cut_s_bs:.0f} percent cheaper in a stress year. Every store stays above ninety-nine percent fill, and against "
      f"the chain's current rule, cost drops {cut_n_leg:.0f} percent."), "Title and headline results")

# ============================================================ 2. model
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "The model", "PPO learns a correction on top of a tuned base-stock rule", 2)
cards = [
    ("State  (17 per store)", "Weeks of cover on hand and on order, pipeline from A and B, sales trend vs forecast, "
     "recent stockouts, supplier lateness, DC rationing, season now / ahead, week, store size, small-store flag, "
     "running fill vs the 97% floor."),
    ("Action  (2 per store, continuous)", "δ = 0.5·a₀ ∈ [−0.5, 0.5] scales the base-stock target: order up to "
     "5.25 weeks × (1 + δ) × forecast. b = clip(a₁, 0, 1) is the share sent to supplier B. a = (0, 0) is exactly "
     "base-stock."),
    ("Reward", "−(holding + lost sales + ordering + overflow + B premium). The fairness version adds up to 2× weight "
     "on small-store stockouts and Lagrange terms for ≥ 97% fill at every store and ≥ 15% volume to supplier B."),
]
y = 1.75
for hd, body in cards:
    card(s, 0.6, y, 6.3, 1.55, ICE)
    text(s, 0.85, y + 0.13, 5.9, 0.35, hd, size=15, bold=True, color=NAVY, font=HEAD)
    text(s, 0.85, y + 0.5, 5.9, 1.0, body, size=12.5, color=INK)
    y += 1.72
# right: architecture flow
X = 7.35
text(s, X, 1.75, 5.4, 0.35, "Algorithm: PPO with Lagrangian constraints (PyTorch)", size=15, bold=True, color=NAVY,
     font=HEAD)
flow = [("Gymnasium env, vectorised: 64 simulated years × 6 stores per batch", GRAY, INK),
        ("Shared actor-critic: 17 → 64 → 64 → (μ_δ, μ_b) and V(s); last layer ≈ 0, so it starts as base-stock",
         NAVY, WHITE),
        ("PPO update: clip 0.2, GAE λ 0.95, 8 epochs, minibatch 4,096", TEAL_D, WHITE),
        ("Dual ascent: λ rises while a floor is violated, falls to 0 when met", ICE, INK)]
yy = 2.25
for i, (t_, f_, c_) in enumerate(flow):
    card(s, X, yy, 5.4, 0.78, f_)
    text(s, X + 0.2, yy + 0.06, 5.0, 0.68, t_, size=12.5, color=c_, anchor=MSO_ANCHOR.MIDDLE)
    if i < len(flow) - 1:
        a = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(X + 2.55), Inches(yy + 0.8), Inches(0.3), Inches(0.2))
        a.fill.solid()
        a.fill.fore_color.rgb = ICE_T
        a.line.fill.background()
    yy += 1.0
text(s, X, 6.15, 5.4, 0.7, "Why a residual? Week 6's tabular Q-learner could not beat tuned base-stock. Starting from "
     "base-stock means the agent only has to learn when to deviate.", size=12, color=INK2)
notes(s, ("Here's the model. I wrote a Gymnasium environment, vectorised so one batch simulates sixty-four years for all six "
      "stores. Each store sees seventeen features, including weeks of cover, the pipeline from each supplier, the sales "
      "trend, how late each supplier has been, the season, its size, and how close it is to the fill floor. In Week 6 a "
      "tabular Q-learner couldn't beat a tuned base-stock rule, so this agent learns a residual: a correction of up to "
      "fifty percent on the base-stock target, plus the share of the order to send to the regional supplier. An action "
      "of zero is exactly base-stock, so training starts from the benchmark. The reward is negative total cost. The fair "
      "version doubles the weight of rural stockouts and adds two constraints, ninety-seven percent fill at every store "
      "and fifteen percent of volume to the small supplier, enforced by Lagrange multipliers. The algorithm is PPO in "
      "PyTorch, with one network shared by all stores."), "RL model: environment, algorithm, reward")

# ============================================================ 3. training
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Training on SageMaker", "Three training rounds, each fixing the last one's weakness", 3)
steps = ["S3: POS history + sim params", "PyTorch training job", "CloudWatch metrics", "model.tar.gz", "Endpoint"]
cw = 2.5
for i, st in enumerate(steps):
    chevron(s, 0.6 + i * (cw - 0.08), 1.65, cw, 0.55, st, [NAVY, NAVY2, TEAL_D, NAVY2, NAVY][i], size=11.5)
rows = [["", "v1 (brief)", "v2", "v3 (final)"],
        ["learning rate", "0.01", "0.0003", f"{hp3['learning_rate']:g}"],
        ["gamma γ", "0.95", "0.99", f"{hp3['gamma']:g}"],
        ["exploration std (ε)", "1.0", "0.3", f"{hp3['epsilon']:g}"],
        ["domain randomisation", "off", "on", "on"],
        ["fairness + Lagrange", "off", "on", "on"],
        ["iterations × 64 years", "300", "300", f"{hp3['iterations']}"]]
table(s, 0.6, 2.5, 5.9, rows, [2.3, 1.2, 1.2, 1.2], size=12, hi_row=None, row_h=0.36)
text(s, 0.6, 5.12, 5.9, 0.35, "Key challenges", size=15, bold=True, color=NAVY, font=HEAD)
bullets(s, 0.6, 5.5, 5.9, 1.55, [
    [("Censored demand: ", {"bold": True}), (f"stockouts hide sales; {cal['stockout_weeks_dropped']} of "
                                            f"{cal['store_weeks']} store-weeks dropped before calibrating.", {})],
    [("Constraint hidden by noise: ", {"bold": True}), ("λ_B updated from sampled actions said “met” while the deployed "
                                                       "policy sent only ~7% to B. Fixed by a deterministic check.", {})],
    [("lr 0.01: ", {"bold": True}), ("large, jumpy updates (KL ≈ 0.01-0.02) and a policy tuned to one world.", {})]],
    size=12, gap=3)
pic(s, "reward_history.png", 6.85, 2.45, w=5.9)
text(s, 6.85, 5.62, 5.9, 1.3, "Reward over time in the calibrated simulator. v1 earns more reward because it is "
     "cost-only and trains on one easy world. v2/v3 rewards include fairness penalties and randomised, harder worlds, "
     "so they are not directly comparable: the held-out test on the next slide is.", size=12, color=INK2)
notes(s, ("Now training. I generate two years of sales history and calibrate the simulator from it. Stockout weeks are "
      "dropped, because a stockout hides true demand. That data goes to S3. Each SageMaker training job runs my PyTorch "
      "script and logs metrics to CloudWatch, and the model is saved back to S3. Training took three rounds. Version "
      "one used the assignment's example settings: learning rate 0.01, gamma 0.95, and exploration 1.0. Version two "
      "lowered the learning rate, raised gamma, and added domain randomisation and the fairness constraints. Version "
      "three raised the learning rate to 0.003 and trained longer. The biggest challenge was a hidden constraint "
      "violation. Training said the supplier floor was met, but only because exploration noise inflated the share. The "
      "deployed policy sent about seven percent, and a deterministic check fixed that. All the reward curves rise and level off."), "Training process, hyperparameters and challenges")

# ============================================================ 4. evaluation
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Evaluation", "Beats all three baselines on unseen years, most under stress", 4)
pic(s, "cost_comparison.png", 0.5, 1.6, w=7.6)
rows = [["Policy", "Cost / yr", "Stress", "Fill", "Worst store", "Supplier B"]]
for p_ in (LEG, BS, B15, V1, V3):
    rows.append([p_.replace(" (assignment defaults)", " (brief)").replace("Legacy min/max", "Legacy min/max (today)"),
                 k(N[p_]["total_cost"]), k(S[p_]["total_cost"]), pc(N[p_]["fill_rate"]),
                 pc(N[p_]["worst_store_fill"]), f"{100 * N[p_]['supplierB_share']:.0f}%"])
table(s, 0.6, 5.05, 7.4, rows, [2.4, 1.0, 1.0, 0.9, 1.15, 0.95], size=11.5, hi_row=5, row_h=0.31)
X = 8.45
text(s, X, 1.65, 4.3, 0.35, "Metrics", size=15, bold=True, color=NAVY, font=HEAD)
bullets(s, X, 2.05, 4.3, 2.2, [
    "Annual cost (holding + lost sales + ordering + overflow + B premium), with 95% CI",
    "Fill rate: chain-wide, worst store, and the 97% floor",
    "Supplier-B share of volume (15% floor)",
    "Paired test: same 200 years for every policy"], size=12.5, gap=4)
card(s, X, 4.35, 4.3, 2.3, MINT)
text(s, X + 0.22, 4.47, 3.9, 2.1, [
    [("vs tuned base-stock", {"bold": True, "color": TEAL_D, "font": HEAD})],
    [(f"Normal: −${-d_norm['mean']:,.0f} ± {d_norm['ci95']:,.0f} a year (−{cut_n_bs:.1f}%)", {})],
    [(f"Stress: {k(S[BS]['total_cost'])} → {k(S[V3]['total_cost'])} (−{cut_s_bs:.0f}%); fill "
      f"{pc(S[BS]['fill_rate'])} → {pc(S[V3]['fill_rate'])}", {})],
    [("vs base-stock forced to 15% B", {"bold": True, "color": TEAL_D, "font": HEAD})],
    [(f"−{cut_n_b15:.0f}% in a normal year: same fairness goal, far cheaper", {})]], size=12.5, space_after=4)
notes(s, ("For evaluation I tested in the true world, which the agent never saw: two hundred normal years and two hundred "
      "stress years, the same years for every policy. I measured annual cost, fill rate for the chain and the worst "
      f"store, and the share of volume sent to the small supplier. In a normal year the agent costs {k(N[V3]['total_cost'])}, "
      f"against {k(N[BS]['total_cost'])} for base-stock and {k(N[LEG]['total_cost'])} for today's rule, and it sends "
      f"{100 * N[V3]['supplierB_share']:.0f} percent of volume to the small supplier. Base-stock forced to do that costs "
      f"{k(N[B15]['total_cost'])}. The stress year is where it pays off. Base-stock's cost triples to "
      f"{k(S[BS]['total_cost'])} and fill drops to {pc(S[BS]['fill_rate'])[:-3]} percent. The agent holds at "
      f"{k(S[V3]['total_cost'])} with {pc(S[V3]['fill_rate'])[:-3]} percent fill."), "Evaluation and metrics")

# ============================================================ 5. strengths / weaknesses
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Strengths and weaknesses", "It reacts to disruption like a planner would; it isn't perfect yet", 5)
pic(s, "stress_behaviour.png", 0.5, 1.6, w=6.6)
card(s, 7.45, 1.65, 5.3, 2.05, MINT)
text(s, 7.7, 1.77, 4.9, 0.35, "Strengths", size=15, bold=True, color=TEAL_D, font=HEAD)
bullets(s, 7.7, 2.17, 4.9, 1.5, [
    "Raises cover as the surge starts and sends up to 40% of each order to supplier B while A is late. Nobody programmed this",
    f"Fair: every store ≥ {pc(N[V3]['worst_store_fill'])} fill; lost sales {N[BS]['lost_sales_units']:.0f} → "
    f"{N[V3]['lost_sales_units']:.0f} units/yr",
    "Stable: robust training gives tight CIs and no collapse"], size=12, gap=3)
card(s, 7.45, 3.9, 5.3, 2.95, WARM)
text(s, 7.7, 4.02, 4.9, 0.35, "Weaknesses", size=15, bold=True, color=CORAL, font=HEAD)
bullets(s, 7.7, 4.42, 4.9, 2.4, [
    f"Normal-year gain is small (−{cut_n_bs:.1f}%); it wins in only {100 * d_norm['share_years_better']:.0f}% of "
    "single years",
    f"Supplier-B share is {pc(N[V3]['supplierB_share'])} in the true world: just under the 15% floor it met in "
    "the simulator (calibration gap)",
    f"Holds {N[V3]['avg_inventory_units'] / N[BS]['avg_inventory_units'] * 100 - 100:.0f}% more stock than base-stock",
    f"v1 is {v1_vs_v3_norm:.0f}% cheaper in calm years but {v1_vs_v3_stress:.0f}% dearer under stress: the "
    "robustness has a price"], size=12.5, gap=4)
text(s, 0.6, 6.45, 6.5, 0.5, "Shaded: demand +60% (weeks 19-30), supplier A only 40% on time (weeks 21-32). "
     "Base-stock's target never moves.", size=11, color=INK2)
notes(s, ("What did it learn? In the stress year, base-stock keeps the same target all year. The agent raises its target as "
      "the surge starts. When the national supplier runs late, it moves up to forty percent of its orders to the regional "
      "one, then drops back. I never programmed that. Lost sales also fall by about three quarters. There are weaknesses too. "
      "The normal-year gain is small, and it wins in only about half of individual years. In the true world the "
      f"supplier-B share is {100 * N[V3]['supplierB_share']:.0f} percent, just under the floor it met in the simulator, "
      "because the simulator's regional-supplier numbers came from a prior, not from data. It also holds more stock. "
      f"And version one is cheaper in calm years but {v1_vs_v3_stress:.0f} percent more expensive under stress. "
      "So robustness has a price."), "Strengths and weaknesses")

# ============================================================ 6. improvements + scaling
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Next steps", "Improve the agent, adapt it to other industries, and scale it up", 6)
cols = [
    ("Improvements", TEAL_D, MINT, [
        "Target 16% B in training: a safety margin for the calibration gap",
        "Curriculum: calm worlds first, then randomise. Get v1's calm-year efficiency and v3's robustness",
        "SageMaker HPO over lr, γ, exploration (cell ready in the notebook)",
        "Real POS data; learn supplier B's reliability in shadow mode",
        "LSTM or forecast features so it sees shocks earlier"]),
    ("Adapt to other contexts", NAVY, ICE, [
        "Hospital supplies and blood banks: same order-up-to + dual-supplier shape; fill floor → service-level floor",
        "Restaurants / grocery: add spoilage (perishables) to the reward",
        "Spare parts, e-commerce fulfilment: DC rationing → warehouse capacity",
        "Dynamic pricing (Week 4): add price as a 3rd action"]),
    ("Scale up", NAVY2, GRAY, [
        "Shared policy scales to N stores × M products; no new network per store",
        "Vectorised sim: ~8M store-week decisions in 6 min on a CPU; use multi-instance or GPU for 1,000s of SKUs",
        "Multi-echelon (DC + stores) as hierarchical / multi-agent RL",
        "Batch transform for weekly orders; monitor drift; retrain monthly"]),
]
x = 0.6
for hd, col, fill, items in cols:
    card(s, x, 1.65, 3.95, 4.6, fill)
    text(s, x + 0.25, 1.8, 3.5, 0.4, hd, size=16, bold=True, color=col, font=HEAD)
    bullets(s, x + 0.25, 2.35, 3.5, 4.4, items, size=14, gap=9)
    x += 4.15
notes(s, ("Here's what I'd improve next. First, train to a sixteen percent target, so the fifteen percent floor still holds in "
      "the real world. Second, use a curriculum, calm worlds first and then randomisation, to combine version one's efficiency "
      "with version three's robustness. Third, run a SageMaker tuning job; the cell is in the notebook. And with real "
      "data, the regional supplier's reliability can be learned in shadow mode instead of assumed. The design also "
      "transfers to other industries. Hospital supplies and blood banks have the same shape: an order-up-to decision, a slow cheap "
      "supplier and a fast expensive one, and a service-level floor. Grocery needs a spoilage term, and my Week 4 "
      "pricing model could become a third action. To scale, one shared policy covers any number of stores and products. "
      "For thousands of products I'd use multi-instance training and a multi-agent setup for distribution centres plus stores."), "Improvements, adaptation and scaling")

# ============================================================ 7. close
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.7, 0.55, 12, 0.4, "SUMMARY AND RESOURCES", size=13, bold=True, color=TEAL, font=HEAD)
text(s, 0.7, 0.95, 7.3, 1.4, "PPO learned when to deviate from a good rule, and that is worth most when things go wrong",
     size=28, bold=True, color=WHITE, font=HEAD)
bullets(s, 0.7, 2.6, 7.2, 2.0, [
    f"Built: Gymnasium env, PPO-Lagrangian agent, 4 SageMaker training jobs, a real-time endpoint",
    f"Result: −{cut_n_bs:.1f}% cost (normal) and −{cut_s_bs:.0f}% (stress) vs tuned base-stock, every store ≥ 97% fill",
    "Lesson: check constraints on the policy you deploy, not on the noisy training samples"],
    size=14, color=ICE_T, gap=6)
card(s, 0.7, 4.7, 7.2, 1.35, NAVY2)
text(s, 0.95, 4.85, 6.8, 1.15, [
    [("Your feedback is welcome. ", {"bold": True, "color": AMBER, "font": HEAD}),
     ("Would you trust an agent that holds more stock in return for resilience? Which constraint would you add for "
      "your industry? Leave a comment or question.", {"color": WHITE})]], size=14)
card(s, 8.3, 0.6, 4.4, 5.45, NAVY2)
text(s, 8.55, 0.75, 4.0, 0.35, "Model and datasets", size=15, bold=True, color=AMBER, font=HEAD)
text(s, 8.55, 1.12, 4.0, 1.3, [
    [(REPO_URL, {"color": WHITE, "size": 11})],
    [("data/pos_history.csv · supplier_deliveries.csv · sim_params.json", {"color": ICE_T, "size": 11})],
    [("outputs/models/ppo_v3/model.pt · sagemaker_rl_inventory.ipynb", {"color": ICE_T, "size": 11})]], space_after=3)
text(s, 8.55, 2.55, 4.0, 0.35, "References (APA)", size=15, bold=True, color=AMBER, font=HEAD)
refs = [
    "Altman, E. (1999). Constrained Markov decision processes. Chapman & Hall/CRC.",
    "Amazon Web Services. (2024). Use reinforcement learning with Amazon SageMaker AI. AWS Documentation.",
    "Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve "
    "inventory management? MSOM, 24(3), 1349–1368.",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. "
    "arXiv:1707.06347.",
    "Stooke, A., Achiam, J., & Abbeel, P. (2020). Responsive safety in RL by PID Lagrangian methods. ICML.",
    "Tobin, J., et al. (2017). Domain randomization for transferring deep neural networks from simulation to the real "
    "world. IROS.",
]
text(s, 8.55, 2.95, 4.0, 3.8, [[(r_, {})] for r_ in refs], size=10, color=ICE_T, space_after=4)
notes(s, ("To wrap up: I built a custom environment and a PPO agent with fairness constraints, trained it in four "
      "SageMaker jobs, and deployed it as an endpoint that returns each store's order. Learning a correction on top of "
      f"a good rule beat that rule, especially when things went wrong: {cut_s_bs:.0f} percent cheaper under stress. "
      "My biggest lesson is to check constraints on the policy you deploy, not on noisy training samples. The code, "
      "datasets and model are at the link on this slide. I'd love your feedback. Would you trust an agent that holds "
      "more stock in exchange for resilience? What constraint would you add for your industry? Please leave a comment "
      "or a question. Thanks for watching."), "Summary, links and call to action")

prs.save(os.path.join(HERE, FILE))

# ---------------------------------------------------------------- notes exports
json.dump([dict(slide=i + 1, title=t, notes=n) for i, (t, n) in enumerate(zip(TITLES, NOTES))],
          open(os.path.join(HERE, "speaker_notes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
with open(os.path.join(HERE, "speaking_notes.txt"), "w", encoding="utf-8") as f:
    for i, (t, n) in enumerate(zip(TITLES, NOTES)):
        f.write(f"Slide {i + 1}: {t}\n{n}\n\n")
words = [len(n.split()) for n in NOTES]
total = sum(words)
with open(os.path.join(HERE, "video_script.md"), "w", encoding="utf-8") as f:
    f.write("# Week 7 video script: implementing and evaluating the PPO inventory agent\n\n")
    f.write(f"Target length 5–7 minutes. {total} words; at a relaxed 140 words per minute that is about "
            f"{total / 140:.1f} minutes, plus pauses. The words match the speaker notes in the PowerPoint.\n\n")
    f.write("**Recording tips:** use PowerPoint's *Slide Show → Record* so slides and voice stay in sync. On slide 4, "
            "point at the stress-year bars. On slide 5, trace the green line through the shaded weeks. Optionally, "
            "show the SageMaker console (training jobs, CloudWatch metrics, the endpoint) for 20–30 seconds after "
            "slide 3.\n\n")
    t0 = 0.0
    for i, (t, n, w_) in enumerate(zip(TITLES, NOTES, words)):
        t1 = t0 + w_ / 140 * 60
        f.write(f"## Slide {i + 1}: {t}  ({int(t0 // 60)}:{int(t0 % 60):02d} – {int(t1 // 60)}:{int(t1 % 60):02d})\n\n{n}\n\n")
        t0 = t1
print("deck + notes written;", total, "words, ~%.1f min" % (total / 140), [w_ for w_ in words])
