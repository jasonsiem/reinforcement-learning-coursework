"""Builds Week4_RL_Dynamic_Pricing_SageMaker.pptx (7 slides + speaker notes) from outputs/.
Run after run_local.py and make_charts.py.  Edit ENDPOINT_URL / S3_URI once you have deployed."""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")
R = json.load(open(os.path.join(OUT, "results.json")))
P = json.load(open(os.path.join(HERE, "data", "processed", "demand_params.json")))
NOTES = json.load(open(os.path.join(HERE, "speaker_notes.json")))

# ---- fill these in after running the SageMaker notebook -------------------------------
ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "https://<region>.console.aws.amazon.com/sagemaker/home?region=<region>#/endpoints/rl-pricing-endpoint")
S3_URI = os.environ.get("S3_URI", "s3://my-rl-bucket-<account>-<region>/rl-dynamic-pricing/")
REPO_NOTE = "Code, notebook, logs: week4-rl-sagemaker-dynamic-pricing.zip (submitted with this deck)"

# Palette: deep evergreen (Christmas retail) + warm cranberry accent
GREEN = RGBColor(0x12, 0x3B, 0x2E)
GREEN2 = RGBColor(0x1F, 0x5C, 0x47)
MINT = RGBColor(0xE6, 0xF0, 0xEB)
CRAN = RGBColor(0xC8, 0x3E, 0x3E)
GOLD = RGBColor(0xE8, 0xB7, 0x4A)
BLUE_D = RGBColor(0x2A, 0x78, 0xD6)
INK = RGBColor(0x1B, 0x1B, 0x1B)
INK2 = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

S = {s["policy"]: s for s in R["summary"]}
dep = S[R["deployed_model"]["policy"]]
lst = S["List price (fixed)"]
rule = S["Markdown rule"]
dp = S["DP benchmark (knows true demand)"]
v1 = S["Q-learning v1 (assignment defaults)"]
v2 = S["Q-learning v2 (tuned)"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=6):
    """runs: str, or list of paragraphs; each paragraph str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.0)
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
            r.font.italic = o.get("italic", False)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=15, color=INK, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    from pptx.oxml.ns import qn
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.22))))
        pPr.set("indent", str(-int(Inches(0.22))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
        segs = it if isinstance(it, list) else [(it, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.name = BODY
            r.font.color.rgb = o.get("color", color)
    return tb


def card(slide, x, y, w, h, fill=MINT, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def stat(slide, x, y, w, big, small, big_color=GREEN, small_color=INK2, fill=MINT, h=1.55):
    card(slide, x, y, w, h, fill)
    text(slide, x + 0.25, y + 0.15, w - 0.5, 0.8, big, size=36, bold=True, color=big_color, font=HEAD)
    text(slide, x + 0.25, y + 0.92, w - 0.5, h - 0.95, small, size=13, color=small_color)


def title(slide, t, sub=None, color=GREEN):
    text(slide, 0.6, 0.38, 12.1, 0.8, t, size=32, bold=True, color=color, font=HEAD, name="Title")
    if sub:
        text(slide, 0.6, 1.12, 12.1, 0.45, sub, size=15, color=INK2, name="Subtitle")


def pic(slide, name, x, y, w=None, h=None, alt=""):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    p = slide.shapes.add_picture(os.path.join(CH, name), Inches(x), Inches(y), **kw)
    p.name = alt or name
    p._element.nvPicPr.cNvPr.set("descr", alt or name)
    return p


def footer(slide, n, dark=False):
    text(slide, 0.6, 7.02, 9, 0.3, "Week 4  |  Deploying and optimizing an RL pricing model on Amazon SageMaker",
         size=10, color=(MINT if dark else INK2))
    text(slide, 12.2, 7.02, 0.55, 0.3, str(n), size=10, color=(MINT if dark else INK2), align=PP_ALIGN.RIGHT)


def notes(slide, key):
    slide.notes_slide.notes_text_frame.text = NOTES[key]


gbp = lambda v: f"£{v:,.0f}"  # noqa: E731

# ============================== 1. Title / problem ===============================
s = prs.slides.add_slide(BLANK)
bg(s, GREEN)
text(s, 0.6, 0.55, 8.5, 0.4, "WEEK 4 ASSIGNMENT  |  REINFORCEMENT LEARNING ON AMAZON SAGEMAKER", size=13, color=GOLD, bold=True)
text(s, 0.6, 1.05, 8.6, 1.9, "Pricing a Christmas best-seller with Q-learning", size=44, bold=True, color=WHITE, font=HEAD)
text(s, 0.6, 3.0, 8.0, 1.6,
     [f"An online gift retailer buys its season's stock once. For 13 weeks it can re-price "
      f"“{P['product']['description'].title()}” every Monday. Price too high and stock is left in January. "
      "Price too low and the November peak sells out at a discount."],
     size=17, color=MINT)
stat(s, 0.6, 4.75, 2.65, f"{dep['vs_list_pct']:+.1f}%", "revenue per season vs. the fixed list price", fill=GREEN2, big_color=GOLD, small_color=MINT)
stat(s, 3.45, 4.75, 2.65, f"{dep['pct_of_dp']:.0f}%", "of the best achievable (DP benchmark)", fill=GREEN2, big_color=GOLD, small_color=MINT)
stat(s, 6.3, 4.75, 2.65, f"{100 * dep['sell_through']:.0f}%", f"sell-through, vs. {100 * lst['sell_through']:.0f}% at list price", fill=GREEN2, big_color=GOLD, small_color=MINT)
card(s, 9.55, 0.55, 3.2, 5.75, fill=GREEN2)
text(s, 9.8, 0.75, 2.8, 0.4, "Why reinforcement learning?", size=16, bold=True, color=GOLD)
bullets(s, 9.8, 1.25, 2.8, 5.0, [
    "Each week's price changes the stock left for every later week, so decisions are sequential",
    "Demand is uncertain, so the policy has to react to what actually sells",
    "The trade-off is margin now vs. stock risk later, which is exactly what a reward maximizes",
    "No labelled “correct price” exists for supervised learning to copy",
], size=14, color=WHITE)
footer(s, 1, dark=True)
notes(s, "s1")

# ============================== 2. Data + MDP ===============================
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Real transactions calibrate the pricing simulator",
      f"UCI Online Retail: {P['data_summary']['raw_lines']:,} order lines from a UK online gift retailer (Dec 2010 – Dec 2011)")
pic(s, "data_demand.png", 0.6, 1.75, w=6.6, alt="Weekly units sold and fitted demand curve, Sept to Dec 2011")
text(s, 0.6, 5.45, 6.6, 1.4, [
    [("Cleaning: ", {"bold": True}), (f"cancellations, returns, non-UK and non-product lines removed "
     f"({P['data_summary']['clean_uk_lines']:,} lines kept). Item 22086: {P['data_summary']['product_units']:,} units, "
     f"list price £{P['list_price']:.2f}.", {})],
    [("Fitted: ", {"bold": True}), (f"weekly seasonality, price elasticity {P['elasticity']:.2f} (week fixed effects), "
     f"negative-binomial noise. Saved to S3 as weekly_sales.csv + demand_params.json.", {})]], size=13, color=INK)
rows = [("State", "week (1–13)  ·  stock vs. demand still expected  ·  site traffic (low / normal / high)"),
        ("Action", "one of 9 prices: 0.6× to 1.4× list (£1.77 – £4.13)"),
        ("Reward", "revenue that week; leftover stock cleared at 25% of cost after week 13"),
        ("Episode", "one 13-week season; opening stock 60–160% of expected demand")]
y = 1.8
for k, v in rows:
    card(s, 7.6, y, 5.15, 1.12)
    text(s, 7.85, y + 0.14, 1.3, 0.4, k, size=16, bold=True, color=GREEN)
    text(s, 7.85, y + 0.5, 4.7, 0.6, v, size=13, color=INK)
    y += 1.27
footer(s, 2)
notes(s, "s2")

# ============================== 3. Algorithm + SageMaker architecture ===============================
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Q-learning trained, tuned and served on SageMaker",
      "Script mode: the same src/train.py runs locally, as a training job and behind the endpoint")
steps = [("S3", "weekly_sales.csv\ndemand_params.json"), ("Training job", "ml.m5.large\nscikit-learn container"),
         ("CloudWatch", "val_total, changes,\nsell-through"), ("Tuning job", "12 Bayesian trials\nmax final_val_total"),
         ("Model in S3", "model.tar.gz\nq_table.npy + config"), ("Endpoint", "ml.t2.medium\nJSON in, price out")]
x0, wbox, gap = 0.6, 1.8, 0.27
for i, (h, d) in enumerate(steps):
    x = x0 + i * (wbox + gap)
    card(s, x, 1.85, wbox, 1.5, fill=GREEN if i in (1, 5) else MINT)
    dark = i in (1, 5)
    text(s, x + 0.15, 1.97, wbox - 0.3, 0.4, h, size=15, bold=True, color=GOLD if dark else GREEN)
    text(s, x + 0.15, 2.42, wbox - 0.3, 0.9, d, size=12, color=WHITE if dark else INK)
    if i < len(steps) - 1:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + wbox + 0.04), Inches(2.47), Inches(0.19), Inches(0.26))
        a.fill.solid(); a.fill.fore_color.rgb = CRAN; a.line.fill.background()
card(s, 0.6, 3.75, 6.0, 3.05)
text(s, 0.85, 3.9, 5.5, 0.4, "Tabular Q-learning (Watkins & Dayan, 1992)", size=16, bold=True, color=GREEN)
text(s, 0.85, 4.35, 5.5, 0.45, "Q(s,a) ← Q(s,a) + α [ r + γ maxₐ′ Q(s′,a′) − Q(s,a) ]",
     size=15, color=INK, font="Cambria Math")
bullets(s, 0.85, 4.9, 5.5, 1.9, [
    f"Q-table of 13 weeks × {R['v2_hyperparameters']['inv_buckets']} stock buckets × 3 traffic levels × 9 prices",
    "ε-greedy exploration, decaying linearly; learning rate α decays too",
    "Assignment suggests Q-learning for pricing: small discrete action set, interpretable table",
], size=13)
card(s, 6.85, 3.75, 5.9, 3.05)
text(s, 7.1, 3.9, 5.4, 0.4, "Benchmarks every result is compared to", size=16, bold=True, color=GREEN)
bullets(s, 7.1, 4.4, 5.4, 2.4, [
    [("List price: ", {"bold": True}), ("£2.95 all season (today's practice)", {})],
    [("Best fixed price: ", {"bold": True}), ("best single price, picked on validation", {})],
    [("Markdown rule: ", {"bold": True}), ("cut 10% if >15% overstocked, raise 10% if >15% short", {})],
    [("DP benchmark: ", {"bold": True}), ("backward induction with the true demand model; an upper bound no real retailer has", {})],
], size=13)
footer(s, 3)
notes(s, "s3")

# ============================== 4. Training + challenges ===============================
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "First training run: the example settings lose to list price",
      "Monitoring the greedy policy every 2,000 episodes in CloudWatch exposed the problem early")
pic(s, "training_curves.png", 0.6, 1.7, w=6.9, alt="Validation revenue during training for v1, v2 and the deployed model")
card(s, 7.85, 1.75, 4.9, 5.05)
text(s, 8.1, 1.9, 4.4, 0.4, "Challenges encountered", size=17, bold=True, color=CRAN)
bullets(s, 8.1, 2.4, 4.45, 4.4, [
    [("Slow, coarse learner. ", {"bold": True}), (f"α = 0.01 and 8 stock buckets: v1 earned {gbp(v1['total'])} per season, "
     f"{abs(v1['vs_list_pct']):.1f}% below list price.", {})],
    [("Noisy rewards. ", {"bold": True}), ("Weekly demand varies ±25% (traffic) plus sampling noise, so one season says little.", {})],
    [("Confounded prices. ", {"bold": True}), ("Prices rose in November with demand. Week fixed effects separate price from season.", {})],
    [("Price churn. ", {"bold": True}), (f"Tuned agent changed price {v2['price_changes']:.0f}× in 13 weeks: bad for customers and ops.", {})],
    [("Rare states. ", {"bold": True}), ("Some week/stock combinations are seen under 100 times, so the endpoint also returns state_visits as an evidence check.", {})],
], size=13)
footer(s, 4)
notes(s, "s4")

# ============================== 5. Optimization ===============================
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Optimization: tuning, schedules and reward shaping",
      f"Same search space as the SageMaker HyperparameterTuner; {len([t for t in R['tuning']['trials'] if t['name'].startswith('tune')])} trials locally")
pic(s, "tuning_trials.png", 0.6, 1.7, w=6.3, alt="Validation revenue of each tuning trial")
pens = R["penalties"]
v3s = [S[f"Q-learning v3 (penalty {p})"] for p in pens]
opt = [("1", "Hyperparameter tuning", f"α {R['tuning']['best']['alpha']:.2f}, γ {R['tuning']['best']['gamma']:.2f}, "
        f"ε decays over {100 * R['tuning']['best']['epsilon_decay_frac']:.0f}% of training, {R['tuning']['best']['inv_buckets']} stock buckets"),
       ("2", "Schedules + longer training", f"α and ε decay to a floor; 150k episodes; keep best validation checkpoint"),
       ("3", "State design", "stock as a ratio to remaining demand, so one table works for any opening stock"),
       ("4", "Reward shaping", "a penalty per price move; the current price joins the state so the agent can see it")]
y = 1.75
for n, h, d in opt:
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(7.25), Inches(y + 0.05), Inches(0.5), Inches(0.5))
    c.fill.solid(); c.fill.fore_color.rgb = GREEN; c.line.fill.background()
    c.text_frame.text = n
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = BODY
    text(s, 7.95, y, 4.8, 0.4, h, size=16, bold=True, color=GREEN)
    text(s, 7.95, y + 0.4, 4.8, 0.85, d, size=13, color=INK)
    y += 1.3
card(s, 0.6, 5.45, 6.3, 1.4)
text(s, 0.85, 5.55, 5.9, 0.35, "Reward-shaping trade-off on the test seasons", size=13, bold=True, color=GREEN)
cols = [("No penalty (v2)", v2)] + [((f"Deployed: {p}" if S[f"Q-learning v3 (penalty {p})"] is dep else f"Penalty {p}"), v) for p, v in zip(pens, v3s)]
cw = 5.9 / len(cols)
for i, (lab, v) in enumerate(cols):
    xx = 0.85 + i * cw
    text(s, xx, 5.92, cw - 0.1, 0.3, lab, size=11, color=INK2, bold=v is dep)
    text(s, xx, 6.2, cw - 0.1, 0.55, [[(f"{v['price_changes']:.1f}", {"size": 20, "bold": True, "color": BLUE_D if v is dep else GREEN}),
                                       (f" changes  {v['vs_list_pct']:+.1f}%", {"size": 11})]], size=11, color=INK)
footer(s, 5)
notes(s, "s5")

# ============================== 6. Results + business impact ===============================
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, f"Result: {dep['vs_list_pct']:+.1f}% revenue per season, with less stock left over",
      f"{R['test_seasons']:,} held-out test seasons, identical for every policy  |  deployed: {R['deployed_model']['policy']}")
pic(s, "test_comparison.png", 0.6, 1.65, w=5.6, alt="Revenue per season by pricing policy on the test seasons")
pic(s, "example_season.png", 0.6, 4.72, w=6.2, alt="Weekly price and stock in an overstocked season: RL vs list price vs markdown rule")
gain = dep["total"] - lst["total"]
stat(s, 7.45, 1.7, 2.55, f"+{gbp(gain)}", "more revenue per season for this one item", h=1.45)
stat(s, 10.2, 1.7, 2.55, f"{lst['leftover'] - dep['leftover']:,.0f}", "fewer units left to clear after Christmas", h=1.45)
card(s, 7.45, 3.35, 5.3, 3.45)
text(s, 7.7, 3.5, 4.9, 0.4, "Impact on pricing decisions", size=16, bold=True, color=GREEN)
bullets(s, 7.7, 3.95, 4.85, 2.85, [
    "Discounts early only when stock runs ahead of plan; holds or raises price into the November peak when stock is short",
    f"Beats the rule-based markdown by {dep['vs_list_pct'] - rule['vs_list_pct']:.1f} points; that rule earns less than list price",
    "Endpoint answers in milliseconds, so the Monday price review becomes an API call plus a human sign-off",
    "Robust: still ahead of list price if true elasticity is −1.0 or −2.0, or demand is ±20% (see README)",
], size=13)
footer(s, 6)
notes(s, "s6")

# ============================== 7. Takeaways, future work, links ===============================
s = prs.slides.add_slide(BLANK)
bg(s, GREEN)
text(s, 0.6, 0.38, 12.1, 0.8, "Takeaways, next steps and links", size=32, bold=True, color=WHITE, font=HEAD)
card(s, 0.6, 1.35, 3.95, 2.85, fill=GREEN2)
text(s, 0.85, 1.5, 3.5, 0.4, "Key takeaways", size=16, bold=True, color=GOLD)
bullets(s, 0.85, 1.95, 3.5, 3.0, [
    "Default hyperparameters were worse than doing nothing; tuning was the biggest lever",
    "A benchmark (DP) shows how much is left to gain",
    "Reward design is a business choice: revenue vs. price stability",
], size=13, color=WHITE)
card(s, 4.7, 1.35, 3.95, 2.85, fill=GREEN2)
text(s, 4.95, 1.5, 3.5, 0.4, "Future improvements", size=16, bold=True, color=GOLD)
bullets(s, 4.95, 1.95, 3.5, 3.0, [
    "Many products with cross-elasticity: deep RL (DQN / PPO via SageMaker RL + Ray RLlib)",
    "Learn elasticity online with A/B price tests; retrain weekly",
    "Add competitor prices and returns; Model Monitor on live sales",
], size=13, color=WHITE)
card(s, 8.8, 1.35, 3.95, 2.85, fill=WHITE)
text(s, 9.05, 1.5, 3.5, 0.4, "Links", size=16, bold=True, color=GREEN)
text(s, 9.05, 1.95, 3.5, 2.95, [
    [("Deployed model (endpoint): ", {"bold": True}), (ENDPOINT_URL, {"size": 10})],
    [("Model + data in S3: ", {"bold": True}), (S3_URI, {"size": 10})],
    [("Dataset: ", {"bold": True}), ("https://doi.org/10.24432/C5BW33", {"size": 10})],
    [(REPO_NOTE, {"size": 10, "color": INK2})]], size=12, color=INK)
text(s, 0.6, 4.5, 12.1, 0.45, "Questions and feedback welcome: which other pricing or inventory decision would you hand to an RL agent?",
     size=15, bold=True, color=GOLD)
text(s, 0.6, 5.1, 12.1, 1.8, [
    "References: Amazon Web Services. (n.d.). Sample RL workflow using Amazon SageMaker RL. https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-rl-workflow.html  ·  "
    "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33  ·  "
    "Gallego, G., & van Ryzin, G. (1994). Optimal dynamic pricing of inventories with stochastic demand over finite horizons. Management Science, 40(8), 999–1020.  ·  "
    "Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.  ·  "
    "Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8(3–4), 279–292."],
    size=11, color=MINT)
footer(s, 7, dark=True)
notes(s, "s7")

out = os.path.join(HERE, "Week4_RL_Dynamic_Pricing_SageMaker.pptx")
prs.save(out)
print("wrote", out)
