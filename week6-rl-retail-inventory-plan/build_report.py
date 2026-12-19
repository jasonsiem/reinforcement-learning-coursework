"""Builds Week6_RL_Retail_Inventory_Plan_Report.docx from outputs/results.json + charts.
Run after inventory_rl_prototype.py."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CH = os.path.join(OUT, "charts")
R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
N = {r["policy"]: r for r in R["test_normal"]}
S = {r["policy"]: r for r in R["test_stress"]}
POL = ["Legacy min/max", "Tuned base-stock", "Q-learning (cost only)", "Q-learning + fairness"]
leg, bs, ql, qf = (N[p] for p in POL)
legS, bsS, qlS, qfS = (S[p] for p in POL)
cal = R["calibration"]
cfg = R["config"]
pct = lambda a, b: 100 * (1 - a / b)  # noqa: E731
k = lambda v: f"${v / 1000:,.1f}k"  # noqa: E731

NAVY = RGBColor(0x13, 0x23, 0x3F)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
GREY = RGBColor(0x52, 0x51, 0x4E)

doc = Document()
for sec in doc.sections:
    sec.left_margin = sec.right_margin = Inches(1)
    sec.top_margin = sec.bottom_margin = Inches(1)
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for name, size in (("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11.5)):
    h = doc.styles[name]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.color.rgb = NAVY if name != "Heading 3" else BLUE
    h.font.bold = True
    rpr = h.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Calibri")
    rf.attrib.pop(qn("w:asciiTheme"), None)
    rf.attrib.pop(qn("w:hAnsiTheme"), None)


def P(text="", bold_lead=None, style=None, italic=False, size=None, align=None, after=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def B(items, style="List Bullet"):
    for it in items:
        if isinstance(it, tuple):
            P(it[1], bold_lead=it[0], style=style)
        else:
            P(it, style=style)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def T(header, rows, widths=None, caption=None, font=9.5):
    if caption:
        c = P(caption, size=10, after=2)
        c.runs[0].bold = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, "13233F")
    for j, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(font)
            if j % 2:
                shade(cells[i], "EEF3F9")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def FIG(path, caption, width=6.3):
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = P(caption, italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    c.runs[0].font.color.rgb = GREY


# ============================================================ title page
for _ in range(5):
    doc.add_paragraph()
P("Applying Reinforcement Learning to Optimize Retail Inventory Management", size=22,
  align=WD_ALIGN_PARAGRAPH.CENTER).runs[0].bold = True
P("Problem Analysis and RL Solution Plan", size=15, align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
for line in ("Week 6 Assignment: Reinforcement Learning", "[Student name]", "[Course code and name]",
             "[Instructor]", "December 13, 2026"):
    P(line, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
doc.add_page_break()

# ============================================================ executive summary
doc.add_heading("Executive Summary", 1)
P("A six-store retail chain loses sales to stockouts and money to excess stock because it reorders with a static "
  "min/max rule. The rule ignores seasonality, supplier reliability and changing demand. This document analyses the "
  "problem and proposes a reinforcement learning (RL) solution. The solution is a single policy, shared by every store, "
  "that sets each store's weekly order-up-to level and chooses between a national and a regional supplier. It decides "
  "from live inventory, sales trends, season and supplier on-time data.")
P(f"To check feasibility before the Week 7 build, I built a working prototype. It generates two years of synthetic "
  f"sales history, calibrates a simulator from that history, and trains a shared tabular Q-learning agent. The prototype "
  f"was tested on {cfg['test_years']} held-out simulated years. Against the legacy rule it cut annual inventory cost by "
  f"{pct(ql['total_cost'], leg['total_cost']):.0f}% ({k(leg['total_cost'])} → {k(ql['total_cost'])}) and raised the fill "
  f"rate from {100 * leg['fill_rate']:.1f}% to {100 * ql['fill_rate']:.1f}%. It did not beat a well-tuned base-stock "
  f"heuristic in a normal year ({k(bs['total_cost'])}, {100 * (ql['total_cost'] / bs['total_cost'] - 1):.0f}% lower than "
  f"the agent). In a stress year with a demand surge and a supplier disruption, it statistically tied that heuristic. "
  "These results shape the plan. Week 7 will use Proximal Policy Optimization (PPO) to learn a continuous correction on "
  "top of base-stock, with fairness written in as constraints. The tuned heuristic, not the legacy rule, is the benchmark "
  "to beat.")
P("The plan also deals with the main risks. Demand is unpredictable, the system must scale to many stores, and "
  "historical demand is censored by stockouts. Ethically, a cost-only objective can quietly under-serve small rural "
  "stores and squeeze out small suppliers. The plan counters these with size-normalised states, re-weighted stockout "
  "penalties, per-store service floors, supplier-share floors, pro-rata rationing and human oversight.")

# ============================================================ 1 problem
doc.add_heading("1. Problem Context", 1)
doc.add_heading("1.1 Industry context", 2)
P("Inventory distortion is one of retail's largest avoidable costs. Inventory distortion means having too little stock "
  "(out-of-stocks) or too much (overstocks). IHL Group estimated it would cost retailers about $1.77 trillion worldwide "
  "in 2023, and roughly two thirds of that was out-of-stocks (Retail TouchPoints, 2023). Shelf-availability research "
  "has long shown that out-of-stock rates around 8% are typical. When an item is missing, many shoppers buy elsewhere "
  "or skip the purchase, so the cost goes beyond the single lost sale (Corsten & Gruen, 2003). Overstock has a cost too: "
  "it ties up working capital, takes shelf and backroom space, and ends in markdowns or waste (Retail & Marketing "
  "Concepts, 2021).")
doc.add_heading("1.2 The retail chain in this scenario", 2)
P("The chain has six stores with very different volumes and one shared supply base (Table 1). Each week, each store "
  "decides how much to reorder and from whom:")
B([("National supplier A: ", f"cheap, 2-week lead time, about {100 * cfg['true']['supA']['ontime']:.0f}% on time "
                              f"(late orders arrive 1–2 weeks later). It can ship at most {cfg['true']['dc_capacity_A']:,} "
                              "units a week across the chain, so stores compete for its capacity at peak."),
   ("Regional small supplier B: ", f"1-week lead time, about {100 * cfg['true']['supB']['ontime']:.0f}% on time, "
                                   f"${cfg['true']['supB']['unit_premium']:.2f} per unit more expensive. The legacy rule "
                                   "never uses it."),
   ("Demand: ", f"±{100 * cfg['true']['season_amp']:.0f}% seasonality, a {100 * (cfg['true']['holiday_mult'] - 1):.0f}% "
                "holiday spike over five weeks, over-dispersed weekly noise, and random multi-week shocks (demand "
                "×0.6 to ×1.6) that hit a random subset of stores.")])
T(["Store", "Mean units / week", "Shelf + backroom capacity", "Type"],
  [(s[0], s[1], f"{s[2]:,}", "Rural / small" if s[3] else "Urban / large") for s in cfg["stores"]],
  widths=[2.0, 1.4, 1.8, 1.3], caption="Table 1. Store network used in the analysis and prototype")
T(["Cost component", "Value", "Rationale"],
  [("Holding", f"${cfg['cost']['hold']:.2f} per unit per week", "Capital, space, shrink and markdown risk"),
   ("Shortage (lost sale)", f"${cfg['cost']['short']:.0f} per unit", "$15 lost margin + $5 goodwill / future traffic"),
   ("Ordering", f"${cfg['cost']['order_fixed']:.0f} per order", "Receiving, handling and admin per delivery"),
   ("Overflow", f"${cfg['cost']['over']:.0f} per unit over capacity", "Stock that cannot be stored is marked down"),
   ("Supplier premium", f"${cfg['cost']['unit_premium'] if 'unit_premium' in cfg['cost'] else cfg['true']['supB']['unit_premium']:.2f} per unit (supplier B)",
    "Price difference vs. supplier A")],
  widths=[1.6, 2.1, 2.8], caption="Table 2. Cost parameters (weekly, per store)")
doc.add_heading("1.3 Specific challenges", 2)
B([("Balancing inventory across locations. ", "Large stores dominate total demand, so a rule tuned on chain averages "
    "fits the flagship and fails the rural stores. When supplier A's capacity binds in the holiday peak, someone gets "
    "rationed."),
   ("Reducing overstock and stockout costs together. ", "The two costs pull in opposite directions. A lost sale costs "
    "80 times more than holding a unit for a week, but stock beyond shelf capacity is wasted."),
   ("Customer satisfaction. ", f"Under the legacy rule, {100 * leg['stockout_week_share']:.0f}% of store-weeks have a "
    f"stockout and the fill rate is only {100 * leg['fill_rate']:.1f}% "
    f"(worst store {100 * leg['worst_store_fill']:.1f}%)."),
   ("Supplier unreliability. ", "Late deliveries from supplier A arrive exactly when stock is lowest. A fixed rule cannot "
    "switch to the more reliable supplier when A's on-time rate drops."),
   ("Seasonal and unexpected demand. ", "A min/max rule set on annual averages is too high in the trough and far too low "
    "at the holiday peak, and it never reacts to shocks.")])
FIG(os.path.join(CH, "demand_profile.png"),
    "Figure 1. One simulated year of chain demand against the seasonal forecast. Shocks push demand away from any "
    "fixed forecast.")
doc.add_heading("1.4 Why reinforcement learning", 2)
P("Reordering is a sequential decision made under uncertainty, and that is the kind of problem RL is designed for. "
  "Today's order changes the stock that will be on hand two to four weeks from now, so a good decision has to weigh "
  "delayed consequences, not just this week's cost (Sutton & Barto, 2018). Classic inventory theory gives optimal "
  "policies for simple cases such as base-stock with fixed lead times (Zipkin, 2000). Those results break down once you "
  "add lost sales, positive lead times, two suppliers with different lead times, shared capacity and non-stationary "
  "demand. In those settings the optimal policy has no simple form, and that is where deep RL has been shown to compete "
  "with or beat the best heuristics (Boute et al., 2022; Gijsbrechts et al., 2022). An RL agent can also use many signals "
  "at once (trend, supplier risk, season) and keep adapting as new data arrives. In industry, Amazon has reported deep RL "
  "inventory policies that outperform its production baseline at scale (Madeka et al., 2022).")

# ============================================================ 2 RL design
doc.add_heading("2. Proposed RL Model", 1)
doc.add_heading("2.1 Problem formulation as an MDP", 2)
P("Each store-week is one step of a Markov decision process (MDP) with a 52-week horizon and discount factor "
  "γ = 0.95. The agent's objective is to maximise expected discounted reward, which is the same as minimising expected "
  "discounted cost. Events happen in this order each week: deliveries arrive, the agent observes the state and places "
  "orders, supplier A's capacity is rationed if needed, demand occurs, sales are made, and costs are charged.")
doc.add_heading("2.2 State space", 2)
T(["Feature", "Definition", "Why it matters"],
  [("Inventory position", "On hand + on order, divided by forecast weekly demand (weeks of cover)",
    "Core signal. Scale-free, so one policy serves every store size"),
   ("Pipeline detail", "Units due in each of the next 4 weeks, by supplier", "Distinguishes stock arriving soon from stock arriving late"),
   ("Sales trend", "Last 4 weeks' sales divided by forecast for the same weeks", "Detects shocks the forecast misses"),
   ("Season / calendar", "Season index, holiday flag, weeks until the peak, promotion flag", "Anticipates predictable swings"),
   ("Supplier reliability", "Rolling (EWMA) on-time rate and mean delay per supplier", "Shifts volume when a supplier degrades"),
   ("Network context", "Supplier A capacity left this week, store size class, region", "Needed for fair allocation"),
   ("Data quality flags", "Stockout last week (sales censored), missing-data indicator", "Warns the policy that sales understate demand")],
  widths=[1.4, 2.8, 2.3], caption="Table 3. State features (Week 7, continuous)")
P(f"The prototype uses a discretised subset: weeks-of-cover (7 bins) × trend (3) × season (3) × supplier-A lateness "
  f"(2) = {cfg['n_states']} states.")
doc.add_heading("2.3 Action space", 2)
P(f"The action has two parts: an order-up-to level, in weeks of forecast cover, and a supplier choice. The order "
  f"quantity is max(0, target × forecast − inventory position). In the prototype, the target levels are "
  f"{', '.join(str(c) for c in cfg['cover_levels'])} weeks and there are 2 suppliers, giving {cfg['n_actions']} "
  "discrete actions. Expressing the action as weeks of cover keeps it scale-free. A level of 0 means \"skip this week\", "
  "which saves the fixed ordering cost.")
P("In Week 7 the action becomes a continuous residual on top of the tuned base-stock order: "
  "q = q_base-stock × (1 + δ), with δ ∈ [−0.5, +0.5], plus a split fraction to supplier B. Learning a correction to a "
  "strong heuristic is safer and more sample-efficient than learning from scratch. The agent starts from known-good "
  "behaviour and can only move a bounded distance from it. Hard constraints sit outside the policy as an action mask "
  "or projection: shelf capacity, supplier capacity, minimum order quantities and the budget.")
doc.add_heading("2.4 Reward function", 2)
P("The per-store weekly reward is the negative of total cost:")
P("r_t = −( h·I_t + p·L_t + K·1[q_t > 0] + o·O_t + c_B·q_t^B )", align=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
P("Here I_t is ending inventory, L_t is lost sales, O_t is overflow above capacity and q_t^B is the quantity ordered "
  "from supplier B. Table 2 gives the parameter values. Only lost sales count as shortage: the chain does not "
  "backorder, which matches retail reality and makes the problem much harder than the textbook backorder case. "
  "Rewards are scaled by 1/100 for numerical stability.")
P("Fairness terms (Section 6) are added as either (a) reward shaping, as in the prototype, or (b) explicit constraints "
  "in a constrained MDP, as planned for Week 7:")
B(["Stockout weight w_i = clip(mean store demand / store demand_i, 1, 2). A lost sale at a small store is weighted up "
   "to 2×, so its customers count as much as a flagship's.",
   "Per-store service floor: average fill rate ≥ 97% for every store, enforced with a Lagrange multiplier that grows "
   "while the constraint is violated (Achiam et al., 2017; Altman, 1999).",
   "Supplier-share floor: at least 15% of volume with regional supplier(s), so the optimiser cannot quietly drop them."])
doc.add_heading("2.5 Policy structure and scaling", 2)
P("All stores share one policy, an approach called parameter sharing. Every store's experience trains the same "
  "network, which multiplies the data available, and a newly opened store can use the trained policy on day one. "
  "Because states and actions are measured in weeks of cover, the 35-unit rural store and the 220-unit flagship see "
  "comparable inputs. To scale to thousands of SKUs, Week 7 will cluster SKUs by demand profile (velocity, variability, "
  "seasonality) and train one policy per cluster with the SKU's features in the state. Supplier capacity is the only "
  "coupling between stores. It is handled centrally by a rationing step, so decisions can run in parallel, batched "
  "across stores.")

# ============================================================ 3 algorithm justification
doc.add_heading("3. Choice of Algorithm and Justification", 1)
T(["Method", "Strengths", "Weaknesses for this problem", "Role in plan"],
  [("Tabular Q-learning (Watkins & Dayan, 1992)", "Simple, interpretable, proven convergence", "State must be coarsely "
    "binned; does not scale to many features or SKUs", "Week 6 prototype and sanity baseline"),
   ("DQN (Oroojlooyjadid et al., 2022)", "Handles continuous states", "Discrete actions only; over-estimation; less stable "
    "with noisy rewards", "Alternative baseline"),
   ("PPO (Schulman et al., 2017)", "Continuous or discrete actions; clipped updates are stable; easy to parallelise",
    "Needs a simulator (on-policy); many samples", "Primary Week 7 algorithm"),
   ("SAC / TD3", "Sample-efficient off-policy, continuous actions", "Sensitive to hyperparameters; less stable under "
    "heavy-tailed costs", "Ablation if PPO is sample-limited"),
   ("Offline RL, e.g. CQL (Levine et al., 2020)", "Learns from logged history alone", "Logged data covers only the "
    "legacy rule's actions", "Warm-start / safety check")],
  widths=[1.4, 1.7, 1.9, 1.5], caption="Table 4. Candidate algorithms", font=9)
P("PPO is the primary choice for four reasons tied to the company's goals:")
B([("Cost reduction: ", "PPO handles continuous states and actions, so it can fine-tune order quantities without the "
    "discretisation error that limited the prototype (Section 5)."),
   ("Service-level stability: ", "the clipped surrogate objective limits how far each update can move the policy. Order "
    "patterns therefore do not swing wildly between retrains, which matters to store managers and suppliers."),
   ("Scalability: ", "PPO collects experience from many store simulators in parallel and has mature implementations "
    "such as Stable-Baselines3 (Raffin et al., 2021)."),
   ("Evidence: ", "policy-gradient deep RL has matched or beaten state-of-the-art heuristics on lost-sales, "
    "dual-sourcing and multi-echelon inventory problems (Gijsbrechts et al., 2022), and the field has a roadmap for "
    "applying it (Boute et al., 2022).")])
P("PPO is on-policy and needs many samples, which is why the plan trains in a calibrated simulator rather than on the "
  "live business. It also explains why the residual formulation matters: anchoring to base-stock cuts the exploration "
  "needed.")

# ============================================================ 4 training plan
doc.add_heading("4. Training and Adaptation Plan", 1)
doc.add_heading("4.1 Learning from historical data", 2)
B([("Data. ", "At least 2 years of weekly point-of-sale data by store and SKU, on-hand stock, purchase orders, receipts "
    "with promised and actual dates (supplier advance shipping notices), promotions and the calendar."),
   ("Demand uncensoring. ", "In weeks with a stockout, sales understate demand. The prototype simply drops those weeks "
    f"({cal['stockout_weeks_dropped']} of {2 * 52 * 6} store-weeks). Week 7 will use a Tobit or Kaplan-Meier style "
    "estimator."),
   ("Simulator calibration. ", "Fit store demand levels, a seasonal index, a dispersion parameter and supplier lead-time "
    "and on-time distributions. Validate by replaying a held-out year and comparing simulated and actual stockouts, "
    "inventory and cost."),
   ("Behaviour-cloning warm start. ", "Initialise the policy to imitate the current rule (or base-stock) so early "
    "training never produces absurd orders.")])
doc.add_heading("4.2 Training in simulation", 2)
P("PPO trains over thousands of simulated years, drawn with domain randomisation. Demand levels, noise, shock frequency "
  "and supplier reliability are sampled around the calibrated values, and 20% of years are stress years with a demand "
  "surge plus a supplier disruption. This makes the policy robust to the gap between the simulator and reality "
  "(Dulac-Arnold et al., 2021). Every policy is evaluated on a fixed set of held-out years with common random numbers. "
  "That means every policy sees exactly the same demand and supplier events, so differences are due to the policy.")
doc.add_heading("4.3 Using real-time data and adapting to change", 2)
B([("Seasonal fluctuations: ", "the season index, holiday flag and weeks-to-peak are in the state, so the policy builds "
    "stock before the peak instead of reacting after it."),
   ("Unexpected demand changes: ", "the 4-week sales-trend feature responds within weeks. A drift monitor compares "
    "forecast error and the demand distribution with the training range (population stability index). An alert "
    "triggers re-calibration and a short fine-tuning run."),
   ("Supplier changes: ", "rolling on-time rates are updated with every receipt. The prototype agent shifted "
    f"{100 * qlS['supplierB_share']:.0f}% of volume to supplier B in the stress year without being told to."),
   ("Cadence: ", "weekly inference; weekly incremental fine-tuning in the re-calibrated simulator; a full retrain and "
    "fairness audit each quarter.")])
doc.add_heading("4.4 Safe deployment", 2)
B(["Shadow mode (8–12 weeks): the policy recommends, planners decide, and KPIs are compared side by side.",
   "Canary rollout to 1–2 stores, with guardrails: a minimum safety stock, a maximum order change between weeks, and an "
   "automatic fallback to base-stock if fill rate or cost breaches a threshold.",
   "Gradual expansion by region, with an A/B comparison against matched control stores.",
   "Human override at any time. Every decision is logged with its inputs and an explanation."])

# ============================================================ 5 prototype
doc.add_heading("5. Feasibility Prototype and Results", 1)
P("The script inventory_rl_prototype.py implements a reduced version of the plan end to end, using only NumPy:")
B([f"Generates 2 years of history under the legacy rule in a \"true world\", then calibrates a simulator from the "
   f"sales alone. Fitted store means were {cal['store_mu_fitted']} vs. true {cal['store_mu_true']}. Supplier A's "
   f"on-time rate was fitted at {cal['supplierA_ontime_fitted']:.3f} vs. a true {cal['supplierA_ontime_true']}. Supplier "
   f"B had no history, so a conservative prior of {cal['supplierB_ontime_prior']} was used.",
   f"Tunes the base-stock cover level by grid search in the calibrated simulator. The best level was "
   f"{R['base_stock_cover']} weeks.",
   f"Trains two shared Q-learning agents (α = 0.05, γ = 0.95, ε decaying 1.0 → 0.02) for {cfg['episodes']:,} simulated "
   "years each: one with a cost-only reward and one with the fairness reward.",
   f"Tests all four policies on the same {cfg['test_years']} unseen true-world years, in a normal year and in a stress "
   "year. The stress year adds a +60% demand surge in weeks 18–29 and a supplier-A disruption in weeks 20–31, during "
   "which only 40% of orders arrive on time."])
rows = []
for p in POL:
    a, b = N[p], S[p]
    rows.append((p, f"{k(a['total_cost'])} ± {a['total_cost_ci95'] / 1000:.1f}", f"{100 * a['fill_rate']:.1f}%",
                 f"{100 * a['worst_store_fill']:.1f}%", f"{100 * a['stockout_week_share']:.1f}%",
                 f"{100 * a['supplierB_share']:.0f}%", f"{k(b['total_cost'])}", f"{100 * b['fill_rate']:.1f}%"))
T(["Policy", "Cost / yr (95% CI)", "Fill", "Worst store", "Stockout weeks", "Supplier B", "Stress cost", "Stress fill"],
  rows, widths=[1.35, 1.15, 0.55, 0.65, 0.75, 0.65, 0.75, 0.6],
  caption=f"Table 5. Results on {cfg['test_years']} held-out years (six stores, 52 weeks)", font=8.5)
FIG(os.path.join(CH, "cost_comparison.png"), "Figure 2. Annual cost by policy in normal and stress years (95% CI bars).")
P("Interpretation.", italic=False).runs[0].bold = True
B([f"Both RL agents beat the legacy rule by a wide margin: {pct(ql['total_cost'], leg['total_cost']):.0f}% "
   f"(cost-only) and {pct(qf['total_cost'], leg['total_cost']):.0f}% (fairness) lower cost. Almost all of the gain "
   "comes from avoiding lost sales.",
   f"Neither agent beats the tuned base-stock policy in a normal year. The cost-only agent is "
   f"{100 * (ql['total_cost'] / bs['total_cost'] - 1):.0f}% more expensive. A table with {cfg['n_states']} states and "
   "coarse cover levels cannot express the precise order-up-to level that base-stock gets from grid search. This is the "
   "main argument for a continuous, residual PPO policy in Week 7.",
   f"In the stress year the agent ties base-stock ({k(qlS['total_cost'])} vs. {k(bsS['total_cost'])}, inside the "
   f"confidence interval). It does so with fewer orders and by moving {100 * qlS['supplierB_share']:.0f}% of volume to "
   "the more reliable regional supplier. That adaptive behaviour is what a fixed heuristic cannot provide.",
   f"The fairness-weighted agent is cheaper than the cost-only agent in a normal year "
   f"({k(qf['total_cost'])} vs. {k(ql['total_cost'])}) and has a higher worst-store fill rate. In this prototype, "
   "fairness and efficiency do not conflict. Its stress-year cost is slightly higher, a small price for a steadier "
   "policy.",
   f"Calibrating from censored sales underestimated demand at most stores (e.g., airport kiosk {cal['store_mu_fitted'][2]} "
   f"vs. a true {cal['store_mu_true'][2]}) and overstated demand noise (fitted shape {cal['nb_k_fitted']} vs. a true "
   f"{cal['nb_k_true']}). These are concrete sim-to-real gaps that Week 7's validation step must measure."])
FIG(os.path.join(CH, "learning_curve.png"), "Figure 3. Learning curves: each checkpoint is evaluated on 30 held-out "
    "true-world years. Dashed lines show the baselines.")
FIG(os.path.join(CH, "fill_by_store.png"), "Figure 4. Fill rate by store in a normal year. The legacy rule fails the "
    "rural stores most.")

# ============================================================ 6 outcomes
doc.add_heading("6. Expected Outcomes", 1)
T(["KPI", "Legacy (prototype)", "Week 7 target", "Why it matters"],
  [("Fill rate (chain)", f"{100 * leg['fill_rate']:.1f}%", "≥ 98%", "Customer satisfaction, sales"),
   ("Fill rate (worst store)", f"{100 * leg['worst_store_fill']:.1f}%", "≥ 97%", "Equal service for rural customers"),
   ("Total inventory cost", k(leg["total_cost"]), "≥ 5% below tuned base-stock", "Profit"),
   ("Stress-year cost", k(legS["total_cost"]), "≥ 10% below tuned base-stock", "Resilience to disruption"),
   ("Regional supplier share", "0%", "≥ 15%", "Supply resilience, small-business impact"),
   ("Order volatility", "n/a", "≤ base-stock's week-to-week variation", "Supplier planning, trust")],
  widths=[1.6, 1.3, 1.8, 1.8], caption="Table 6. KPIs and targets")
P("For the business, the prototype suggests that moving from the legacy rule to any well-designed adaptive policy "
  "removes most of the cost of lost sales. The extra value of RL over a tuned heuristic will be smaller and will show up "
  "mostly in volatile periods. Week 7 should therefore judge RL on resilience and multi-objective trade-offs (cost, "
  "fairness, supplier diversity), not only on average cost.")

# ============================================================ 7 challenges
doc.add_heading("7. Challenges", 1)
B([("Unpredictable demand. ", "Shocks, viral items and competitor actions are outside any forecast. Mitigation: trend "
    "features, domain-randomised and stress-year training, a minimum safety-stock guardrail, and human override for "
    "known events."),
   ("Scalability. ", "Hundreds of stores × thousands of SKUs is too many decisions for one model per item. Mitigation: "
    "parameter sharing, SKU clustering, scale-free features and batched inference. Supplier capacity is the only "
    "coupling, and it is handled by a central rationing step."),
   ("Data quality and availability. ", "Sales are censored by stockouts, receipts may be missing or late, and there is "
    "no history for options never tried (supplier B). Mitigation: uncensoring, automated data-quality checks, "
    "Bayesian priors for unseen options, and exploration only in simulation, never on live customers."),
   ("Sim-to-real gap. ", "A policy can exploit simulator errors (Dulac-Arnold et al., 2021). Mitigation: validate on "
    "held-out real years, randomise simulator parameters, and use shadow mode before live use."),
   ("Reward misspecification. ", "Goodwill cost is hard to measure. Mitigation: sensitivity analysis across shortage "
    "costs of $10–$40, and report service levels alongside cost."),
   ("Organisational adoption. ", "Planners must trust the system. Mitigation: per-order explanations, gradual "
    "rollout, and a measurable A/B comparison.")])

# ============================================================ 8 ethics
doc.add_heading("8. Ethical Considerations and Mitigation", 1)
P("An inventory agent seems harmless, but its decisions decide who gets products and who gets business. The ethical "
  "risks come from the objective and the data, not from bad intent.")
doc.add_heading("8.1 Bias in ordering decisions", 2)
P("A cost-only reward measures harm in dollars. A lost sale at a 35-unit rural store and one at the flagship cost the "
  "same per unit, but the flagship generates far more of the total reward, so the policy is tuned mainly for large "
  "stores. When supplier capacity is scarce, a cost-optimal allocation sends stock where it protects the most revenue. "
  "In practice, rural or lower-income communities could systematically get worse availability. Historical data can "
  "make this worse: stores that were chronically under-stocked show low sales, so the model learns that they need "
  "less (Mehrabi et al., 2021).")
B(["Use size-normalised state and action spaces, so one policy treats a weeks-of-cover gap the same everywhere.",
   "Re-weight small-store stockouts, as the prototype does with weights up to 2×, and enforce a per-store fill-rate "
   "floor as a hard constraint in Week 7.",
   "Uncensor demand so under-stocked stores are not judged by artificially low sales.",
   "Use diverse data sources (local events, regional seasonality, demographic context at store level only) so the "
   "forecast does not just replay past under-service.",
   "Publish fill rate by store, region and store type every quarter, and treat a widening gap as a model defect."])
doc.add_heading("8.2 Impact on smaller suppliers", 2)
P("A cost-minimising agent will drop any supplier whose unit price is higher, even if that supplier adds resilience. "
  "Abrupt order changes from an algorithm can also destabilise a small business that relies on predictable volume. "
  "The prototype shows the flip side: when reliability is in the state, the agent valued the regional supplier, routing "
  f"{100 * qlS['supplierB_share']:.0f}% of volume to it under stress. Mitigation:")
B(["A supplier-share floor (≥ 15%) and a cap on week-to-week volume change per supplier.",
   "Supplier scorecards that show the reasons for allocation changes, and advance notice before structural shifts.",
   "Reward the resilience value of diversified sourcing explicitly, rather than price alone."])
doc.add_heading("8.3 Fairness in resource allocation", 2)
P("When stock is scarce, the rationing rule is a value choice. The prototype rations supplier A's capacity pro-rata to "
  "requested quantities. Week 7 will compare pro-rata, need-based (weeks-of-cover equalisation) and cost-optimal "
  "allocation, and report the cost of fairness so management can make an informed, documented choice.")
doc.add_heading("8.4 Transparency, accountability and other concerns", 2)
B(["Explainability: each recommendation states the cover target, the trend signal, the supplier risk and the main "
   "reason for any deviation from base-stock.",
   "Accountability: humans remain responsible for decisions. The plan includes an audit log, a kill switch and a "
   "documented escalation path.",
   "Privacy: the model needs only aggregated store-level sales, not individual customer data. Any demographic context "
   "is used only at store level.",
   "Employment: the goal is to help planners, not replace them. Planners shift from routine ordering to handling "
   "exceptions and managing supplier relationships.",
   "Moral status of the agent itself: some authors ask whether RL agents could have morally relevant experiences "
   "(Tomasik, n.d.). For a small inventory policy this concern is remote, and the practical ethical weight lies with "
   "the customers, workers and suppliers it affects."])

# ============================================================ 9 roadmap
doc.add_heading("9. Week 7 Implementation Roadmap", 1)
T(["Step", "Deliverable"],
  [("1. Environment", "Gymnasium environment generalised from the prototype: multi-SKU, lead-time pipeline, supplier "
    "capacity, stress scenarios, domain randomisation"),
   ("2. Baselines", "Legacy min/max, tuned base-stock, dual-sourcing base-stock, tabular Q-learning (this week)"),
   ("3. Agent", "PPO (Stable-Baselines3) with residual action on base-stock; behaviour-cloning warm start"),
   ("4. Fairness", "Lagrangian constraints for per-store fill floor and supplier-share floor"),
   ("5. Evaluation", "200 held-out years plus stress tests, common random numbers, 95% CIs, fairness report"),
   ("6. Artefacts", "Training logs (TensorBoard), charts, saved model, explainability examples, repository")],
  widths=[1.4, 5.1], caption="Table 7. Week 7 build plan")

doc.add_heading("10. Limitations", 1)
P("The prototype uses synthetic data, one SKU per store, weekly decisions and a coarse tabular agent. Its cost "
  "parameters are realistic assumptions, not measured company figures. The industry statistics in Section 1 describe "
  "retail in general, not this chain. Because the results come from a simulator, they show the approach is feasible; "
  "they do not forecast actual savings. Validating on real history and in shadow mode is part of the plan for this "
  "reason.")

# ============================================================ references
doc.add_page_break()
doc.add_heading("References", 1)
REFS = [
    "Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017). Constrained policy optimization. In Proceedings of the 34th "
    "International Conference on Machine Learning (pp. 22–31). PMLR.",
    "Altman, E. (1999). Constrained Markov decision processes. Chapman & Hall/CRC.",
    "Boute, R. N., Gijsbrechts, J., van Jaarsveld, W., & Vanvuchelen, N. (2022). Deep reinforcement learning for "
    "inventory control: A roadmap. European Journal of Operational Research, 298(2), 401–412. "
    "https://doi.org/10.1016/j.ejor.2021.07.016",
    "Corsten, D., & Gruen, T. (2003). Desperately seeking shelf availability: An examination of the extent, the causes, "
    "and the efforts to address retail out-of-stocks. International Journal of Retail & Distribution Management, 31(12), "
    "605–617. https://doi.org/10.1108/09590550310507731",
    "Dulac-Arnold, G., Levine, N., Mankowitz, D. J., Li, J., Paduraru, C., Gowal, S., & Hester, T. (2021). Challenges "
    "of real-world reinforcement learning: Definitions, benchmarks and analysis. Machine Learning, 110(9), 2419–2468. "
    "https://doi.org/10.1007/s10994-021-05961-4",
    "Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve "
    "inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. Manufacturing & "
    "Service Operations Management, 24(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064",
    "Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). Offline reinforcement learning: Tutorial, review, and "
    "perspectives on open problems. arXiv. https://doi.org/10.48550/arXiv.2005.01643",
    "Madeka, D., Torkkola, K., Eisenach, C., Luo, A., Foster, D. P., & Kakade, S. M. (2022). Deep inventory "
    "management. arXiv. https://doi.org/10.48550/arXiv.2210.03137",
    "Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., & Galstyan, A. (2021). A survey on bias and fairness in "
    "machine learning. ACM Computing Surveys, 54(6), 1–35. https://doi.org/10.1145/3457607",
    "Oroojlooyjadid, A., Nazari, M., Snyder, L. V., & Takáč, M. (2022). A deep Q-network for the beer game: Deep "
    "reinforcement learning for inventory optimization. Manufacturing & Service Operations Management, 24(1), 285–304. "
    "https://doi.org/10.1287/msom.2020.0939",
    "Prathima. (2024, September 12). What is reinforcement learning and how does it work (Updated 2024). Analytics "
    "Vidhya. https://www.analyticsvidhya.com/blog/2021/02/introduction-to-reinforcement-learning-for-beginners/",
    "Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable "
    "reinforcement learning implementations. Journal of Machine Learning Research, 22(268), 1–8.",
    "Retail & Marketing Concepts. (2021, May 11). Inventory management in retail [Video]. YouTube. "
    "https://www.youtube.com/watch?v=8NPW9rn2_X8",
    "Retail TouchPoints. (2023). IHL study: Inventory distortion will cost retailers $1.77 trillion in 2023. "
    "https://www.retailtouchpoints.com/features/industry-insights/ihl-study-inventory-distortion-will-cost-retailers-1-77-trillion-in-2023",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization "
    "algorithms. arXiv. https://doi.org/10.48550/arXiv.1707.06347",
    "Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.",
    "Tomasik, B. (n.d.). Ethical issues in artificial reinforcement learning. Reducing Suffering. "
    "https://reducing-suffering.org/ethical-issues-artificial-reinforcement-learning/",
    "Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8(3–4), 279–292. "
    "https://doi.org/10.1007/BF00992698",
    "Zipkin, P. H. (2000). Foundations of inventory management. McGraw-Hill.",
]
for ref in REFS:
    p = doc.add_paragraph(ref)
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5)

doc.add_heading("Appendix A. Reproducing the results", 1)
P("pip install -r requirements.txt", style=None).runs[0].font.name = "Consolas"
P("python inventory_rl_prototype.py   (about 1–2 minutes; writes outputs/)").runs[0].font.name = "Consolas"
P("python build_deck.py && python build_report.py").runs[0].font.name = "Consolas"
P(f"All random streams are seeded (seed {cfg['seed']}); the defaults reproduce every number in this report.")

# page numbers in footer
for sec in doc.sections:
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = txt
        run._r.append(el)

doc.save(os.path.join(HERE, "Week6_RL_Retail_Inventory_Plan_Report.docx"))
print("report written")
