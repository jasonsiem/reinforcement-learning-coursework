"""
Week 4 - Step 3: select and prepare the dataset.

Turns the UCI "Online Retail" transactions (Chen, 2015) into the two files the
reinforcement learning job reads from S3:

  data/processed/weekly_sales.csv    weekly units, revenue and average price for
                                     the chosen product (the cleaned training data)
  data/processed/demand_params.json  the demand model fitted from that data:
                                     weekly seasonality at list price, price
                                     elasticity, demand noise, prices and costs

Usage:
  python prepare_data.py                         # defaults below
  python prepare_data.py --raw "data/raw/Online Retail.xlsx" --stock-code 22086

Cleaning rules (documented in README.md):
  * drop cancelled invoices (InvoiceNo starting with "C"), Quantity <= 0, UnitPrice <= 0
  * keep United Kingdom orders (about 91% of lines; one market, one currency)
  * keep real product codes only (5 digits + optional letter); drop POST, DOT, M, BANK CHARGES ...
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

SEASON_START = "2011-09-05"   # first Monday of September 2011
SEASON_END = "2011-12-04"     # last full week before the data ends on 2011-12-09
ELASTICITY_BOUNDS = (-3.0, -1.2)   # plausible range for gift / decor items


def load_clean(raw_path):
    cache = os.path.join(HERE, "data", "_cache.pkl")
    if os.path.exists(cache):
        df = pd.read_pickle(cache)
    else:
        print(f"Reading {raw_path} (about 1-2 minutes) ...")
        df = pd.read_excel(raw_path, dtype={"InvoiceNo": str, "StockCode": str})
        df.to_pickle(cache)
    n0 = len(df)
    df = df[(df.Quantity > 0) & (df.UnitPrice > 0)]
    df = df[~df.InvoiceNo.str.startswith("C")]
    df = df[df.Country == "United Kingdom"]
    df = df[df.StockCode.str.match(r"^\d{5}[A-Z]?$")].copy()
    df["Revenue"] = df.Quantity * df.UnitPrice
    df["Week"] = df.InvoiceDate.dt.to_period("W-SUN").dt.start_time
    df["Day"] = df.InvoiceDate.dt.normalize()
    print(f"Cleaning: {n0:,} raw lines -> {len(df):,} clean UK product lines")
    return df, n0


def fit_elasticity(x):
    """Log-log regression of daily units on daily average price, with week fixed
    effects so that the Christmas ramp-up is not mistaken for a price effect."""
    day = x.groupby("Day").agg(q=("Quantity", "sum"), rev=("Revenue", "sum"))
    day["p"] = day.rev / day.q
    day["Week"] = day.index.to_period("W-SUN").start_time
    day = day[(day.q > 0)]
    day["lq"] = np.log(day.q)
    day["lp"] = np.log(day.p)
    dm = day.groupby("Week")[["lq", "lp"]].transform("mean")
    yq, xp = day.lq - dm.lq, day.lp - dm.lp
    keep = xp.abs() > 1e-9
    beta = float((yq[keep] * xp[keep]).sum() / (xp[keep] ** 2).sum())
    resid = yq[keep] - beta * xp[keep]
    se = float(np.sqrt((resid ** 2).sum() / (keep.sum() - 1) / (xp[keep] ** 2).sum()))
    return beta, se, int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(HERE, "data", "raw", "Online Retail.xlsx"))
    ap.add_argument("--stock-code", default="22086")    # PAPER CHAIN KIT 50'S CHRISTMAS
    ap.add_argument("--unit-cost-share", type=float, default=0.50,
                    help="assumed unit cost as a share of list price (dataset has no costs)")
    ap.add_argument("--salvage-share", type=float, default=0.25,
                    help="post-season clearance value of a leftover unit, as a share of unit cost")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "processed"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, n_raw = load_clean(args.raw)
    x = df[df.StockCode == args.stock_code]
    desc = x.Description.mode().iloc[0].strip()

    # List price = the most common price paid on small (retail-sized) order lines
    list_price = float(x[x.Quantity <= 12].UnitPrice.round(2).mode().iloc[0])

    weekly = x.groupby("Week").agg(units=("Quantity", "sum"), revenue=("Revenue", "sum"),
                                   orders=("InvoiceNo", "nunique"))
    weekly["avg_price"] = weekly.revenue / weekly.units
    weekly.index.name = "week_start"
    weekly.round(3).to_csv(os.path.join(args.out, "weekly_sales.csv"))

    beta, se, n_days = fit_elasticity(x)
    elasticity = float(np.clip(beta, *ELASTICITY_BOUNDS))

    season = weekly.loc[SEASON_START:SEASON_END].copy()
    # Demand at list price in each week of the season: undo the observed price
    # deviation with the fitted elasticity, then smooth with a 3-week window.
    season["base"] = season.units / (season.avg_price / list_price) ** elasticity
    base = season.base.rolling(3, center=True, min_periods=1).mean()

    # Demand noise: negative binomial (gamma-Poisson). Fit the shape k from the
    # week-to-week residuals around the smoothed curve: Var = mu + mu^2 / k.
    mu, obs = base.values, season.base.values
    excess = np.mean((obs - mu) ** 2 - mu)
    k = float(np.clip(np.mean(mu ** 2) / max(excess, 1e-6), 2.0, 200.0))

    params = {
        "product": {"stock_code": args.stock_code, "description": desc},
        "source": "UCI Machine Learning Repository, Online Retail (Chen, 2015), CC BY 4.0",
        "season": {"start": SEASON_START, "end": SEASON_END, "weeks": int(len(season))},
        "list_price": list_price,
        "unit_cost": round(args.unit_cost_share * list_price, 4),
        "salvage_value": round(args.salvage_share * args.unit_cost_share * list_price, 4),
        "base_weekly_demand": [round(float(v), 1) for v in base.values],
        "observed_weekly_units": [int(v) for v in season.units.values],
        "observed_weekly_avg_price": [round(float(v), 3) for v in season.avg_price.values],
        "elasticity": round(elasticity, 3),
        "elasticity_raw_estimate": round(beta, 3),
        "elasticity_se": round(se, 3),
        "elasticity_n_days": n_days,
        "nb_shape_k": round(k, 2),
        "price_multipliers": [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
        # Site-traffic regime, observed each Monday before the price is set
        "traffic_levels": ["low", "normal", "high"],
        "traffic_multipliers": [0.75, 1.0, 1.25],
        "traffic_transition": [[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]],
        # Opening stock is uncertain: 60%-160% of expected season demand at list price
        "initial_inventory_ratio": [0.6, 1.6],
        "data_summary": {"raw_lines": n_raw, "clean_uk_lines": int(len(df)),
                         "product_lines": int(len(x)), "product_units": int(x.Quantity.sum()),
                         "product_revenue_gbp": round(float(x.Revenue.sum()), 2),
                         "season_units": int(season.units.sum())},
    }
    with open(os.path.join(args.out, "demand_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    print(f"Product {args.stock_code}: {desc}")
    print(f"  list price GBP {list_price:.2f}, {len(x):,} order lines, {int(x.Quantity.sum()):,} units in the data")
    print(f"  season {SEASON_START}..{SEASON_END}: {len(season)} weeks, {int(season.units.sum()):,} units sold")
    print(f"  elasticity estimate {beta:.2f} (s.e. {se:.2f}, {n_days} days) -> used {elasticity:.2f}")
    print(f"  base weekly demand at list price: {[round(v) for v in base.values]}")
    print(f"  expected season demand at list price: {base.sum():,.0f} units; NB shape k = {k:.1f}")
    print(f"Wrote {args.out}/weekly_sales.csv and demand_params.json")


if __name__ == "__main__":
    main()
