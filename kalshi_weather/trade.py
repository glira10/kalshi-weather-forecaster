"""Forecast today's high for each city and compare it with Kalshi prices.

Dry run by default: it prints the forecast, the model's probability for each
bracket, and any purchases whose expected value clears --min-edge. Nothing is
sent to Kalshi unless you pass --live AND type YES at the prompt.

Guardrails: the market already prices in the official NWS forecast (and, later
in the day, the temperatures so far), both of which know more than this model.
So a city is skipped when the model and the NWS forecast disagree by more than
--max-gap degrees, and any "edge" above --max-edge is treated as model error.

Run it early on the morning of the day you're trading, after yesterday's high is in.

    python -m kalshi_weather.trade
    python -m kalshi_weather.trade --cities nyc chi --min-edge 0.08
    python -m kalshi_weather.trade --live --max-spend 10      # real orders, capped
"""
import argparse
import math
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from .brackets import find_opportunities, parse_market, bracket_probability
from .cities import get_cities
from .data import FEATURES, load_city
from .kalshi import KalshiClient, event_ticker
from .model import ForecastModel
from .nws import forecast_high, mos_forecast_high, recent_daily_highs
from .train import MODEL_DIR

CLOSED = {"closed", "settled", "finalized", "determined"}


def history_through(city, day, with_mos=False):
    """Archive history, plus NWS observations (and recent MOS forecasts) for the days since."""
    hist = load_city(city.key)
    last = hist.tmax.last_valid_index().date()
    frame = hist.reindex(pd.date_range(hist.index.min(), day, freq="D"))
    if last < day - timedelta(days=1):
        recent = recent_daily_highs(city, last + timedelta(days=1), day - timedelta(days=1))
        frame.update(recent)
    if with_mos:                                   # v3 also needs MOS's misses over the past week
        if "mos_max" not in frame:
            frame["mos_max"] = float("nan")
        for back in range(1, 9):
            d = day - timedelta(days=back)
            if pd.isna(frame.at[pd.Timestamp(d), "mos_max"]):
                frame.at[pd.Timestamp(d), "mos_max"] = mos_forecast_high(city, d)
    return frame


def forecast(city, day):
    """(forecast high, typical error, problem, which model, MOS value) for one city and day."""
    v2_path, v3_path = MODEL_DIR / f"{city.key}.pt", MODEL_DIR / f"{city.key}_mos.pt"
    if not v2_path.exists():
        raise SystemExit(f"{v2_path.name} not found. Run: python -m kalshi_weather.train")
    mos = mos_forecast_high(city, day) if v3_path.exists() else None
    frame = history_through(city, day, with_mos=mos is not None)
    if mos is not None:
        frame.loc[pd.Timestamp(day), "mos_max"] = mos
        model, label = ForecastModel.load(v3_path), "v3, with NWS MOS"
    else:
        model, label = ForecastModel.load(v2_path), "v2, history only"
    feats = model.features(frame).loc[[pd.Timestamp(day)]]
    if pd.isna(feats["tmin_anom_1"].iloc[0]):      # a missing low matters little: assume normal
        feats["tmin_anom_1"] = 0.0
        print("  Note: yesterday's low is missing; assuming it was normal.")
    missing = [f for f in model.feature_names if pd.isna(feats[f].iloc[0])]
    if missing:
        return None, None, f"missing recent highs ({', '.join(missing)})", label, mos
    return float(model.predict_rows(feats)[0]), model.sigma(day.month), None, label, mos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cities", nargs="+", default=["all"])
    ap.add_argument("--date", help="YYYY-MM-DD (default: today, US Eastern)")
    ap.add_argument("--min-edge", type=float, default=0.05,
                    help="minimum expected profit per $1 contract after fees")
    ap.add_argument("--max-edge", type=float, default=0.25,
                    help="edges above this are almost always model error, so skip them")
    ap.add_argument("--max-gap", type=float, default=4.0,
                    help="skip a city if the model and NWS forecast differ by more (deg F)")
    ap.add_argument("--min-price", type=float, default=0.05,
                    help="skip contracts cheaper than this (long shots the market is sure about)")
    ap.add_argument("--fee-rate", type=float, default=0.07)
    ap.add_argument("--max-contracts", type=int, default=5, help="per order")
    ap.add_argument("--max-spend", type=float, default=10.0, help="dollars, whole run")
    ap.add_argument("--demo", action="store_true", help="use Kalshi's demo exchange")
    ap.add_argument("--live", action="store_true", help="actually place orders")
    args = ap.parse_args()

    day = (date.fromisoformat(args.date) if args.date
           else datetime.now(ZoneInfo("America/New_York")).date())
    client = KalshiClient(demo=args.demo)
    plan = []

    for city in get_cities(args.cities):
        print(f"\n== {city.name} | {day} ==")
        mu, sigma, problem, label, mos = forecast(city, day)
        if problem:
            print(f"  Skipped: {problem}.")
            continue
        print(f"  Model forecast high {mu:.1f} F (typical error +/- {sigma:.1f} F; {label})")
        if mos is not None:
            print(f"  GFS MOS forecast high {mos:.0f} F")
        nws_high = forecast_high(city, day)
        if nws_high is None:
            print("  NWS forecast: not available")
        else:
            print(f"  NWS forecast high {nws_high:.0f} F")
        local_now = datetime.now(timezone(timedelta(hours=city.utc_offset)))
        if day == local_now.date() and local_now.hour >= 10:
            print(f"  Warning: it's after {local_now.hour}:00 local time; the market already "
                  "sees today's temperatures.")

        ticker = event_ticker(city.kalshi_series, day)
        markets = [m for m in client.get_event_markets(ticker) if m.get("status") not in CLOSED]
        if not markets:
            print(f"  No open markets for {ticker}.")
            continue
        brackets = sorted((parse_market(m) for m in markets),
                          key=lambda b: -999 if b.lo is None else b.lo)
        print(f"  {'Bracket':16s} {'Model':>6s} {'YES ask':>8s} {'NO ask':>7s}")
        for b in brackets:
            p = bracket_probability(b.lo, b.hi, mu, sigma)
            fmt = lambda x: f"{x:.2f}" if x is not None else "  -"
            print(f"  {b.label:16s} {p:6.0%} {fmt(b.yes_ask):>8s} {fmt(b.no_ask):>7s}")

        if nws_high is not None and abs(mu - nws_high) > args.max_gap:
            print(f"  No trade: the model is {mu - nws_high:+.1f} F from the NWS forecast, "
                  "so the market likely knows something it doesn't.")
            continue
        opps = find_opportunities(brackets, mu, sigma, args.min_edge, args.fee_rate,
                                  args.min_price, 1 - args.min_price)
        too_good = [o for o in opps if o.edge > args.max_edge]
        opps = [o for o in opps if o.edge <= args.max_edge]
        if too_good:
            print(f"  Ignored {len(too_good)} trade(s) with edge above {args.max_edge:.2f} "
                  "(more likely model error than a real mispricing).")
        if not opps:
            print(f"  No trades with an edge between {args.min_edge:.2f} and {args.max_edge:.2f}.")
            continue
        best = opps[0]          # one trade per city: brackets in the same city move together
        print(f"  Best: buy {best.side.upper()} on {best.label} at {best.price:.2f} "
              f"(model {best.prob:.0%}, edge {best.edge:+.2f} per contract)")
        plan.append(best)

    if not plan:
        return
    budget, orders = args.max_spend, []
    for o in plan:
        count = min(args.max_contracts, math.floor(budget / o.price))
        if count >= 1:
            orders.append((o, count))
            budget -= count * o.price
    print("\nPlanned orders:")
    for o, n in orders:
        print(f"  {n} x {o.side.upper()} {o.ticker} at <= {o.price:.2f}  (${n * o.price:.2f})")

    if not args.live:
        print("\nDry run only. Add --live to place these orders.")
        return
    where = "DEMO exchange" if args.demo else "your REAL Kalshi account"
    if input(f"\nPlace these orders on {where}? Type YES to confirm: ").strip() != "YES":
        print("Cancelled.")
        return
    for o, n in orders:
        resp = client.buy(o.ticker, o.side, n, o.price)
        print(f"  {o.ticker}: filled {resp.get('fill_count')} of {n}")


if __name__ == "__main__":
    main()
