"""Turning a forecast into probabilities for Kalshi's temperature brackets.

The forecast is treated as a normal distribution (mean = predicted high,
spread = the model's typical error for that month), and the official high
is a whole number of degrees, so each bracket's chance is the probability
mass between its edges +/- 0.5 deg F.
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class Bracket:
    ticker: str
    label: str
    lo: Optional[int]       # lowest whole-degree high that resolves YES (None = no floor)
    hi: Optional[int]       # highest whole-degree high that resolves YES (None = no cap)
    yes_ask: Optional[float] = None
    no_ask: Optional[float] = None


def _price(value):
    try:
        p = float(value)
    except (TypeError, ValueError):
        return None
    return p if 0 < p < 1 else None


def parse_market(m):
    """Build a Bracket from one market in Kalshi's GET /markets response."""
    kind = m.get("strike_type")
    if kind == "greater":           # "48 or above" has floor_strike 47
        lo, hi = int(m["floor_strike"]) + 1, None
    elif kind == "less":            # "39 or below" has cap_strike 40
        lo, hi = None, int(m["cap_strike"]) - 1
    elif kind == "between":         # "46 to 47" has floor 46, cap 47
        lo, hi = int(m["floor_strike"]), int(m["cap_strike"])
    else:
        raise ValueError(f"Unexpected strike_type {kind!r} for {m.get('ticker')}")
    return Bracket(m["ticker"], m.get("yes_sub_title") or m["ticker"], lo, hi,
                   _price(m.get("yes_ask_dollars")), _price(m.get("no_ask_dollars")))


def _cdf(x, mu, sigma):
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))


def bracket_probability(lo, hi, mu, sigma):
    upper = 1.0 if hi is None else _cdf(hi + 0.5, mu, sigma)
    lower = 0.0 if lo is None else _cdf(lo - 0.5, mu, sigma)
    return max(0.0, upper - lower)


def taker_fee(price, fee_rate=0.07):
    """Approximate Kalshi taker fee per contract: rate * P * (1 - P), rounded up to a cent."""
    return math.ceil(fee_rate * price * (1 - price) * 100 - 1e-9) / 100


@dataclass
class Opportunity:
    ticker: str
    label: str
    side: str          # "yes" or "no"
    price: float       # what one contract costs at the current ask
    prob: float        # model's chance that this side wins
    edge: float        # expected profit per contract after fees


def find_opportunities(brackets, mu, sigma, min_edge=0.05, fee_rate=0.07,
                       min_price=0.05, max_price=0.95):
    """Every YES or NO purchase whose expected value beats min_edge, best first.

    Prices below min_price or above max_price are skipped: at 1-4 cents the market
    is close to certain, and the model's tails are too wide to argue with that.
    """
    found = []
    for b in brackets:
        p_yes = bracket_probability(b.lo, b.hi, mu, sigma)
        for side, prob, price in (("yes", p_yes, b.yes_ask), ("no", 1 - p_yes, b.no_ask)):
            if price is None or not (min_price <= price <= max_price):
                continue
            edge = prob - price - taker_fee(price, fee_rate)
            if edge >= min_edge:
                found.append(Opportunity(b.ticker, b.label, side, price, prob, edge))
    return sorted(found, key=lambda o: o.edge, reverse=True)
