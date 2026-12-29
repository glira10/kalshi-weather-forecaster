from datetime import date

import pytest

from kalshi_weather.brackets import (bracket_probability, find_opportunities, parse_market,
                                     taker_fee)
from kalshi_weather.kalshi import event_ticker

# Shapes copied from Kalshi's GET /markets response for KXHIGHNY-26DEC30.
MARKETS = [
    {"ticker": "KXHIGHNY-26DEC30-T40", "strike_type": "less", "cap_strike": 40,
     "yes_sub_title": "39° or below", "yes_ask_dollars": "0.0100", "no_ask_dollars": "1.0000"},
    {"ticker": "KXHIGHNY-26DEC30-B40.5", "strike_type": "between", "floor_strike": 40,
     "cap_strike": 41, "yes_sub_title": "40° to 41°", "yes_ask_dollars": "0.0900", "no_ask_dollars": "0.9200"},
    {"ticker": "KXHIGHNY-26DEC30-B42.5", "strike_type": "between", "floor_strike": 42,
     "cap_strike": 43, "yes_sub_title": "42° to 43°", "yes_ask_dollars": "0.3500", "no_ask_dollars": "0.6600"},
    {"ticker": "KXHIGHNY-26DEC30-B44.5", "strike_type": "between", "floor_strike": 44,
     "cap_strike": 45, "yes_sub_title": "44° to 45°", "yes_ask_dollars": "0.5300", "no_ask_dollars": "0.5000"},
    {"ticker": "KXHIGHNY-26DEC30-B46.5", "strike_type": "between", "floor_strike": 46,
     "cap_strike": 47, "yes_sub_title": "46° to 47°", "yes_ask_dollars": "0.0500", "no_ask_dollars": "0.9600"},
    {"ticker": "KXHIGHNY-26DEC30-T47", "strike_type": "greater", "floor_strike": 47,
     "yes_sub_title": "48° or above", "yes_ask_dollars": "0.0100", "no_ask_dollars": "1.0000"},
]


def test_parse_market_edges():
    b = {m["ticker"]: parse_market(m) for m in MARKETS}
    assert (b["KXHIGHNY-26DEC30-T40"].lo, b["KXHIGHNY-26DEC30-T40"].hi) == (None, 39)
    assert (b["KXHIGHNY-26DEC30-B46.5"].lo, b["KXHIGHNY-26DEC30-B46.5"].hi) == (46, 47)
    assert (b["KXHIGHNY-26DEC30-T47"].lo, b["KXHIGHNY-26DEC30-T47"].hi) == (48, None)
    assert b["KXHIGHNY-26DEC30-T47"].no_ask is None          # $1.00 is not a real price


@pytest.mark.parametrize("mu,sigma", [(44.0, 3.0), (30.0, 5.0), (52.3, 1.5)])
def test_brackets_cover_every_outcome(mu, sigma):
    total = sum(bracket_probability(b.lo, b.hi, mu, sigma) for b in map(parse_market, MARKETS))
    assert total == pytest.approx(1.0, abs=1e-9)


def test_fee_rounds_up_to_a_cent():
    assert taker_fee(0.50) == 0.02      # 0.07 * 0.5 * 0.5 = 0.0175 -> 0.02
    assert taker_fee(0.05) == 0.01


def test_opportunities_need_an_edge():
    brackets = [parse_market(m) for m in MARKETS]
    # A confident forecast of 44.5 makes "44 to 45" cheap at 0.53 and its NO side expensive.
    opps = find_opportunities(brackets, mu=44.5, sigma=0.8, min_edge=0.05)
    assert opps and opps[0].ticker == "KXHIGHNY-26DEC30-B44.5" and opps[0].side == "yes"
    assert all(o.edge >= 0.05 for o in opps)


def test_fairly_priced_market_has_no_edge():
    brackets = [parse_market(m) for m in MARKETS]
    for b in brackets:                                # price every side at the model's own odds
        p = bracket_probability(b.lo, b.hi, 44.0, 3.0)
        b.yes_ask, b.no_ask = min(p + 0.01, 0.99), min(1 - p + 0.01, 0.99)
    assert find_opportunities(brackets, mu=44.0, sigma=3.0, min_edge=0.0) == []


def test_event_ticker_format():
    assert event_ticker("KXHIGHNY", date(2026, 12, 30)) == "KXHIGHNY-26DEC30"
    assert event_ticker("KXHIGHAUS", date(2027, 1, 5)) == "KXHIGHAUS-27JAN05"


def test_penny_long_shots_are_skipped():
    brackets = [parse_market(m) for m in MARKETS]
    # A wide forecast gives the "48 or above" tail real probability, but it trades at 1 cent.
    opps = find_opportunities(brackets, mu=46.0, sigma=7.0, min_edge=0.0)
    assert all(o.price >= 0.05 for o in opps)
    assert "KXHIGHNY-26DEC30-T47" not in {o.ticker for o in opps if o.side == "yes"}
