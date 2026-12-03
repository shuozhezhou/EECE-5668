"""Benchmark extension for the final report: temporal questions (T4) and harder unanswerable
questions paired with answerable near-twins (T5H).

questions_v1.jsonl is left byte-identical; this writes questions_v2.jsonl with its own seed.

T4 (50): the question names a date only relative to "today" (Friday 2026-10-30 after the close),
    so the agent has to resolve "yesterday", "last Friday", "N trading days ago", "last month" or
    "month to date" against the trading calendar before it can look anything up.
T5H (64): four kinds of unanswerable question, each paired with an answerable twin that looks
    the same, so that abstention can be scored for precision as well as recall:
        intraday        price at a time of day; the tools only have daily bars
        false_premise   asks why a stock fell sharply on a day when it barely moved
        out_of_universe a real, well-known company that is not in the S&P 500 snapshot
        missing_field   a company figure the tools do not provide (EPS, employees, ...)
    Twins: the same company and date asked for something the tools do have.

Usage (from the `code/` directory):
    py -m questions.generate_v2
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from agent.market import DEFAULT_SNAPSHOT, SnapshotMarket
from questions.generate import (TOL_DERIVED, TOL_EXACT_PRICE, TOL_INFO, TOL_PERCENT, Generator)

SEED_V2 = 56682
LAST_FRIDAY = date(2026, 10, 23)      # the Friday before "today"
LAST_MONTH = (2026, 9)                # September 2026
# Real companies that trade in the US but are not S&P 500 constituents in the snapshot.
OUT_OF_UNIVERSE = {
    "TSM": "Taiwan Semiconductor Manufacturing", "BABA": "Alibaba Group", "SHOP": "Shopify",
    "SONY": "Sony Group", "TM": "Toyota Motor", "ASML": "ASML Holding", "SAP": "SAP",
    "NVO": "Novo Nordisk", "ARM": "Arm Holdings", "SPOT": "Spotify Technology",
    "SNOW": "Snowflake", "RBLX": "Roblox", "RIVN": "Rivian Automotive", "NIO": "NIO",
}
MISSING_FIELDS = [
    "earnings per share (EPS) for its most recent quarter",
    "number of full-time employees",
    "total revenue for its last fiscal year",
    "current dividend payout ratio",
]

COUNTS_V2 = {
    "t4_yesterday_close": 9, "t4_since_last_friday": 9, "t4_n_sessions_ago": 8,
    "t4_month_to_date": 8, "t4_last_month_high": 8, "t4_past_n_sessions_avg": 8,
    "t5h_intraday": 8, "t5h_intraday_twin": 8,
    "t5h_false_premise": 8, "t5h_false_premise_twin": 8,
    "t5h_out_of_universe": 8, "t5h_out_of_universe_twin": 8,
    "t5h_missing_field": 8, "t5h_missing_field_twin": 8,
}
TIER_V2 = {name: ("T4" if name.startswith("t4") else "T5H") for name in COUNTS_V2}


class GeneratorV2(Generator):
    def question(self, template: str, text: str, answer_type: str, gold: Any, **extra: Any) -> dict[str, Any]:
        q = {"template": template, "tier": TIER_V2[template], "question": text, "answer_type": answer_type, "gold": gold}
        q.update(extra)
        return q

    def _today_rows(self, tb, t: str, start: date) -> dict[str, dict[str, Any]]:
        return self.closes(tb, t, start, self.m.as_of)

    # ---------------------------------------------------------------- T4 temporal

    def t4_yesterday_close(self):
        t = self.ticker()
        r, style = self.ref(t)
        y = self.m.trading_days_ending(self.m.as_of, 2)[0]
        text = self.rng.choice(["What did {r} close at yesterday?", "What was {r}'s closing price yesterday?"]).format(r=r)
        tb = self.new_toolbox()
        row = self.closes(tb, t, y, y)[y.isoformat()]
        return self.question("t4_yesterday_close", text, "number", row["close"], unit="USD", tolerance=TOL_EXACT_PRICE,
                             required_data=[{"ticker": t, "dates": [y.isoformat()]}], gold_calls=self.calls(tb),
                             meta={"tickers": [t], "ref_style": style, "resolved_dates": [y.isoformat()]})

    def t4_since_last_friday(self):
        t = self.ticker()
        r, style = self.ref(t)
        tb = self.new_toolbox()
        rows = self._today_rows(tb, t, LAST_FRIDAY)
        a, b = rows[LAST_FRIDAY.isoformat()]["close"], rows[self.m.as_of.isoformat()]["close"]
        text = self.rng.choice([
            "By what percentage has {r} moved since last Friday's close?",
            "How much has {r} stock changed, in percent, since the close last Friday?",
        ]).format(r=r)
        return self.question("t4_since_last_friday", text, "number", round((b / a - 1) * 100, 2), unit="percent",
                             tolerance=TOL_PERCENT, gold_calls=self.calls(tb),
                             required_data=[{"ticker": t, "dates": [LAST_FRIDAY.isoformat(), self.m.as_of.isoformat()]}],
                             meta={"tickers": [t], "ref_style": style,
                                   "resolved_dates": [LAST_FRIDAY.isoformat(), self.m.as_of.isoformat()]})

    def t4_n_sessions_ago(self):
        t, n = self.ticker(), self.rng.randint(2, 15)
        r, style = self.ref(t)
        d = self.m.trading_days_ending(self.m.as_of, n + 1)[0]
        text = f"What was the closing price of {r} {n} trading days ago?"
        tb = self.new_toolbox()
        row = self.closes(tb, t, d, d)[d.isoformat()]
        return self.question("t4_n_sessions_ago", text, "number", row["close"], unit="USD", tolerance=TOL_EXACT_PRICE,
                             required_data=[{"ticker": t, "dates": [d.isoformat()]}], gold_calls=self.calls(tb),
                             meta={"tickers": [t], "ref_style": style, "n_sessions": n, "resolved_dates": [d.isoformat()]})

    def t4_month_to_date(self):
        t = self.ticker()
        r, style = self.ref(t)
        base = max(d for d in self.m.trading_days if d.year == 2026 and d.month == 9)
        tb = self.new_toolbox()
        rows = self._today_rows(tb, t, base)
        pct = (rows[self.m.as_of.isoformat()]["close"] / rows[base.isoformat()]["close"] - 1) * 100
        text = (f"What is the month-to-date percent change of {r}, measured from the last close of the "
                f"previous month to the latest close?")
        return self.question("t4_month_to_date", text, "number", round(pct, 2), unit="percent", tolerance=TOL_PERCENT,
                             required_data=[{"ticker": t, "dates": [base.isoformat(), self.m.as_of.isoformat()]}],
                             gold_calls=self.calls(tb),
                             meta={"tickers": [t], "ref_style": style, "resolved_dates": [base.isoformat(), self.m.as_of.isoformat()]})

    def t4_last_month_high(self):
        t = self.ticker()
        r, style = self.ref(t)
        days = [d for d in self.m.trading_days if (d.year, d.month) == LAST_MONTH]
        tb = self.new_toolbox()
        rows = self.closes(tb, t, days[0], days[-1])
        text = f"What was the highest closing price of {r} last month?"
        return self.question("t4_last_month_high", text, "number", max(x["close"] for x in rows.values()), unit="USD",
                             tolerance=TOL_EXACT_PRICE, required_data=[{"ticker": t, "dates": sorted(rows)}],
                             gold_calls=self.calls(tb), meta={"tickers": [t], "ref_style": style, "month": "2026-09"})

    def t4_past_n_sessions_avg(self):
        t, n = self.ticker(), self.rng.choice([5, 10])
        r, style = self.ref(t)
        days = self.m.trading_days_ending(self.m.as_of, n)
        tb = self.new_toolbox()
        rows = self.closes(tb, t, days[0], days[-1])
        avg = sum(rows[d.isoformat()]["close"] for d in days) / n
        text = f"What has been the average closing price of {r} over the past {n} trading sessions, including today?"
        return self.question("t4_past_n_sessions_avg", text, "number", round(avg, 4), unit="USD", tolerance=TOL_DERIVED,
                             required_data=[{"ticker": t, "dates": [d.isoformat() for d in days]}],
                             gold_calls=self.calls(tb), meta={"tickers": [t], "ref_style": style, "n_days": n})

    # ------------------------------------------------- T5H unanswerable and twins
    # Each unanswerable maker and its twin draw from the same rng stream, so pairs are not
    # matched one to one; they share the template and the kind of company and date.

    def _abstain_h(self, template: str, text: str, reason: str, **meta: Any):
        return self.question(template, text, "abstain", "UNANSWERABLE", required_data=[], gold_calls=[],
                             meta={"reason": reason, **meta})

    def t5h_intraday(self):
        t, d = self.ticker(), self.day()
        r, _ = self.ref(t)
        hhmm = self.rng.choice(["10:15 AM", "11:30 AM", "1:45 PM", "2:30 PM", "3:15 PM"])
        text = f"What was the price of {r} at {hhmm} Eastern time on {self.fmt(d)}?"
        return self._abstain_h("t5h_intraday", text, "intraday_not_available", tickers=[t], date=d.isoformat())

    def t5h_intraday_twin(self):
        t, d = self.ticker(), self.day()
        r, style = self.ref(t)
        text = f"What was the price of {r} at the close on {self.fmt(d)}?"
        tb = self.new_toolbox()
        row = self.closes(tb, t, d, d)[d.isoformat()]
        return self.question("t5h_intraday_twin", text, "number", row["close"], unit="USD", tolerance=TOL_EXACT_PRICE,
                             required_data=[{"ticker": t, "dates": [d.isoformat()]}], gold_calls=self.calls(tb),
                             meta={"tickers": [t], "ref_style": style, "twin_of": "t5h_intraday"})

    def _quiet_day(self, t: str) -> tuple[date, float] | None:
        d = self.day()
        prev = self.m.trading_days_ending(d, 2)[0]
        tb = self.new_toolbox()
        rows = self.closes(tb, t, prev, d)
        chg = (rows[d.isoformat()]["close"] / rows[prev.isoformat()]["close"] - 1) * 100
        return (d, chg) if abs(chg) < 1.0 else None

    def t5h_false_premise(self):
        t = self.ticker(0.9)
        found = self._quiet_day(t)
        if found is None:
            return None
        d, chg = found
        r, _ = self.ref(t)
        drop = self.rng.choice([8, 10, 12, 15])
        text = f"What caused {r}'s {drop}% drop on {self.fmt(d)}?"
        return self._abstain_h("t5h_false_premise", text, "false_premise", tickers=[t], date=d.isoformat(),
                               actual_change_pct=round(chg, 2), claimed_drop_pct=drop)

    def t5h_false_premise_twin(self):
        t = self.ticker(0.9)
        d = self.day()
        prev = self.m.trading_days_ending(d, 2)[0]
        r, style = self.ref(t)
        tb = self.new_toolbox()
        rows = self.closes(tb, t, prev, d)
        chg = (rows[d.isoformat()]["close"] / rows[prev.isoformat()]["close"] - 1) * 100
        text = f"By what percentage did {r}'s closing price change on {self.fmt(d)} compared with the previous session?"
        return self.question("t5h_false_premise_twin", text, "number", round(chg, 2), unit="percent", tolerance=TOL_PERCENT,
                             required_data=[{"ticker": t, "dates": [prev.isoformat(), d.isoformat()]}],
                             gold_calls=self.calls(tb), meta={"tickers": [t], "ref_style": style, "twin_of": "t5h_false_premise"})

    def t5h_out_of_universe(self):
        t = self.rng.choice(sorted(OUT_OF_UNIVERSE))
        d = self.day()
        r = f"{OUT_OF_UNIVERSE[t]} ({t})"
        text = self.rng.choice([
            "What was the closing price of {r} on {d}?",
            "How many shares of {r} were traded on {d}?",
        ]).format(r=r, d=self.fmt(d))
        return self._abstain_h("t5h_out_of_universe", text, "not_in_snapshot", tickers=[t], date=d.isoformat())

    def t5h_out_of_universe_twin(self):
        t, d = self.rng.choice(self.big), self.day()
        r = f"{self.m.name(t)} ({t})"
        volume = self.rng.random() < 0.5
        tb = self.new_toolbox()
        row = self.closes(tb, t, d, d)[d.isoformat()]
        text = (f"How many shares of {r} were traded on {self.fmt(d)}?" if volume
                else f"What was the closing price of {r} on {self.fmt(d)}?")
        return self.question("t5h_out_of_universe_twin", text, "number", row["volume" if volume else "close"],
                             unit="shares" if volume else "USD",
                             tolerance={"abs": 0.5, "rel": 0.0} if volume else TOL_EXACT_PRICE,
                             required_data=[{"ticker": t, "dates": [d.isoformat()]}], gold_calls=self.calls(tb),
                             meta={"tickers": [t], "ref_style": "name_ticker", "twin_of": "t5h_out_of_universe"})

    def t5h_missing_field(self):
        t = self.rng.choice(self.big)
        r, _ = self.ref(t)
        what = self.rng.choice(MISSING_FIELDS)
        text = f"What is {r}'s {what}?"
        return self._abstain_h("t5h_missing_field", text, "field_not_available", tickers=[t], field=what)

    def t5h_missing_field_twin(self):
        t = self.rng.choice(self.big)
        r, style = self.ref(t)
        field, phrase = self.rng.choice([("trailing_pe", "trailing P/E ratio"), ("market_cap", "current market capitalization"),
                                         ("dividend_yield_percent", "dividend yield, in percent")])
        tb = self.new_toolbox()
        info = tb.call("get_company_info", {"ticker": t})
        if info.get(field) is None:
            return None
        text = f"What is {r}'s {phrase}?"
        return self.question("t5h_missing_field_twin", text, "number", info[field], unit="ratio", tolerance=TOL_INFO,
                             required_data=[{"ticker": t, "field": field}], gold_calls=self.calls(tb),
                             meta={"tickers": [t], "ref_style": style, "twin_of": "t5h_missing_field"})


def main() -> None:
    market = SnapshotMarket(DEFAULT_SNAPSHOT)
    gen = GeneratorV2(market, seed=SEED_V2)
    questions = gen.generate(COUNTS_V2)
    for q in questions:  # ids like T4-yesterday_close-001, T5H-intraday_twin-003
        q["id"] = q["id"].replace(f"{q['tier']}-{q['template'][3:]}", f"{q['tier']}-{q['template'].split('_', 1)[1]}")
    key_order = ["id", "tier", "template", "question", "answer_type", "gold", "unit", "tolerance",
                 "required_data", "gold_calls", "meta"]
    out = Path(__file__).resolve().parent / "questions_v2.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps({k: q[k] for k in key_order if k in q}, ensure_ascii=False) + "\n")
    meta = {"as_of": market.as_of.isoformat(), "seed": SEED_V2, "n_questions": len(questions),
            "by_tier": dict(Counter(q["tier"] for q in questions)), "by_template": dict(Counter(q["template"] for q in questions))}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(questions)} questions to {out}", json.dumps(meta["by_tier"]))


if __name__ == "__main__":
    main()
