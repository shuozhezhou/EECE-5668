"""Evidence-level grounding: did the final answer come from the right evidence?

Value-level grounding (metrics.grounding) only asks whether a number appears somewhere in a tool
output. That misses answers whose value is real but belongs to the wrong field or date, and it
cannot credit a correctly derived value. Here every answered T1-T3 question gets one label, by
recomputing the question's operation over the data the agent actually retrieved:

    right_evidence     the answer equals the operation over the required (ticker, date, field)
                       data, all of which the agent retrieved
    no_evidence        the answer is right, but the agent never retrieved the data it depends on
    wrong_field        the operation over the right tickers and dates, but another price field
                       (e.g. the day's low reported as the close)
    wrong_window       the operation over the right ticker and field, but over the dates the agent
                       fetched instead of the required ones (e.g. calendar days for trading days)
    wrong_date         a lookup answered with the right field of the right ticker on another day
    wrong_entity       the right field and date of another ticker
    wrong_selection    a ticker or date pick that contradicts the agent's own complete data
    miscomputed        the agent retrieved all required data, but the answer matches none of the
                       above (arithmetic or formula error)
    python_output      matches a number printed by python_exec, and none of the above
    copied_value       equals some other number in a tool output
    ungrounded         none of the above

Only the tool log is used, never the gold answer, except to decide right_evidence vs no_evidence.
"""

from __future__ import annotations

from statistics import mean
from typing import Any, Callable

from agent.answers import numbers_in_text
from agent.market import normalize_ticker

PRICE_FIELDS = ("open", "high", "low", "close", "volume")

# template -> (field, operation). The field may come from the question's meta (t1_high_low).
SPECS: dict[str, tuple[str, str]] = {
    "t1_close": ("close", "value"), "t1_high_low": ("meta", "value"), "t1_volume": ("volume", "value"),
    "t1_latest_close": ("close", "value"), "t1_market_cap": ("market_cap", "info"), "t1_pe": ("trailing_pe", "info"),
    "t2_close_diff": ("close", "diff"), "t2_return_gap": ("close", "return_gap"),
    "t3_pct_change": ("close", "pct_change"), "t3_avg_close": ("close", "mean"),
    "t3_max_close": ("close", "max"), "t3_total_volume": ("volume", "sum"),
    "t2_best_return": ("close", "pick_return"), "t2_higher_close": ("close", "pick_max"),
    "t2_most_volume": ("volume", "pick_max"), "t3_min_close_date": ("close", "pick_min_date"),
    # questions_v2: temporal questions and the answerable twins of the hard unanswerables
    "t4_yesterday_close": ("close", "value"), "t4_since_last_friday": ("close", "pct_change"),
    "t4_n_sessions_ago": ("close", "value"), "t4_month_to_date": ("close", "pct_change"),
    "t4_last_month_high": ("close", "max"), "t4_past_n_sessions_avg": ("close", "mean"),
    "t5h_intraday_twin": ("close", "value"), "t5h_false_premise_twin": ("close", "pct_change"),
    "t5h_out_of_universe_twin": ("unit", "value"), "t5h_missing_field_twin": ("required", "info"),
}
LABELS = ("right_evidence", "no_evidence", "wrong_field", "wrong_window", "wrong_date", "wrong_entity",
          "wrong_selection", "miscomputed", "python_output", "copied_value", "ungrounded")


class Evidence:
    """Everything the agent retrieved, indexed by (ticker, date) and ticker."""

    def __init__(self, tool_log: list[dict[str, Any]]):
        self.rows: dict[tuple[str, str], dict[str, float]] = {}
        self.info: dict[str, dict[str, Any]] = {}
        self.python: list[float] = []
        self.all_values: list[float] = []
        for call in tool_log:
            res = call.get("result")
            if not isinstance(res, dict) or "error" in res:
                continue
            if call["tool"] == "python_exec":
                self.python += [n["value"] for n in numbers_in_text(res.get("stdout", ""))]
                continue
            t = normalize_ticker(res.get("ticker", ""))
            rows = res.get("rows", []) if call["tool"] == "get_price_history" else ([res] if "date" in res else [])
            for r in rows:
                self.rows[(t, r["date"])] = {f: float(r[f]) for f in PRICE_FIELDS if r.get(f) is not None}
            if call["tool"] == "get_company_info":
                self.info[t] = res
            self.all_values += [float(v) for v in _numbers(res)]

    def value(self, ticker: str, day: str, field: str) -> float | None:
        return self.rows.get((ticker, day), {}).get(field)

    def series(self, ticker: str, days: list[str], field: str) -> list[float] | None:
        """The field on each day, or None if any day is missing."""
        vals = [self.value(ticker, d, field) for d in days]
        return None if any(v is None for v in vals) else vals

    def days_of(self, ticker: str) -> list[str]:
        return sorted(d for (t, d) in self.rows if t == ticker)


def _numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [obj]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _numbers(v)]
    return []


def _ret(closes: list[float]) -> float:
    return (closes[-1] / closes[0] - 1) * 100


# Operations over per-ticker value lists (each list in date order).
NUMERIC_OPS: dict[str, Callable[[list[list[float]]], float]] = {
    "value": lambda s: s[0][0],
    "diff": lambda s: abs(s[0][0] - s[1][0]),
    "return_gap": lambda s: abs(_ret(s[0]) - _ret(s[1])),
    "pct_change": lambda s: _ret(s[0]),
    "mean": lambda s: mean(s[0]),
    "max": lambda s: max(s[0]),
    "sum": lambda s: sum(s[0]),
}


def _close(a: float, b: float, width: float) -> bool:
    return abs(a - b) <= width + 1e-9


def evidence_label(question: dict[str, Any], trace: dict[str, Any], graded: dict[str, Any],
                   tol_width: float | None) -> str | None:
    """One label per answered T1-T3 question (None for T5, abstentions and missing answers)."""
    spec = SPECS.get(question["template"])
    if spec is None or graded["abstained"] or graded["parsed"] is None:
        return None
    field, op = spec
    if field == "meta":
        field = question["meta"]["field"]
    elif field == "unit":
        field = "volume" if question.get("unit") == "shares" else "close"
    elif field == "required":
        field = question["required_data"][0]["field"]
    ev = Evidence(trace.get("tool_log", []))
    need = [(normalize_ticker(n["ticker"]), n.get("dates")) for n in question["required_data"]]
    answer = graded["parsed"]

    if op.startswith("pick"):
        return _pick_label(question, ev, need, field, op, answer, graded["correct"])

    if op == "info":
        t = need[0][0]
        got = ev.info.get(t, {}).get(field)
        width = tol_width or 0.0
        if got is not None and _close(answer, float(got), width):
            return "right_evidence"
        if graded["correct"]:
            return "no_evidence"
        return _fallback(answer, ev, width)

    width = max(tol_width or 0.0, 0.005 if field != "volume" else 0.5)
    fn = NUMERIC_OPS[op]
    required = [ev.series(t, days, field) for t, days in need]
    if all(s is not None for s in required) and _close(answer, fn(required), width):
        return "right_evidence"
    if graded["correct"]:
        return "no_evidence"
    # Same tickers and dates, another price field.
    for other in PRICE_FIELDS:
        if other == field:
            continue
        alt = [ev.series(t, days, other) for t, days in need]
        if all(s is not None for s in alt) and _close(answer, fn(alt), max(width, 0.005)):
            return "wrong_field"
    # Same ticker and field, but the agent's own window of dates.
    if op in ("mean", "max", "sum", "pct_change") and len(need) == 1:
        t, days = need[0]
        lo, hi = days[0], days[-1]
        fetched = ev.days_of(t)
        windows = [fetched, [d for d in fetched if lo <= d <= hi]]
        for w in windows:
            s = ev.series(t, w, field)
            if s and len(s) >= (2 if op == "pct_change" else 1) and w != days and _close(answer, fn([s]), width):
                return "wrong_window"
        # The agent fetched part of the ticker's range but not the required days: a window error,
        # even when it then also mis-averaged the rows it had.
        if required[0] is None and any(lo <= d <= hi or d in days for d in fetched):
            return "wrong_window"
    if op == "max" and required[0] is not None and any(_close(answer, v, width) for v in required[0]):
        return "wrong_selection"  # a value from the right series, but not the largest one
    if op == "value":
        t, days = need[0]
        if any(_close(answer, v, width) for (tt, d), row in ev.rows.items() if tt == t and d != days[0]
               for f, v in row.items() if f == field):
            return "wrong_date"
        if any(_close(answer, row.get(field, float("nan")), width) for (tt, d), row in ev.rows.items()
               if tt != t and d == days[0]):
            return "wrong_entity"
    if all(s is not None for s in required):
        return "miscomputed"
    return _fallback(answer, ev, width)


def _fallback(answer: float, ev: Evidence, width: float) -> str:
    if any(_close(answer, v, width) for v in ev.python):
        return "python_output"
    if any(_close(answer, v, width) for v in ev.all_values):
        return "copied_value"
    return "ungrounded"


def _pick_label(question: dict[str, Any], ev: Evidence, need: list, field: str, op: str,
                answer: Any, correct: bool) -> str:
    """Ticker or date picks: is the pick what the agent's own data implies?"""
    if op == "pick_min_date":
        t, days = need[0]
        s = ev.series(t, days, field)
        if s is None:
            return "no_evidence" if correct else "ungrounded"
        implied = days[s.index(min(s))]
        return "right_evidence" if answer == implied else "wrong_selection"
    series = {t: ev.series(t, days, field) for t, days in need}
    if any(v is None for v in series.values()):
        return "no_evidence" if correct else "ungrounded"
    if op == "pick_return":
        scores = {t: _ret(v) for t, v in series.items()}
        best = (min if question["meta"].get("direction") == "worst" else max)(scores, key=scores.get)
    else:
        best = max(series, key=lambda t: series[t][0])
    return "right_evidence" if normalize_ticker(str(answer)) == best else "wrong_selection"
