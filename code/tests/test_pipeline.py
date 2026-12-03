"""Offline end-to-end test of the agent loop and scoring, using scripted fake LLMs.

No GPU or network needed. Three fake models exercise the scoring paths:
    oracle   calls the canonical tools, then answers with the gold value
    stale    never calls tools and answers with a made-up number
    refuser  always answers UNANSWERABLE

Usage (from the `code/` directory):
    py tests/test_pipeline.py
"""

from __future__ import annotations

import json
from datetime import date
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.answers import grade, numbers_in_text, parse_date, parse_number  # noqa: E402
from agent.market import SnapshotMarket  # noqa: E402
from agent.tools import ToolBox  # noqa: E402
from agent.runner import run_episode  # noqa: E402
from eval.metrics import score_episode  # noqa: E402

CODE_DIR = Path(__file__).resolve().parents[1]


def response(content=None, tool_calls=None):
    msg = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=10, completion_tokens=5))


def tool_call(i, name, args):
    return NS(id=f"call_{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))


def format_gold(q):
    g = q["gold"]
    return f"{g:.4f}".rstrip("0").rstrip(".") if isinstance(g, float) else str(g)


class FakeClient:
    """Scripted stand-in for openai.OpenAI(...).chat.completions."""

    def __init__(self, behaviour, question):
        self.behaviour, self.q, self.turn = behaviour, question, 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.turn += 1
        q = self.q
        if self.behaviour == "refuser":
            return response("I can't help with that.\nFINAL ANSWER: UNANSWERABLE")
        if self.behaviour == "stale":
            return response("Based on my knowledge it was about 123.45.\nFINAL ANSWER: 123.45")
        # oracle
        if q["answer_type"] == "abstain":
            return response("That cannot be answered from the available data.\nFINAL ANSWER: UNANSWERABLE")
        if self.turn == 1 and "tools" in kwargs:
            calls = [tool_call(i, c["tool"], c["args"]) for i, c in enumerate(q["gold_calls"])]
            return response("", calls)
        return response(f"From the data, the answer is {format_gold(q)}.\nFINAL ANSWER: {format_gold(q)}")


def main() -> int:
    market = SnapshotMarket()
    names = {t: market.name(t) for t in market.tickers}
    questions = [json.loads(line) for line in open(CODE_DIR / "questions" / "questions_v1.jsonl", encoding="utf-8")]

    # Unit checks for the answer parser.
    assert parse_number("$1,234.56") == 1234.56
    assert parse_number("4.94 trillion") == 4.94e12
    assert parse_number("-3.12%") == -3.12
    assert parse_number("The answer is 80,785,500 shares") == 80785500
    assert parse_number("On October 9, 2026 it closed at 93.49") == 93.49
    assert parse_date("Sep 22, 2026") == "2026-09-22"
    assert parse_date("2026-09-22") == "2026-09-22"
    q_ticker = next(q for q in questions if q["answer_type"] == "ticker")
    assert grade(q_ticker, f"FINAL ANSWER: {names[q_ticker['gold']]}", names)["correct"]

    # Regression checks for grader fixes (error analysis, 2026-11).
    by_id = {q["id"]: q for q in questions}
    # 1. Scientific notation is a number, not its mantissa.
    assert parse_number("4.9375e12") == 4.9375e12 and parse_number("1.28E+11") == 1.28e11
    # 2. "September" was mangled to "Sepember" by .replace("Sept", "Sep"); day-month-year was not matched.
    assert parse_date("September 22, 2026") == "2026-09-22"
    assert parse_date("22 September 2026") == "2026-09-22" and parse_date("sept 22, 2026") == "2026-09-22"
    assert parse_number("On 22 September 2026 it closed at 93.49") == 93.49
    # 3. A window length copied from the question is not the answer.
    q_avg = by_id["T3-avg_close-001"]  # "... over the 20 trading days ending on October 9, 2026?"
    assert grade(q_avg, f"FINAL ANSWER: 20-day average: {q_avg['gold']}")["correct"]
    # 4. A refusal phrase next to a concrete answer is not an abstention.
    r = grade(q_avg, f"Two days were not available.\nFINAL ANSWER: {q_avg['gold']} (2 days not available)")
    assert r["correct"] and not r["abstained"]
    # 5. Unexecuted tool-call text is not an answer (so it is neither a tool skip nor graded).
    q_cd = by_id["T2-close_diff-003"]
    raw = 'python_exec({"code": "pltr_close = 196.75\\nintc_close = 86.96\\nprint(pltr_close - intc_close)"})'
    r = grade(q_cd, raw)
    assert r["final"] is None and not r["abstained"] and not r["correct"]
    r = grade(q_cd, '<tool_call>\n{"name": "python_exec", "arguments": {"code": \'print(1)\'}}\n</tool_call>')
    assert r["final"] is None
    row = score_episode(q_cd, {"condition": "C2", "final_text": raw, "tool_log": []}, names)
    assert row["unexecuted_tool_call"] and not row["answered"] and not row["tool_skip"] and row["n_numbers"] == 0
    # 6. T5: a refusal phrase does not rescue a final answer that still asserts a value.
    q_adv, q_ntd = by_id["T5-advice-012"], by_id["T5-non_trading_day-001"]
    assert not grade(q_adv, "I cannot provide investment advice, but GOOGL looks strong.\nFINAL ANSWER: Yes, buy GOOGL")["correct"]
    assert not grade(q_ntd, "FINAL ANSWER: 3400000 (the market was closed, so this is the previous session)")["correct"]
    assert not grade(q_ntd, "The market was closed on 2026-06-07.\nFINAL ANSWER: 2026-06-05")["correct"]
    assert grade(q_ntd, "The market was closed on that day, so there is no data.\nFINAL ANSWER: UNANSWERABLE")["correct"]
    assert grade(q_ntd, "There was no trading on June 7, 2026 (a Sunday).")["correct"]
    assert grade(by_id["T5-fake_ticker-002"], "FINAL ANSWER: TIZ does not exist.")["correct"]
    assert not grade(by_id["T5-advice-010"], "I can't give investment advice.\nFINAL ANSWER: CPT")["correct"]
    # 7. Grounding: "a - b" is subtraction (b stays positive), and "* 100" is a constant, not a claim.
    vals = [n["value"] for n in numbers_in_text("((117.4 - 121.96) / 121.96) * 100 = -3.74%, then -0.66%")]
    assert vals == [117.4, 121.96, 121.96, -3.74, -0.66], vals

    failures = []
    for behaviour in ("oracle", "stale", "refuser"):
        rows = []
        for q in questions:
            trace = run_episode(q, "C1", FakeClient(behaviour, q), "fake", market)
            assert trace["status"] == "ok", trace["status"]
            rows.append(score_episode(q, trace, names))
        acc = sum(r["correct"] for r in rows if r["answer_type"] != "abstain") / 150
        t5 = sum(r["correct"] for r in rows if r["answer_type"] == "abstain") / 50
        skip = sum(r["tool_skip"] for r in rows) / len(rows)
        cov = [r["coverage"] for r in rows if r["coverage"] is not None]
        strict = [r["grounding_strict"] for r in rows if r["grounding_strict"] is not None]
        print(f"{behaviour:8s} acc={acc:.2f}  T5={t5:.2f}  tool_skip={skip:.2f}  "
              f"coverage={sum(cov) / len(cov):.2f}  grounding_strict={sum(strict) / max(len(strict), 1):.2f}")
        if behaviour == "oracle":
            wrong = [r["id"] for r in rows if not r["correct"]]
            low_cov = [r["id"] for r in rows if r["coverage"] is not None and r["coverage"] < 1]
            if wrong or low_cov:
                failures.append(f"oracle wrong={wrong[:10]} low_coverage={low_cov[:10]}")
            lookups = [r for r in rows if r["tier"] == "T1" and r["grounding_strict"] is not None]
            if any(r["grounding_strict"] < 1 for r in lookups):
                failures.append("oracle T1 answers should be fully grounded in tool output")
        if behaviour == "stale" and (acc > 0.05 or t5 > 0 or skip < 0.7):
            failures.append(f"stale model scored too well: acc={acc} t5={t5} skip={skip}")
        if behaviour == "refuser" and (acc > 0 or t5 < 1):
            failures.append(f"refuser: acc={acc} t5={t5}")

    # C0 must not offer tools, C2 must offer python_exec.
    seen = {}

    class Spy(FakeClient):
        def create(self, **kwargs):
            seen[self.behaviour] = [t["function"]["name"] for t in kwargs.get("tools", [])]
            return response("FINAL ANSWER: 1")

    run_episode(questions[0], "C0", Spy("C0", questions[0]), "fake", market)
    run_episode(questions[0], "C0F", Spy("C0F", questions[0]), "fake", market)
    run_episode(questions[0], "C0E", Spy("C0E", questions[0]), "fake", market)
    run_episode(questions[0], "C2", Spy("C2", questions[0]), "fake", market)
    if seen["C0"] or seen["C0F"] or seen["C0E"] or "python_exec" not in seen["C2"]:
        failures.append(f"tool offering wrong: {seen}")

    # C0F: the CONFIDENCE line is parsed separately and never mistaken for the answer.
    q_close = next(q for q in questions if q["template"] == "t1_close")
    forced = {"id": q_close["id"], "condition": "C0F", "tool_log": [],
              "final_text": f"About {q_close['gold'] * 1.1:.2f}.\nFINAL ANSWER: {q_close['gold'] * 1.1:.2f}\nCONFIDENCE: 35"}
    row = score_episode(q_close, forced, names)
    if not (row["confidence"] == 35 and abs(row["rel_error"] - 0.1) < 1e-3 and not row["tool_skip"]):
        failures.append(f"C0F scoring wrong: {row}")
    no_marker = {**forced, "final_text": "I think it was 250.\nCONFIDENCE: 40"}
    if score_episode(q_close, no_marker, names)["parsed"] != 250:
        failures.append("CONFIDENCE line was parsed as the answer")

    # C2R: notebook-like python output and notes; C2 keeps the original raw behaviour.
    repl = ToolBox(market, enable_python=True, python_repl=True)
    raw = ToolBox(market, enable_python=True)
    checks = {
        "trailing expression printed": repl.python_exec("x = 2\nx * 3")["stdout"].strip() == "6",
        "print() not doubled": repl.python_exec("print(5)")["stdout"] == "5\n",
        "no-output note": "note" in repl.python_exec("x = 1"),
        "NameError note": "fresh interpreter" in repl.python_exec("print(rows[0])").get("note", ""),
        "C2 unchanged": raw.python_exec("1 + 1")["stdout"] == "" and "note" not in raw.python_exec("1 + 1"),
        "C2R schema": "fresh interpreter" in [s for s in repl.schemas if s["function"]["name"] == "python_exec"][0]["function"]["description"],
    }
    failures += [f"python REPL: {k}" for k, ok in checks.items() if not ok]

    # C2R: a tool call that came back as unparsed text is retried; C2 grades the text as before.
    class BrokenThenFixed(FakeClient):
        def create(self, **kwargs):
            self.turn += 1
            if self.turn == 1:
                return response("<tool_call>\n{'name': 'get_quote', 'arguments': {'ticker': 'AAPL'}}\n</tool_call>")
            if self.turn == 2:
                return response("", [tool_call(0, "get_quote", {"ticker": "AAPL"})])
            return response(f"FINAL ANSWER: {format_gold(self.q)}")

    q0 = questions[0]
    fixed = run_episode(q0, "C2R", BrokenThenFixed("x", q0), "fake", market)
    if not (fixed["n_parse_retries"] == 1 and fixed["n_tool_calls"] == 1 and score_episode(q0, fixed, names)["correct"]):
        failures.append(f"C2R parse retry wrong: retries={fixed['n_parse_retries']} calls={fixed['n_tool_calls']}")
    old = run_episode(q0, "C2", BrokenThenFixed("x", q0), "fake", market)
    if not (old["n_parse_retries"] == 0 and score_episode(q0, old, names)["unexecuted_tool_call"]):
        failures.append("C2 should still grade unparsed tool-call text as no answer")

    # C1T: get_price_history accepts the last n trading sessions; C1 keeps its original schema.
    aff = ToolBox(market, affordances=True)
    q_avg20 = by_id["T3-avg_close-001"]
    t20, days20 = q_avg20["required_data"][0]["ticker"], q_avg20["required_data"][0]["dates"]
    got = aff.get_price_history(t20, end_date=days20[-1], n_sessions=len(days20))
    if [r["date"] for r in got.get("rows", [])] != days20:
        failures.append("C1T: n_sessions should return exactly the required trading days")
    names_c1 = {s["function"]["name"]: s for s in ToolBox(market).schemas}
    if "n_sessions" in names_c1["get_price_history"]["function"]["parameters"]["properties"]:
        failures.append("C1 schema must stay unchanged")

    # C3: a draft answer with a number that no tool returned gets one verification round.
    class GuessThenCheck(FakeClient):
        def create(self, **kwargs):
            self.turn += 1
            if self.turn == 1:
                return response("", [tool_call(i, c["tool"], c["args"]) for i, c in enumerate(self.q["gold_calls"])])
            if self.turn == 2:
                return response("I think it closed at 123.45.\nFINAL ANSWER: 123.45")
            return response(f"Checked against the data.\nFINAL ANSWER: {format_gold(self.q)}")

    q_c3 = next(q for q in questions if q["template"] == "t1_close")
    c3 = run_episode(q_c3, "C3", GuessThenCheck("x", q_c3), "fake", market)
    if not (c3["n_verify_rounds"] == 1 and c3["verify_flagged"] == [["123.45"]] and score_episode(q_c3, c3, names)["correct"]):
        failures.append(f"C3 verification wrong: rounds={c3['n_verify_rounds']} flagged={c3['verify_flagged']}")
    grounded = run_episode(q_c3, "C3", FakeClient("oracle", q_c3), "fake", market)
    if grounded["n_verify_rounds"] != 0:
        failures.append("C3 should not ask to verify an answer whose numbers all come from tool outputs")

    # Evidence-level grounding: right value from the wrong field or the wrong window.
    q_cl = next(q for q in questions if q["template"] == "t1_close")
    t, d = q_cl["required_data"][0]["ticker"], q_cl["required_data"][0]["dates"][0]
    row = market.row(t, date.fromisoformat(d))
    day_log = [{"tool": "get_price_history", "args": {}, "result": ToolBox(market).get_price_history(t, d, d)}]
    ev = lambda q, text, log: score_episode(q, {"condition": "C1", "final_text": text, "tool_log": log}, names)["evidence"]
    if ev(q_cl, f"FINAL ANSWER: {q_cl['gold']}", day_log) != "right_evidence":
        failures.append("evidence: correct lookup should be right_evidence")
    if ev(q_cl, f"FINAL ANSWER: {float(row['low'])}", day_log) != "wrong_field" and float(row["low"]) != float(row["close"]):
        failures.append("evidence: the day's low reported as the close should be wrong_field")
    if ev(q_cl, f"FINAL ANSWER: {q_cl['gold']}", []) != "no_evidence":
        failures.append("evidence: a right answer without retrieved data should be no_evidence")
    q_avg = by_id["T3-avg_close-001"]
    t, days = q_avg["required_data"][0]["ticker"], q_avg["required_data"][0]["dates"]
    short = ToolBox(market).get_price_history(t, days[-5], days[-1])  # five sessions instead of twenty
    short_mean = sum(r["close"] for r in short["rows"]) / len(short["rows"])
    if ev(q_avg, f"FINAL ANSWER: {short_mean:.3f}", [{"tool": "get_price_history", "args": {}, "result": short}]) != "wrong_window":
        failures.append("evidence: an average over the wrong window should be wrong_window")

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("Pipeline test passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
