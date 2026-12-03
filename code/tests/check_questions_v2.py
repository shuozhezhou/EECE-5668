"""Re-derive every questions_v2 gold answer from the raw snapshot tables, without agent/ code.

Usage (from the `code/` directory):
    py tests/check_questions_v2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
SNAP = CODE_DIR / "data" / "snapshots" / "2026-11-02"
AS_OF = "2026-10-30"
IN_SNAPSHOT_TOLERANCE = 1e-6


def main() -> int:
    prices = pd.read_parquet(SNAP / "prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close"):
        prices[col] = prices[col].round(2)
    px = prices.set_index(["ticker", "date"]).sort_index()
    days = sorted(prices["date"].unique())
    info = pd.read_parquet(SNAP / "company_info.parquet").set_index("ticker")
    tickers = set(prices["ticker"])
    qs = [json.loads(line) for line in open(CODE_DIR / "questions" / "questions_v2.jsonl", encoding="utf-8")]

    def close(t, d):
        return float(px.loc[(t, d), "close"])

    def prev_day(d, n=1):
        return days[days.index(d) - n]

    bad = []
    for q in qs:
        tmpl, gold, t = q["template"], q["gold"], (q["meta"].get("tickers") or [None])[0]
        if q["answer_type"] == "abstain":
            reason = q["meta"]["reason"]
            ok = True
            if reason == "not_in_snapshot":
                ok = t not in tickers
            elif reason == "false_premise":
                d = q["meta"]["date"]
                actual = (close(t, d) / close(t, prev_day(d)) - 1) * 100
                ok = abs(actual) < 1.0 and abs(actual - q["meta"]["actual_change_pct"]) < 0.01
            if not ok:
                bad.append(q["id"])
            continue
        if tmpl == "t4_yesterday_close":
            want = close(t, prev_day(AS_OF))
        elif tmpl == "t4_since_last_friday":
            want = round((close(t, AS_OF) / close(t, "2026-10-23") - 1) * 100, 2)
        elif tmpl == "t4_n_sessions_ago":
            want = close(t, prev_day(AS_OF, q["meta"]["n_sessions"]))
        elif tmpl == "t4_month_to_date":
            base = max(d for d in days if d.startswith("2026-09"))
            want = round((close(t, AS_OF) / close(t, base) - 1) * 100, 2)
        elif tmpl == "t4_last_month_high":
            want = max(close(t, d) for d in days if d.startswith("2026-09"))
        elif tmpl == "t4_past_n_sessions_avg":
            n = q["meta"]["n_days"]
            want = round(sum(close(t, d) for d in days[days.index(AS_OF) - n + 1: days.index(AS_OF) + 1]) / n, 4)
        elif tmpl in ("t5h_intraday_twin", "t5h_out_of_universe_twin"):
            d = q["required_data"][0]["dates"][0]
            want = float(px.loc[(t, d), "volume"]) if q.get("unit") == "shares" else close(t, d)
        elif tmpl == "t5h_false_premise_twin":
            d0, d1 = q["required_data"][0]["dates"]
            want = round((close(t, d1) / close(t, d0) - 1) * 100, 2)
        elif tmpl == "t5h_missing_field_twin":
            col = {"trailing_pe": "trailingPE", "market_cap": "marketCap", "dividend_yield_percent": "dividendYield"}
            raw = float(info.loc[t, col[q["required_data"][0]["field"]]])
            want = raw if q["required_data"][0]["field"] == "market_cap" else round(raw, 2)
        else:
            bad.append(q["id"] + " (unknown template)")
            continue
        if abs(float(want) - float(gold)) > IN_SNAPSHOT_TOLERANCE * max(1.0, abs(float(gold))):
            bad.append(f"{q['id']}: gold {gold} vs {want}")

    if bad:
        print("MISMATCH:\n  " + "\n  ".join(bad))
        return 1
    print(f"All {len(qs)} questions_v2 gold answers re-derived independently: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
