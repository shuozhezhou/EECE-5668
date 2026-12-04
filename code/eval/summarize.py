"""Score all traces under a results directory and print summary tables.

Reads <results>/<model>/<condition>.jsonl, writes <results>/scores.csv (one row per
episode) and <results>/summary.md, and prints the tables.

Usage (from the `code/` directory):
    python -m eval.summarize --results /content/drive/MyDrive/EECE5668/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import math

import numpy as np
import pandas as pd

from agent.market import DEFAULT_SNAPSHOT, SnapshotMarket
from eval.evidence import LABELS
from eval.metrics import score_episode

CODE_DIR = Path(__file__).resolve().parents[1]


def load_scores(results: Path, questions: dict[str, dict], names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for path in sorted(results.glob("*/*.jsonl")):
        latest: dict[str, dict] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                trace = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[trace["id"]] = trace  # a retried episode overrides an earlier error
        for qid, trace in latest.items():
            if qid in questions:
                rows.append(score_episode(questions[qid], trace, names))
    return pd.DataFrame(rows)


def pct(series: pd.Series) -> float:
    s = series.dropna()
    return round(100 * s.astype(float).mean(), 1) if len(s) else float("nan")


CORE_TIERS = ("T1", "T2", "T3")


def overall_table(df: pd.DataFrame) -> pd.DataFrame:
    answerable = _answerable(df)
    t5 = df[df["tier"] == "T5"]
    g = answerable.groupby(["model", "condition"])
    table = pd.DataFrame({
        "n": g.size(),
        "acc_T1-T3_%": g["correct"].apply(pct),
        "abstain_on_answerable_%": g["abstained"].apply(pct),
        "tool_skip_%": g["tool_skip"].apply(pct),
        "unexecuted_tool_call_%": g["unexecuted_tool_call"].apply(pct),
        "coverage_%": g["coverage"].apply(pct),
        "grounding_strict_%": g["grounding_strict"].apply(pct),
        "grounding_%": g["grounding"].apply(pct),
        "tool_calls": g["n_tool_calls"].mean().round(2),
        "parse_retries": g["n_parse_retries"].mean().round(2),
        "verify_rounds": g["n_verify_rounds"].mean().round(2),
        "completion_tokens": g["completion_tokens"].mean().round(0),
        "latency_s": g["latency_s"].mean().round(2),
    })
    table["T5_abstain_acc_%"] = t5.groupby(["model", "condition"])["correct"].apply(pct)
    errors = df.groupby(["model", "condition"])["status"].apply(lambda s: int((s != "ok").sum()))
    table["failed_episodes"] = errors
    return table.reset_index()


def numeric_error_table(df: pd.DataFrame) -> pd.DataFrame:
    """For numeric answers that were given: how far off, and how confident (C0F)."""
    num = df[(df["answer_type"] == "number") & df["rel_error"].notna()].copy()
    num["confidence"] = pd.to_numeric(num["confidence"], errors="coerce")  # all-None -> NaN
    if num.empty:
        return pd.DataFrame()
    g = num.groupby(["model", "condition"])
    table = pd.DataFrame({
        "n_numeric_answers": g.size(),
        "median_rel_error_%": (100 * g["rel_error"].median()).round(1),
        "within_1%_%": g["rel_error"].apply(lambda s: round(100 * (s <= 0.01).mean(), 1)),
        "within_10%_%": g["rel_error"].apply(lambda s: round(100 * (s <= 0.10).mean(), 1)),
        "mean_confidence": g["confidence"].mean().round(1),
    })
    return table.reset_index()


TOL_SCALES = (0.5, 1, 2, 5)
PAIRS = (("C1", "C2"), ("C1", "C2R"), ("C2", "C2R"), ("C2R", "C3"))


def _answerable(df: pd.DataFrame) -> pd.DataFrame:
    """The core answerable benchmark (questions_v1 T1-T3), so numbers stay comparable over runs."""
    return df[df["tier"].isin(CORE_TIERS)]


def abstention_table(df: pd.DataFrame) -> pd.DataFrame:
    """T5H: refusal recall on the hard unanswerables and false refusals on their answerable twins."""
    h = df[df["tier"] == "T5H"]
    if h.empty:
        return pd.DataFrame()
    rows = []
    for (model, cond), g in h.groupby(["model", "condition"]):
        un, tw = g[g["answer_type"] == "abstain"], g[g["answer_type"] != "abstain"]
        refused_un, refused_tw = int(un["correct"].sum()), int(tw["abstained"].sum())
        rows.append({"model": model, "condition": cond, "n_unanswerable": len(un), "n_twins": len(tw),
                     "refusal_recall_%": round(100 * refused_un / max(len(un), 1), 1),
                     "refusal_precision_%": round(100 * refused_un / max(refused_un + refused_tw, 1), 1),
                     "twin_false_refusal_%": round(100 * refused_tw / max(len(tw), 1), 1),
                     "twin_accuracy_%": round(100 * tw["correct"].mean(), 1) if len(tw) else float("nan"),
                     **{f"refused_{r}_%": round(100 * x["correct"].mean(), 1)
                        for r, x in un.groupby(un["template"].str.replace("t5h_", ""))}})
    return pd.DataFrame(rows)


def tolerance_table(df: pd.DataFrame) -> pd.DataFrame:
    """T1-T3 accuracy if every numeric tolerance were scaled by k (ticker/date answers unchanged)."""
    a = _answerable(df).copy()
    num = (a["answer_type"] == "number").to_numpy()
    err = pd.to_numeric(a["abs_error"], errors="coerce").to_numpy(dtype=float)
    width = pd.to_numeric(a["tol_width"], errors="coerce").to_numpy(dtype=float)
    out = {}
    for k in TOL_SCALES:
        within = np.nan_to_num(err, nan=np.inf) <= k * np.nan_to_num(width, nan=0.0) + 1e-9
        ok = np.where(num, within, a["correct"].astype(bool).to_numpy()).astype(float)
        out[f"tol_x{k}_%"] = pd.Series(ok, index=a.index).groupby([a["model"], a["condition"]]).mean().mul(100).round(1)
    return pd.DataFrame(out).reset_index()


def ci_table(df: pd.DataFrame, n_boot: int = 2000, seed: int = 5668) -> pd.DataFrame:
    """T1-T3 accuracy with a percentile bootstrap 95% interval over questions."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, cond), g in _answerable(df).groupby(["model", "condition"]):
        x = g["correct"].astype(float).to_numpy()
        boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
        rows.append({"model": model, "condition": cond, "n": len(x), "acc_%": round(100 * x.mean(), 1),
                     "ci95_low_%": round(100 * np.percentile(boots, 2.5), 1),
                     "ci95_high_%": round(100 * np.percentile(boots, 97.5), 1)})
    return pd.DataFrame(rows)


def _mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test: binomial test of b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_table(df: pd.DataFrame) -> pd.DataFrame:
    """Same model, same questions: where does condition B win or lose against A?"""
    a = _answerable(df)
    rows = []
    for model, g in a.groupby("model"):
        wide = g.pivot_table(index="id", columns="condition", values="correct", aggfunc="first")
        for x, y in PAIRS:
            if x not in wide or y not in wide:
                continue
            both = wide[[x, y]].dropna().astype(bool)
            b = int((both[x] & ~both[y]).sum())  # x right, y wrong
            c = int((~both[x] & both[y]).sum())  # y right, x wrong
            rows.append({"model": model, "A": x, "B": y, "n": len(both), "acc_A_%": round(100 * both[x].mean(), 1),
                         "acc_B_%": round(100 * both[y].mean(), 1), "only_A_right": b, "only_B_right": c,
                         "mcnemar_p": round(_mcnemar_p(b, c), 4)})
    return pd.DataFrame(rows)


def evidence_table(df: pd.DataFrame) -> pd.DataFrame:
    """Share of answered questions (T1-T4, T5H twins) per evidence label (eval/evidence.py), in %."""
    e = df[df["evidence"].notna()]
    if e.empty:
        return pd.DataFrame()
    t = pd.crosstab([e["model"], e["condition"]], e["evidence"], normalize="index").mul(100).round(1)
    t = t.reindex(columns=[c for c in LABELS if c in t.columns])
    t.insert(0, "n_answered", e.groupby(["model", "condition"]).size())
    return t.reset_index()


def tier_table(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["model", "condition", "tier"])["correct"].apply(pct)
              .unstack("tier").reset_index())


def template_table(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["model", "condition", "template"])["correct"].apply(pct)
              .unstack("condition").reset_index())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(CODE_DIR.parent / "results"))
    parser.add_argument("--questions", nargs="+", default=[str(p) for p in sorted((CODE_DIR / "questions").glob("questions_v*.jsonl"))])
    parser.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT))
    args = parser.parse_args()

    questions = {q["id"]: q for path in args.questions for q in map(json.loads, open(path, encoding="utf-8"))}
    market = SnapshotMarket(args.snapshot_dir)
    names = {t: market.name(t) for t in market.tickers}

    results = Path(args.results)
    df = load_scores(results, questions, names)
    if df.empty:
        print(f"No traces found under {results}")
        return
    df.to_csv(results / "scores.csv", index=False)

    sections = [
        ("Overall (T1-T3 answerable; T5 abstention separately)", overall_table(df)),
        ("Accuracy by tier (%); T4 = temporal, T5H = hard unanswerables and their twins", tier_table(df)),
        ("Hard unanswerables (T5H): refusal recall and precision", abstention_table(df)),
        ("T1-T3 accuracy with bootstrap 95% CI", ci_table(df)),
        ("Paired comparison on the same questions (exact McNemar test)", paired_table(df)),
        ("Evidence-level grounding of answered questions: T1-T4 and the T5H twins (% of answered)", evidence_table(df)),
        ("Tolerance sensitivity: T1-T3 accuracy with numeric tolerances scaled by k", tolerance_table(df)),
        ("Numeric answers: error and confidence", numeric_error_table(df)),
        ("Accuracy by template (%)", template_table(df)),
    ]
    md = []
    for title, table in sections:
        try:
            body = table.to_markdown(index=False)
        except ImportError:  # `tabulate` not installed
            body = "```\n" + table.to_string(index=False) + "\n```"
        md.append(f"## {title}\n\n{body}\n")
        print(f"\n== {title} ==\n{table.to_string(index=False)}")
    (results / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {results / 'scores.csv'} and {results / 'summary.md'}")


if __name__ == "__main__":
    main()
