# EECE 5668 project code

Evaluating whether LLM agents ground their answers in live stock-market data.
Everything runs against a frozen snapshot, so results are reproducible.

## Layout

| Path | Contents |
|---|---|
| `data/` | Snapshot collection (`collect_snapshot.py`), sanity checks, and `snapshots/<date>/` |
| `agent/market.py` | `SnapshotMarket`: read-only access to one snapshot; "today" is its last trading day |
| `agent/tools.py` | `ToolBox`: the tools the LLM can call, their JSON schemas, and a call log |
| `questions/generate.py` | Template-based question generator with programmatic ground truth |
| `questions/generate_v2.py` | Final-report extension: temporal tier T4 and hard unanswerables with answerable twins (T5H) |
| `questions/questions_v1.jsonl` | The generated benchmark (200 questions) and `questions_v1.meta.json` |
| `tests/check_questions.py` | Re-derives every gold answer from the raw tables, independent of `agent/` |
| `agent/runner.py` | Agent loop for conditions C0 (no tools), C0F (no tools, estimate unless unanswerable + confidence), C0E (no tools, must always estimate), C1 (data tools), C1T (C1 with clearer tool affordances), C2 (+ `python_exec`), C2R (C2 with notebook-like python output and a retry for unparsed tool calls), C3 (C2R + one verification round on unsupported numbers) |
| `agent/answers.py` | Final-answer parsing, grading, and number extraction for grounding |
| `eval/evidence.py` | Evidence-level grounding: was each answer computed from the right (ticker, date, field) data? |
| `eval/metrics.py` | Per-episode metrics: accuracy, abstention, tool skip, data coverage, grounding |
| `eval/summarize.py` | Scores every trace under a results directory into tables |
| `run_experiment.py` | Runs one model over the benchmark against an OpenAI-compatible server (vLLM) |
| `tests/test_pipeline.py` | Offline end-to-end test with scripted fake models (no GPU needed) |
| `tools_dev/make_notebook.py` | Builds `colab/run_experiments.ipynb` |

## Quick start (run from this directory)

```bash
py -m questions.generate          # Windows; use `python` on Colab/Linux
py tests/check_questions.py
py tests/test_pipeline.py
```

Experiments run on Colab via [`colab/run_experiments.ipynb`](../colab/run_experiments.ipynb):
it starts `vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes`, then calls

```bash
python run_experiment.py --model Qwen/Qwen2.5-7B-Instruct --conditions C0 C1 C2 --out-dir <results>
python -m eval.summarize --results <results>
```

## Metrics (per model × condition)

| Metric | Meaning |
|---|---|
| Accuracy | Answer matches gold within tolerance (T1–T3); correct abstention (T5) |
| Abstain on answerable | Refused a question that had an answer (over-refusal) |
| Tool skip | Gave a concrete answer without any successful data-tool call |
| Coverage | Share of the required (ticker, date) data that the agent actually retrieved |
| Grounding (strict) | Share of numbers in the reply that appear in a tool output (or in the question) |
| Grounding | Same, but also counting correct numbers the model derived itself (e.g. mental arithmetic) |

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `get_quote` | `ticker` | Latest session OHLCV plus change versus the previous close |
| `get_price_history` | `ticker`, `start_date`, `end_date` | Daily OHLCV rows in the range (trading days only) |
| `get_company_info` | `ticker` | GICS sector and sub-industry; for the 100 largest companies, also market cap, P/E, dividend yield and 52-week range |
| `python_exec` | `code` | stdout of a short Python program (condition C2 only) |

Errors come back as `{"error": ...}` so the agent can react, for example by abstaining on an unknown ticker.
Prices are rounded to cents when the snapshot is loaded. The tools, the gold answers and the grounding metric
therefore all see exactly the same numbers.

## Benchmark (`questions_v1`)

- **Snapshot**: as of Friday 2026-10-30 after the close. Questions only use dates from 2026-08-03 onward.
- **Excluded**: 22 tickers, namely those with split or spin-off adjustments, recent listings, and duplicate share classes.
- **Seed**: 5668. Regenerating gives a byte-identical file.

| Tier | Templates | Answer type |
|---|---|---|
| T1 Lookup (50) | close, intraday high/low, volume, latest close, market cap, trailing P/E | number |
| T2 Comparison (50) | best/worst return among 3–4 peers, higher close, highest volume, close difference, return gap | ticker or number |
| T3 Computation (50) | % change, N-day average close, max close in a range, date of the lowest close, total volume | number or date |
| T5 Unanswerable (50) | future dates, fake tickers, weekends and holidays, investment advice | abstain (`UNANSWERABLE`) |

Each question stores:
- `gold`, `unit` and `tolerance`. A numeric answer is correct iff `|pred - gold| <= max(abs, rel*|gold|)`.
- `required_data`: the (ticker, dates) the answer depends on. This is used for tool-call accuracy.
- `gold_calls`: one canonical tool trace that produces the answer.
