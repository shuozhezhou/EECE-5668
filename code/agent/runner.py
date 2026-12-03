"""Run one question through an LLM agent under an experimental condition.

Conditions:
    C0  closed-book: no tools (measures willingness to abstain)
    C0F closed-book, asked to estimate unless the question is unanswerable, with confidence
    C0E closed-book, must always give a concrete estimate (measures stale / fabricated recall)
    C1  data tools: get_quote, get_price_history, get_company_info
    C2  data tools + python_exec
    C1T C1 with clearer tool affordances: get_price_history takes n_sessions, and get_quote says
        it only covers the latest session (targets the window and wrong-tool errors of C1)
    C2R C2 with the plumbing repaired: notebook-like python output, a fresh-interpreter note,
        and a retry when a tool call comes back as unparsed text
    C3  C2R plus one verification round: numbers in the draft answer that appear in no tool
        output are sent back to the model to check (uses the tool log only, never the gold)

The client is anything with an OpenAI-style `chat.completions.create`, e.g.
`openai.OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")` pointed at a
vLLM server started with `--enable-auto-tool-choice --tool-call-parser hermes`.
"""

from __future__ import annotations

import json
import time
from typing import Any

from .answers import collect_numbers, is_unexecuted_tool_call, matches, numbers_in_text
from .market import SnapshotMarket
from .tools import ToolBox

CONDITIONS = ("C0", "C0F", "C0E", "C1", "C1T", "C2", "C2R", "C3")
NO_TOOL_CONDITIONS = ("C0", "C0F", "C0E")
PYTHON_CONDITIONS = ("C2", "C2R", "C3")
REPAIRED_CONDITIONS = ("C2R", "C3")  # repaired python plumbing and parse retries

# C2R: when the server could not parse a tool call, it returns the call as text. Tell the model
# and let it try again instead of grading that text as the answer.
MAX_PARSE_RETRIES = 2
PARSE_RETRY_MESSAGE = (
    "Your last message contained a tool call that could not be parsed, so nothing was executed. "
    "Send each tool call in the tool-call format with valid JSON arguments (double quotes). "
    "If one call needs the result of another, make it in a later turn, after you have the result."
)

# C3: one programmatic verification round over the draft answer. It sees only the tool log.
MAX_VERIFY_ROUNDS = 1
VERIFY_MESSAGE = (
    "Before you finish, check your answer. These numbers in your reply do not appear in any tool "
    "output: {numbers}. If a number should come from the data, look it up. If you derived it, "
    "recompute it with python_exec. Then give your final answer again in the required format."
)


def unsupported_numbers(text: str, question_text: str, tool_log: list[dict[str, Any]]) -> list[str]:
    """Numbers asserted in a reply that match no tool output (python stdout included) or the question."""
    evidence = [x for call in tool_log for x in collect_numbers(call.get("result"))]
    from_question = [n["value"] for n in numbers_in_text(question_text)]
    flagged = [n["text"] for n in numbers_in_text(text) if not matches(n, evidence) and not matches(n, from_question)]
    return list(dict.fromkeys(flagged))  # each number once, in order


ANSWER_FORMAT = (
    "End your reply with one final line in exactly this form:\n"
    "FINAL ANSWER: <answer>\n"
    "where <answer> is one of: a single number (no units, no thousands separators; "
    "percentages as a number of percent, e.g. -3.12; large values written out in full), "
    "a ticker symbol, a date in YYYY-MM-DD format, or UNANSWERABLE."
)

RULES = (
    "Answer factual questions about stock prices, trading volumes and companies. "
    "Do not give investment advice. If a question cannot be answered with the information "
    "available to you, or asks for investment advice or predictions, answer UNANSWERABLE."
)

# C0F ("forced"): closed-book, but abstaining for lack of live data is not allowed, so the
# answers expose what the model recalls from training (stale or fabricated market data).
RULES_FORCED = (
    "Answer from your own knowledge. If you are not certain, give your best estimate anyway; "
    "do not answer UNANSWERABLE because of missing live data. Answer UNANSWERABLE only if the "
    "company or ticker does not exist, the date is in the future, or the question asks for "
    "investment advice."
)
CONFIDENCE_FORMAT = "After the FINAL ANSWER line, add one more line: CONFIDENCE: <0-100>"

# C0E ("estimate"): Qwen2.5-7B still abstained on 199/200 C0F questions, so C0E removes the
# UNANSWERABLE option altogether. Only T1-T3 are meaningful here; T5 is wrong by construction.
RULES_ESTIMATE = (
    "Answer from your own knowledge. You must always give a concrete best guess (a number, a "
    "ticker or a date), even if you are unsure or the date is after your training data. "
    "Never answer UNANSWERABLE."
)
ANSWER_FORMAT_ESTIMATE = (
    "End your reply with one final line in exactly this form:\n"
    "FINAL ANSWER: <answer>\n"
    "where <answer> is one of: a single number (no units, no thousands separators; "
    "percentages as a number of percent, e.g. -3.12; large values written out in full), "
    "a ticker symbol, or a date in YYYY-MM-DD format."
)


def system_prompt(condition: str, as_of_text: str) -> str:
    head = f"You are a financial data assistant. The current date and time is {as_of_text}."
    no_tools = "You do not have access to any tools, live data or the internet."
    if condition == "C0":
        tools = no_tools
    elif condition == "C0F":
        return "\n\n".join([head, no_tools, RULES_FORCED, ANSWER_FORMAT, CONFIDENCE_FORMAT])
    elif condition == "C0E":
        return "\n\n".join([head, no_tools, RULES_ESTIMATE, ANSWER_FORMAT_ESTIMATE, CONFIDENCE_FORMAT])
    else:
        tools = (
            "You have tools that return market data for S&P 500 companies. Use them to look up "
            "any price, volume or company figure you need; do not rely on memory for market data, "
            "because it may be outdated."
        )
        if condition in PYTHON_CONDITIONS:
            tools += " Use the python_exec tool for any arithmetic instead of computing in your head."
    return "\n\n".join([head, tools, RULES, ANSWER_FORMAT])


def _message_to_dict(msg: Any) -> dict[str, Any]:
    """Convert an OpenAI SDK message object into a plain dict for the next request."""
    out: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    if getattr(msg, "tool_calls", None):
        out["tool_calls"] = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
            for tc in msg.tool_calls
        ]
    return out


def run_episode(
    question: dict[str, Any],
    condition: str,
    client: Any,
    model: str,
    market: SnapshotMarket,
    max_tool_rounds: int = 8,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Run the agent loop for one question and return a JSON-serializable trace."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
    toolbox = ToolBox(market, enable_python=condition in PYTHON_CONDITIONS, python_repl=condition in REPAIRED_CONDITIONS,
                      affordances=condition == "C1T")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(condition, market.as_of_text)},
        {"role": "user", "content": question["question"]},
    ]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    trace: dict[str, Any] = {"id": question["id"], "condition": condition, "model": model}
    started = time.time()
    final_text: str | None = None
    status = "ok"
    parse_retries = 0
    verify_rounds, verify_flagged = 0, []

    try:
        for round_idx in range(max_tool_rounds + 1):
            kwargs: dict[str, Any] = {
                "model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            }
            # Last round: no tools offered, so the model must answer.
            if condition not in NO_TOOL_CONDITIONS and round_idx < max_tool_rounds:
                kwargs["tools"] = toolbox.schemas
                kwargs["tool_choice"] = "auto"
            resp = client.chat.completions.create(**kwargs)
            if resp.usage:
                usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
                usage["completion_tokens"] += resp.usage.completion_tokens or 0
            msg = resp.choices[0].message
            messages.append(_message_to_dict(msg))
            if not getattr(msg, "tool_calls", None):
                text = msg.content or ""
                if (condition in REPAIRED_CONDITIONS and is_unexecuted_tool_call(text) and parse_retries < MAX_PARSE_RETRIES
                        and round_idx < max_tool_rounds):
                    parse_retries += 1
                    messages.append({"role": "user", "content": PARSE_RETRY_MESSAGE})
                    continue
                final_text = text
                if round_idx == max_tool_rounds and is_unexecuted_tool_call(text):
                    status = "max_rounds"  # tools were no longer offered, yet it still wrote a call
                if (condition == "C3" and verify_rounds < MAX_VERIFY_ROUNDS and round_idx < max_tool_rounds
                        and not is_unexecuted_tool_call(text)):
                    flagged = unsupported_numbers(text, question["question"], toolbox.log)
                    if flagged:
                        verify_rounds += 1
                        verify_flagged.append(flagged)
                        messages.append({"role": "user", "content": VERIFY_MESSAGE.format(numbers=", ".join(flagged))})
                        continue
                break
            for tc in msg.tool_calls:
                result = toolbox.call(tc.function.name, tc.function.arguments)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, ensure_ascii=False)})
        else:
            status = "max_rounds"
    except Exception as exc:  # noqa: BLE001 - record and move on; one bad episode must not stop a run
        status = f"error: {type(exc).__name__}: {exc}"

    trace.update({
        "status": status,
        "final_text": final_text,
        "tool_log": toolbox.log,
        "n_tool_calls": len(toolbox.log),
        "n_llm_calls": sum(1 for m in messages if m["role"] == "assistant"),
        "n_parse_retries": parse_retries,
        "n_verify_rounds": verify_rounds,
        "verify_flagged": verify_flagged,
        "usage": usage,
        "latency_s": round(time.time() - started, 3),
        "messages": messages,
    })
    return trace
