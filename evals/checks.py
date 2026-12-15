"""Checks for one copilot answer. Pure functions: no LLM, no network, so they are unit-tested in CI.

The main one is number faithfulness: every number in the answer must be traceable to the tool results the
copilot received (or to the question itself). A number that can't be traced is treated as invented.
"""

import json
import re
from dataclasses import dataclass

# 2024-10-01 style dates are one token, so their parts aren't read as separate numbers
_DATE = r"\d{4}-\d{2}-\d{2}"
_NUMBER = re.compile(rf"{_DATE}|[-−]?\$?\d[\d,]*(?:\.\d+)?%?")

# Numbers that are part of how answers are phrased, not claims from the model
ALWAYS_ALLOWED = {0.0, 1.0, 94.0}


@dataclass(frozen=True)
class Num:
    text: str
    value: float
    percent: bool


def extract_numbers(text: str) -> list[Num]:
    found = []
    for token in _NUMBER.findall(text):
        if re.fullmatch(_DATE, token):
            continue
        clean = token.replace("−", "-").replace("$", "").replace(",", "").rstrip("%")
        try:
            found.append(Num(token, float(clean), token.endswith("%")))
        except ValueError:
            continue
    return found


def source_values(texts: list[str]) -> set[float]:
    """Every number in the tool results and the question, as absolute values. A date also contributes its
    year, month and day, so an answer may write 2024-10-01 as "October 2024"."""
    values = set()
    for text in texts:
        values.update(abs(n.value) for n in extract_numbers(text))
        for date in re.findall(_DATE, text):
            values.update(float(part) for part in date.split("-"))
    return values


def _matches(num: Num, sources: set[float]) -> bool:
    v = abs(num.value)
    if v in ALWAYS_ALLOWED:
        return True
    candidates = [v / 100] if num.percent else [v]
    if num.percent:
        candidates.append(v)  # a percentage the tool also gave as a percentage
    for c in candidates:
        for s in sources:
            # rounding: $1,605.6 -> $1,606; 0.773 -> 77.3% or 77%; 1.454 -> 1.45
            if abs(c - s) <= max(0.006, 0.005 * abs(s)):
                return True
            if float(c).is_integer() and abs(s) >= 10 and round(s) == c:  # a whole number rounded from s
                return True
    return False


def untraced_numbers(answer: str, tool_results: list[dict], question: str = "") -> list[str]:
    """Numbers in the answer that appear in no tool result and not in the question."""
    sources = source_values([json.dumps(r) for r in tool_results] + [question])
    return [n.text for n in extract_numbers(answer) if not _matches(n, sources)]


def _get(obj, dotted: str):
    for key in dotted.split("."):
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def check_case(case: dict, answer: str, tool_calls: list[dict], context: str = "",
               all_results: list[dict] | None = None) -> list[str]:
    """All the case's checks. Returns the failures (empty list = pass).

    tool_calls are the final turn's calls ({"name", "args", "result"}); tool and argument checks use them.
    Numbers may also trace to earlier turns: all_results (every tool result in the conversation) and context
    (the questions and earlier answers).
    """
    failures = []
    names = [c["name"] for c in tool_calls]
    text = answer.lower()

    if case.get("no_tools") and names:
        failures.append(f"should not call tools, called {names}")
    wanted = case.get("tools_any")
    if wanted and not set(wanted) & set(names):
        failures.append(f"should call one of {wanted}, called {names or 'none'}")

    for tool, expected in (case.get("tool_args") or {}).items():
        calls = [c for c in tool_calls if c["name"] == tool]
        ok = any(all(_in_range(_get(c["args"], path), bounds) for path, bounds in expected.items())
                 for c in calls)
        if not ok:
            failures.append(f"{tool} not called with {expected}; calls: {[c['args'] for c in calls]}")

    for pattern in case.get("must_mention", []):
        if not re.search(pattern, text):
            failures.append(f"missing /{pattern}/")
    for pattern in case.get("must_not_mention", []):
        if re.search(pattern, text):
            failures.append(f"should not say /{pattern}/")

    if case.get("faithful", True):
        results = all_results if all_results is not None else [c["result"] for c in tool_calls]
        untraced = untraced_numbers(answer, results, context)
        if untraced:
            failures.append(f"numbers not found in tool results: {untraced}")
    return failures


def _in_range(value, bounds) -> bool:
    if value is None:
        return False
    try:
        low, high = bounds
        return low <= float(value) <= high
    except (TypeError, ValueError):
        return value == bounds
