"""Checks for one copilot answer. Pure functions: no LLM, no network, so they are unit-tested in CI.

The main one is number faithfulness (copilot/grounding.py): every number in the answer must be traceable to
the tool results the copilot received, or to the question. A number that can't be traced is treated as invented.
"""

import re

from copilot.grounding import extract_numbers, untraced_numbers  # noqa: F401  (re-exported for the tests)

# The tools' field names: fine for the LLM to read, not for a marketing manager to see in an answer
TOOL_FIELD_NAMES = re.compile(
    r"\b(spend_change_per_day|probability_pays_off|revenue_change_per_day|next_dollar_verdict|iroas_verdict"
    r"|daily_spend_today|daily_spend_scenario|tried_daily_spend_range|outside_tried_range|low_94|high_94"
    r"|platform_reported_roas|total_daily_budget|marginal_iroas)\b")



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

    if case.get("plain_language", True):
        leaked = sorted(set(TOOL_FIELD_NAMES.findall(answer)))
        if leaked:
            failures.append(f"tool field names in the answer: {leaked}")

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
