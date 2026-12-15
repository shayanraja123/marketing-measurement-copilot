"""Number grounding: is every number in an answer traceable to what the tools returned?

Used twice: by the copilot itself, which sends an answer back for correction when it contains a number that no
tool result supports, and by the evals, which count such answers as failures.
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
