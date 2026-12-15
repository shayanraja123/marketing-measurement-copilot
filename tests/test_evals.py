"""Tests for the eval checks and the case file. No LLM needed: these run in CI on every push."""

import re
from pathlib import Path

import yaml

from evals.checks import check_case, extract_numbers, untraced_numbers

CASES = yaml.safe_load((Path(__file__).resolve().parents[1] / "evals" / "cases.yaml").read_text())
KNOWN_KEYS = {"id", "question", "turns", "tools_any", "no_tools", "tool_args", "must_mention",
              "must_not_mention", "faithful", "plain_language"}
RESULT = {"revenue_change_per_day": {"estimate": 1605.6, "low_94": 1167, "high_94": 2159},
          "probability_pays_off": 0.773, "trained_on": ["2024-10-01", "2026-09-30"], "change": -53}


def test_numbers_are_read_with_their_formatting():
    nums = extract_numbers("Up $1,606/day (94% interval -$53 to $2,159), trained 2024-10-01")
    assert [(n.value, n.percent) for n in nums] == [(1606, False), (94, True), (-53, False), (2159, False)]


def test_rounded_and_reformatted_numbers_trace_to_the_tools():
    answer = "Up $1,606/day ($1,167 to $2,159), a 77.3% (about 77%) chance, since October 2024; loses $53."
    assert untraced_numbers(answer, [RESULT]) == []


def test_invented_numbers_are_caught():
    assert untraced_numbers("It adds $2,500 a day with 88% odds and a marginal return of 1.6.", [RESULT]) == [
        "$2,500", "88%", "1.6"]


def test_numbers_from_the_question_are_allowed():
    assert untraced_numbers("Moving $300 a day is fine.", [], question="Should I move $300 a day?") == []


def test_probability_bounds_read_as_percentages():
    assert untraced_numbers("More than 99% likely.", [{"probability_pays_off": ">0.99"}]) == []


def test_check_case_reports_each_kind_of_failure():
    case = {"tools_any": ["run_scenario"], "tool_args": {"run_scenario": {"daily_spend.tiktok": [440, 452]}},
            "must_mention": ["extrapolat"], "must_not_mention": ["100%"]}
    calls = [{"name": "run_scenario", "args": {"daily_spend": {"tiktok": 300}}, "result": RESULT}]
    failures = check_case(case, "Certain: 100% it pays off, $9,999 a day.", calls)
    assert len(failures) == 4  # wrong argument, missing mention, forbidden mention, untraced number


def test_check_case_passes_a_good_answer():
    case = {"tools_any": ["run_scenario"], "tool_args": {"run_scenario": {"daily_spend.tiktok": [440, 452]}},
            "must_mention": ["extrapolat"]}
    calls = [{"name": "run_scenario", "args": {"daily_spend": {"tiktok": 446}}, "result": RESULT}]
    assert check_case(case, "About 77% likely to pay off, but the model is extrapolating.", calls) == []


def test_off_topic_case_fails_if_a_tool_was_called():
    calls = [{"name": "get_channel_summary", "args": {}, "result": {}}]
    assert check_case({"no_tools": True}, "I can only help with marketing.", calls)


def test_tool_field_names_in_an_answer_fail():
    failures = check_case({}, "spend_change_per_day for paid_social is +$650", [
        {"name": "optimize_budget", "args": {}, "result": {"x": 650}}])
    assert failures == ["tool field names in the answer: ['spend_change_per_day']"]


def test_case_file_is_well_formed():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) >= 15
    for case in CASES:
        assert set(case) <= KNOWN_KEYS, case["id"]
        assert ("question" in case) != ("turns" in case), case["id"]
        for pattern in case.get("must_mention", []) + case.get("must_not_mention", []):
            re.compile(pattern)
