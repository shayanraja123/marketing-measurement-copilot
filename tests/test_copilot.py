"""Copilot tests that need no LLM and no network.

The tools run against the real model through the API in-process. The agent loop runs against a scripted fake
LLM, so the tests check the plumbing: tools are called with the LLM's arguments, results go back to it, every
call is recorded, and rate limits become a clear error.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
genai = pytest.importorskip("google.genai")
from fastapi.testclient import TestClient  # noqa: E402
from google.genai import errors, types  # noqa: E402

from api.main import app  # noqa: E402
from api.model import ARTIFACT_PATH  # noqa: E402
from copilot.agent import Copilot, CopilotError, RateLimited  # noqa: E402
from copilot.tools import CHANNELS, TOOL_SPECS, run_tool  # noqa: E402

pytestmark = pytest.mark.skipif(not ARTIFACT_PATH.exists(), reason="run measurement.export_serving_artifact first")
client = TestClient(app)


def local_api(method, path, body=None):
    response = client.request(method, path, json=body)
    if response.status_code >= 400:
        from copilot.tools import ToolError
        raise ToolError(str(response.json().get("detail")))
    return response.json()


# ---- tools

def test_every_tool_spec_is_runnable():
    for spec in TOOL_SPECS:
        args = {"channel": "email"} if spec["name"] == "get_response_curve" else {}
        if spec["name"] == "run_scenario":
            args = {"daily_spend": {"email": 250}}
        assert "error" not in run_tool(spec["name"], args, local_api), spec["name"]


def test_channel_summary_has_what_the_llm_needs():
    result = run_tool("get_channel_summary", {}, local_api)
    assert [c["channel"] for c in result["channels"]] == CHANNELS
    for c in result["channels"]:
        assert c["platform_reported_roas"] > 0
        assert c["iroas"]["low_94"] <= c["iroas"]["estimate"] <= c["iroas"]["high_94"]


def test_verdicts_are_computed_in_code_not_left_to_the_llm():
    channels = {c["channel"]: c for c in run_tool("get_channel_summary", {}, local_api)["channels"]}
    assert channels["display"]["next_dollar_verdict"] == "losing money"
    assert channels["paid_social"]["next_dollar_verdict"] == "profitable"
    assert channels["paid_search"]["next_dollar_verdict"] == "uncertain"   # interval straddles 1.0


def test_plans_state_each_channels_change_and_never_claim_certainty():
    plan = run_tool("optimize_budget", {}, local_api)
    changes = {c["channel"]: c["spend_change_per_day"] for c in plan["channels"]}
    assert changes["paid_search"] < 0 and changes["paid_social"] > 0 and changes["tiktok"] < 0
    assert plan["probability_pays_off"] == ">0.99"


def test_scenario_reports_chance_it_pays_off():
    result = run_tool("run_scenario", {"daily_spend": {"display": 1235}}, local_api)
    assert result["spend_change_per_day"] == pytest.approx(400, abs=1)
    p = result["probability_pays_off"]
    assert p == "<0.01" or p < 0.05


def test_response_curve_is_thinned_for_the_llm():
    result = run_tool("get_response_curve", {"channel": "tiktok"}, local_api)
    assert 2 <= len(result["points"]) <= 12


def test_tool_errors_go_back_to_the_llm_instead_of_crashing():
    assert "error" in run_tool("get_response_curve", {"channel": "radio"}, local_api)
    assert "error" in run_tool("optimize_budget", {"total_daily_budget": 10}, local_api)
    assert "error" in run_tool("no_such_tool", {}, local_api)


# ---- agent loop, with a scripted fake LLM

def call_response(name, args):
    part = types.Part(function_call=types.FunctionCall(name=name, args=args))
    return SimpleNamespace(function_calls=[SimpleNamespace(name=name, args=args, id=None)], text=None,
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))])


def text_response(text):
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return SimpleNamespace(function_calls=None, text=text, candidates=[SimpleNamespace(content=content)])


class FakeLLM:
    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append(list(contents))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def test_agent_runs_tools_and_returns_their_results_to_the_llm():
    fake = FakeLLM([call_response("get_channel_summary", {}), text_response("Paid social.")])
    answer = Copilot(client=fake, api=local_api).ask("Which channel should get more budget?")
    assert answer.text == "Paid social."
    assert [c.name for c in answer.tool_calls] == ["get_channel_summary"]
    assert answer.llm_calls == 2
    sent_back = fake.requests[1][-1].parts[0].function_response
    assert sent_back.name == "get_channel_summary"
    assert sent_back.response == answer.tool_calls[0].result


def test_follow_up_questions_keep_the_conversation_but_not_tool_traffic():
    fake = FakeLLM([call_response("get_channel_summary", {}), text_response("A."), text_response("B.")])
    copilot = Copilot(client=fake, api=local_api)
    copilot.ask("First?")
    copilot.ask("And then?")
    second_request = fake.requests[2]
    assert [c.role for c in second_request] == ["user", "model", "user"]


def test_an_answer_with_invented_numbers_is_sent_back_for_correction():
    fake = FakeLLM([text_response("TikTok's ROAS is 9.99."),               # no tool call, invented number
                    call_response("get_channel_summary", {}),
                    text_response("Paid social's next dollar returns 1.45.")])
    answer = Copilot(client=fake, api=local_api).ask("What's TikTok's ROAS?")
    assert answer.text == "Paid social's next dollar returns 1.45."
    assert answer.unverified_numbers == [] and answer.llm_calls == 3
    correction = fake.requests[1][-1].parts[0].text
    assert "9.99" in correction and "tool" in correction


def test_numbers_still_invented_after_one_correction_are_flagged():
    fake = FakeLLM([text_response("ROAS is 9.99."), text_response("ROAS is 9.99.")])
    answer = Copilot(client=fake, api=local_api).ask("What's TikTok's ROAS?")
    assert answer.unverified_numbers == ["9.99"]


def test_numbers_from_the_question_need_no_tool():
    fake = FakeLLM([text_response("I can only help with marketing, not your $300 question.")])
    assert Copilot(client=fake, api=local_api).ask("Can I spend $300 on a TV?").unverified_numbers == []


def test_rate_limit_becomes_a_clear_error():
    quota = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(RateLimited):
        Copilot(client=FakeLLM([quota]), api=local_api).ask("Hi")


def test_brief_outages_are_retried_but_not_forever():
    outage = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
    waits = []
    fake = FakeLLM([outage, outage, text_response("Answer.")])
    assert Copilot(client=fake, api=local_api, sleep=waits.append).ask("Hi").text == "Answer."
    assert waits == [2, 4]
    with pytest.raises(CopilotError):
        Copilot(client=FakeLLM([outage] * 3), api=local_api, sleep=lambda s: None).ask("Hi")


def test_endless_tool_calls_are_stopped():
    fake = FakeLLM([call_response("get_model_info", {})] * 10)
    with pytest.raises(CopilotError):
        Copilot(client=fake, api=local_api).ask("Loop forever")
