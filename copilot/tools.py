"""The copilot's tools: each one is a call to the Marketing Measurement API.

The LLM never sees the model or the data, only what these tools return. That is the point: every number
in an answer can be traced to a tool call, and the tool results are kept so the app can show them and the
evals can check them.

Results are trimmed before they go to the LLM (rounded, curves thinned to a few points) so a question
costs fewer tokens and the rate-limited free tier goes further.
"""

import os
from collections.abc import Callable
from typing import Any

import requests

DEFAULT_API_URL = "https://marketing-measurement-api-418287038513.us-central1.run.app"
CHANNELS = ["paid_search", "paid_social", "tiktok", "display", "email"]

# (method, path, json body) -> parsed JSON. Raises ToolError for API errors.
ApiCaller = Callable[[str, str, dict | None], Any]


class ToolError(Exception):
    """An error the LLM should see and can fix (e.g. a budget outside the allowed range)."""


def http_caller(base_url: str | None = None, timeout: float = 60) -> ApiCaller:
    base = (base_url or os.environ.get("API_URL") or DEFAULT_API_URL).rstrip("/")

    def call(method: str, path: str, body: dict | None = None) -> Any:
        try:
            response = requests.request(method, base + path, json=body, timeout=timeout)
        except requests.RequestException as error:
            raise ToolError(f"the model API could not be reached ({error.__class__.__name__})") from error
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if isinstance(detail, list):
                detail = "; ".join(d.get("msg", str(d)) for d in detail)
            raise ToolError(str(detail))
        return response.json()

    return call


# ---- what the LLM is told about each tool (JSON Schema)

_SPEND_PROPERTIES = {ch: {"type": "number", "minimum": 0, "description": f"Daily spend on {ch} in USD"}
                     for ch in CHANNELS}

TOOL_SPECS: list[dict] = [
    {
        "name": "get_channel_summary",
        "description": "For every channel: today's daily spend, the ROAS the ad platform reports, the model's "
                       "incremental ROAS (iROAS, average return per $1) and marginal iROAS (return on the next "
                       "$1 per day), each with a 94% interval and a verdict, and the daily spend range the brand "
                       "has tried. Start here for most questions.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_response_curve",
        "description": "How much revenue one channel adds per day at different daily spend levels (diminishing "
                       "returns), other channels held at today's plan. Points outside the tried range are "
                       "extrapolation.",
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "enum": CHANNELS},
                "max_daily_spend": {"type": "number", "description": "Highest daily spend to show, USD. "
                                                                     "Default: twice today's spend."},
            },
            "required": ["channel"],
        },
    },
    {
        "name": "run_scenario",
        "description": "Estimate what happens if daily spend changes. Give the new daily spend (USD per day, "
                       "not the change) for the channels that change; the others stay at today's level. "
                       "Returns revenue change per day with a 94% interval, the spend change, the probability "
                       "the change pays for itself, and whether the model is extrapolating.",
        "parameters": {
            "type": "object",
            "properties": {"daily_spend": {"type": "object", "properties": _SPEND_PROPERTIES}},
            "required": ["daily_spend"],
        },
    },
    {
        "name": "optimize_budget",
        "description": "Recommend how to split a total daily budget across channels to maximize expected "
                       "revenue, keeping each channel between a floor and a ceiling relative to today's spend.",
        "parameters": {
            "type": "object",
            "properties": {
                "total_daily_budget": {"type": "number", "description": "USD per day. Default: today's total."},
                "min_share_of_current": {"type": "number", "minimum": 0, "maximum": 1,
                                         "description": "Each channel's floor as a share of today's spend. "
                                                        "Default 0.5."},
                "max_share_of_current": {"type": "number", "minimum": 1, "maximum": 3,
                                         "description": "Each channel's ceiling as a share of today's spend. "
                                                        "Default 1.5."},
            },
        },
    },
    {
        "name": "get_model_info",
        "description": "Which model is answering: method, training period, number of posterior samples.",
        "parameters": {"type": "object", "properties": {}},
    },
]


# ---- trimming results for the LLM

def _r(x: float, digits: int = 2) -> float:
    return round(float(x), digits)


def _iv(iv: dict, digits: int = 2) -> dict:
    return {"estimate": _r(iv["estimate"], digits), "low_94": _r(iv["low"], digits), "high_94": _r(iv["high"], digits)}


def verdict(iv: dict) -> str:
    """Is $1 here worth more than $1? Called in code, not by the LLM: only when the whole 94% interval agrees."""
    if iv["low"] > 1:
        return "profitable"
    if iv["high"] < 1:
        return "losing money"
    return "uncertain"


def _probability(p: float | None) -> float | str | None:
    """1,000 posterior samples can't show certainty, so the extremes are reported as bounds."""
    if p is None:
        return None
    if p > 0.99:
        return ">0.99"
    if p < 0.01:
        return "<0.01"
    return _r(p, 3)


def _channel_summary(rows: list[dict]) -> dict:
    return {"channels": [
        {
            "channel": r["channel"],
            "daily_spend_today": _r(r["current_daily_spend"], 0),
            "platform_reported_roas": None if r.get("platform_reported_roas") is None
            else _r(r["platform_reported_roas"]),
            "iroas": _iv(r["iroas"]),
            "iroas_verdict": verdict(r["iroas"]),
            "marginal_iroas": _iv(r["marginal_iroas"]),
            "next_dollar_verdict": verdict(r["marginal_iroas"]),
            "tried_daily_spend_range": [_r(r["observed_daily_spend"]["min"], 0),
                                        _r(r["observed_daily_spend"]["max"], 0)],
        }
        for r in rows
    ]}


def _comparison(result: dict) -> dict:
    out = {
        "total_daily_budget": {"today": _r(result["daily_budget"]["current"], 0),
                               "scenario": _r(result["daily_budget"]["scenario"], 0)},
        "spend_change_per_day": _r(result["spend_change_per_day"], 0),
        "revenue_change_per_day": _iv(result["total_revenue_change_per_day"], 0),
        "probability_pays_off": _probability(result.get("probability_pays_off")),
        "extrapolating": result["extrapolating"],
        "channels": [
            {"channel": c["channel"], "daily_spend_today": _r(c["current_daily_spend"], 0),
             "daily_spend_scenario": _r(c["scenario_daily_spend"], 0),
             "spend_change_per_day": _r(c["scenario_daily_spend"] - c["current_daily_spend"], 0),
             "revenue_change_per_day": _iv(c["revenue_change_per_day"], 0),
             "outside_tried_range": c["outside_observed_range"]}
            for c in result["channels"]
        ],
    }
    return out


def _curve(result: dict, keep: int = 11) -> dict:
    points = result["points"]
    step = max(1, (len(points) - 1) // (keep - 1))
    chosen = points[::step]
    if chosen[-1] is not points[-1]:
        chosen.append(points[-1])
    return {
        "channel": result["channel"],
        "daily_spend_today": _r(result["current_daily_spend"], 0),
        "points": [{"daily_spend": _r(p["daily_spend"], 0), "revenue_added_per_day": _iv(p, 0),
                    "outside_tried_range": p["outside_observed_range"]} for p in chosen],
    }


# ---- running a tool

def run_tool(name: str, args: dict, api: ApiCaller) -> dict:
    """Execute one tool call. API errors come back as {"error": ...} so the LLM can correct itself."""
    args = dict(args or {})
    try:
        if name == "get_channel_summary":
            return _channel_summary(api("GET", "/channels", None))
        if name == "get_model_info":
            info = api("GET", "/model", None)
            return {k: info[k] for k in ("name", "description", "trained_on", "posterior_draws") if k in info}
        if name == "get_response_curve":
            channel = args.get("channel")
            if channel not in CHANNELS:
                raise ToolError(f"channel must be one of {CHANNELS}")
            path = f"/channels/{channel}/response-curve?points=21"
            if args.get("max_daily_spend"):
                path += f"&max_spend={float(args['max_daily_spend']):.0f}"
            return _curve(api("GET", path, None))
        if name == "run_scenario":
            spend = {ch: float(v) for ch, v in (args.get("daily_spend") or {}).items()}
            return _comparison(api("POST", "/scenarios", {"daily_spend": spend}))
        if name == "optimize_budget":
            body = {}
            if args.get("total_daily_budget"):
                body["total_budget"] = float(args["total_daily_budget"])
            for key in ("min_share_of_current", "max_share_of_current"):
                if args.get(key) is not None:
                    body[key] = float(args[key])
            result = api("POST", "/optimize", body)
            out = _comparison(result)
            out["bounds_as_share_of_today"] = result["bounds"]
            return out
        raise ToolError(f"unknown tool {name!r}")
    except ToolError as error:
        return {"error": str(error)}
    except (TypeError, ValueError, KeyError) as error:
        return {"error": f"bad arguments for {name}: {error}"}
