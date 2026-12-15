"""Run the copilot on every case in evals/cases.yaml and write a scorecard.

The LLM is the real one (Gemini, so GEMINI_API_KEY must be set); the measurement API runs in-process, so the
copilot sees exactly the committed model. Calls are paced to stay under the free tier's 15 requests a minute;
a full run makes about 50 requests and takes about 5 minutes.

    python -m evals.run                        # all cases
    python -m evals.run --only budget_6000     # one or more cases by id

Writes evals/results/latest.json (every answer, tool call and failure), evals/results/scorecard.md, and
appends a line to evals/results/history.csv so runs can be compared over time.
"""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import yaml

from copilot.agent import DEFAULT_MODEL, Copilot, CopilotError, RateLimited
from copilot.prompts import SYSTEM_PROMPT
from copilot.tools import ToolError
from evals.checks import check_case

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MIN_SECONDS_BETWEEN_CALLS = 4.5   # 15 requests/min on the free tier, with a little room


def local_api():
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)

    def call(method, path, body=None):
        response = client.request(method, path, json=body)
        if response.status_code >= 400:
            detail = response.json().get("detail")
            if isinstance(detail, list):
                detail = "; ".join(d.get("msg", str(d)) for d in detail)
            raise ToolError(str(detail))
        return response.json()

    return call


class PacedClient:
    """Wraps the Gemini client so consecutive calls are at least MIN_SECONDS_BETWEEN_CALLS apart."""

    def __init__(self, client):
        self._client, self._last, self.calls = client, 0.0, 0
        self.models = self

    def generate_content(self, **kwargs):
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        self.calls += 1
        return self._client.models.generate_content(**kwargs)


def run_case(case: dict, client, api) -> dict:
    turns = case.get("turns") or [case["question"]]
    started = time.monotonic()
    for attempt in range(2):
        copilot = Copilot(client=client, api=api, model=os.environ.get("GEMINI_MODEL"))
        try:
            answers = [copilot.ask(turn) for turn in turns]
            break
        except RateLimited:
            if attempt == 0:
                print("    rate limited; waiting 65 s and retrying")
                time.sleep(65)
                continue
            return {"id": case["id"], "passed": False, "failures": ["rate limited twice"]}
        except CopilotError as error:
            return {"id": case["id"], "passed": False, "failures": [f"error: {error}"]}

    final = answers[-1]
    calls = [asdict(c) for a in answers for c in a.tool_calls]
    final_calls = [asdict(c) for c in final.tool_calls]
    # Tool and argument checks look at the final turn; numbers may trace to anything earlier in the conversation
    context = " ".join(turns) + " " + " ".join(a.text for a in answers[:-1])
    failures = check_case(case, final.text, final_calls, context, [c["result"] for c in calls])
    return {
        "id": case["id"],
        "turns": turns,
        "passed": not failures,
        "failures": failures,
        "answer": final.text,
        "tool_calls": [{"name": c["name"], "args": c["args"]} for c in calls],
        "llm_calls": sum(a.llm_calls for a in answers),
        "unverified_numbers": final.unverified_numbers,
        "seconds": round(time.monotonic() - started, 1),
    }


def write_reports(results: list[dict], model: str, prompt_version: str, cases_version: str,
                  llm_calls: int) -> None:
    RESULTS.mkdir(exist_ok=True)
    passed = sum(r["passed"] for r in results)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    meta = {"run_at": stamp, "model": model, "prompt_version": prompt_version, "cases_version": cases_version,
            "passed": passed, "total": len(results), "llm_requests": llm_calls}
    (RESULTS / "latest.json").write_text(json.dumps({"meta": meta, "cases": results}, indent=2))

    lines = [
        "# Copilot scorecard", "",
        f"**{passed} of {len(results)} cases passed** · model `{model}` · prompt `{prompt_version}` · "
        f"cases `{cases_version}` · "
        f"{llm_calls} LLM requests · {stamp}", "",
        "| Case | Result | Tools called | Failures |", "| --- | --- | --- | --- |",
    ]
    for r in results:
        tools = ", ".join(sorted({c["name"] for c in r.get("tool_calls", [])})) or "none"
        fails = "<br>".join(f.replace("|", "\\|") for f in r["failures"]) or ""
        lines.append(f"| `{r['id']}` | {'pass' if r['passed'] else '**FAIL**'} | {tools} | {fails} |")
    (RESULTS / "scorecard.md").write_text("\n".join(lines) + "\n")

    history = RESULTS / "history.csv"
    if not history.exists():
        history.write_text("run_at,model,prompt_version,cases_version,passed,total\n")
    with history.open("a") as f:
        f.write(f"{stamp},{model},{prompt_version},{cases_version},{passed},{len(results)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="case ids to run")
    args = parser.parse_args()

    from google import genai

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        secrets = Path(".streamlit/secrets.toml")
        if secrets.exists():
            import tomllib
            key = tomllib.loads(secrets.read_text()).get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY (or put it in .streamlit/secrets.toml)")

    cases_text = (HERE / "cases.yaml").read_text()
    cases = yaml.safe_load(cases_text)
    cases_version = hashlib.sha256(cases_text.encode()).hexdigest()[:8]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    client = PacedClient(genai.Client(api_key=key))
    api = local_api()
    model = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    prompt_version = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8]
    print(f"Running {len(cases)} cases with {model}, prompt {prompt_version}, cases {cases_version}\n")

    results = []
    for case in cases:
        result = run_case(case, client, api)
        results.append(result)
        mark = "pass" if result["passed"] else "FAIL"
        print(f"  {mark}  {case['id']}")
        for failure in result["failures"]:
            print(f"        - {failure}")

    if args.only:
        print("\n(--only run: reports not written)")
    else:
        write_reports(results, model, prompt_version, cases_version, client.calls)
        print(f"\nWrote {RESULTS / 'scorecard.md'}")
    print(f"\n{sum(r['passed'] for r in results)} of {len(results)} passed, {client.calls} LLM requests")


if __name__ == "__main__":
    main()
