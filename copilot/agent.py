"""The copilot: an LLM that answers questions by calling the measurement API as tools.

The loop: send the question and the tool list to the LLM. If it asks for tools, run them against the API and
send the results back. Repeat until it answers in text (or MAX_STEPS is reached). Every tool call and result is
recorded in the Answer, so the app can show its working and the evals can check each number against it.

LLM: Google Gemini (free tier) through the google-genai SDK. Set GEMINI_API_KEY; optionally GEMINI_MODEL.

    from copilot.agent import Copilot
    print(Copilot().ask("Which channel should get more budget?").text)
"""

import os
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import errors, types

from copilot.grounding import untraced_numbers
from copilot.prompts import SYSTEM_PROMPT
from copilot.tools import TOOL_SPECS, ApiCaller, http_caller, run_tool

# Free tier limits per project (Dec 2026): 3.5 Flash Lite allows 15 requests/min and 500/day; the bigger Flash
# models only 5/min and 20/day, which a public demo would exhaust in a few questions.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 6          # LLM calls per question; a typical question needs 2 or 3
HISTORY_TURNS = 6      # earlier questions and answers kept as context for follow-ups
RETRY_WAITS = (2, 4)   # seconds to wait before retrying when the LLM service is briefly unavailable
TRANSIENT_CODES = {500, 502, 503, 504}
REGROUND_ATTEMPTS = 1  # times an answer with untraceable numbers is sent back for correction
REGROUND_MESSAGE = (
    "Your answer contains numbers that do not appear in any tool result in this conversation: {numbers}. "
    "Do not state numbers you did not get from a tool. Call the tools you need, then answer again using only "
    "their numbers."
)


class CopilotError(Exception):
    pass


class RateLimited(CopilotError):
    """The free tier's requests-per-minute limit was hit."""


@dataclass
class ToolCall:
    name: str
    args: dict
    result: dict


@dataclass
class Answer:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    llm_calls: int = 0
    unverified_numbers: list[str] = field(default_factory=list)  # still untraceable after a correction


def build_config() -> types.GenerateContentConfig:
    declarations = [
        types.FunctionDeclaration(name=s["name"], description=s["description"],
                                  parameters_json_schema=s["parameters"])
        for s in TOOL_SPECS
    ]
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[types.Tool(function_declarations=declarations)],
        # We run the tools ourselves, so every call can be recorded and checked
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )


class Copilot:
    def __init__(self, client=None, api: ApiCaller | None = None, model: str | None = None,
                 api_key: str | None = None, sleep=time.sleep):
        if client is None:
            key = api_key or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise CopilotError("GEMINI_API_KEY is not set")
            client = genai.Client(api_key=key)
        self.client = client
        self.api = api or http_caller()
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        self.config = build_config()
        self.sleep = sleep
        self.history: list[types.Content] = []  # past questions and final answers only, not tool traffic

    def _generate(self, contents: list[types.Content]):
        """One LLM call. Brief outages (5xx, common on the free tier) are retried; rate limits are not."""
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=self.config)
            except errors.APIError as error:
                code = getattr(error, "code", None)
                if code == 429:
                    raise RateLimited("The free LLM tier is busy. Wait a minute and ask again.") from error
                if code in TRANSIENT_CODES and attempt < len(RETRY_WAITS):
                    self.sleep(RETRY_WAITS[attempt])
                    continue
                if code in TRANSIENT_CODES:
                    raise CopilotError("The LLM service is temporarily unavailable. Try again shortly.") from error
                raise CopilotError(f"The LLM request failed ({code}).") from error

    def ask(self, question: str) -> Answer:
        question_content = types.Content(role="user", parts=[types.Part.from_text(text=question)])
        contents = [*self.history, question_content]
        calls: list[ToolCall] = []
        # Numbers may also come from the question or from earlier answers in this conversation
        context = " ".join(p.text or "" for c in contents for p in (c.parts or []))
        regrounds = 0

        for step in range(1, MAX_STEPS + 1):
            response = self._generate(contents)
            if not response.candidates or response.candidates[0].content is None:
                raise CopilotError("The LLM returned no answer.")
            function_calls = response.function_calls or []
            if not function_calls:
                text = (response.text or "").strip()
                untraced = untraced_numbers(text, [c.result for c in calls], context)
                if untraced and regrounds < REGROUND_ATTEMPTS:
                    # Grounding guard: an answer with numbers no tool supplied is sent back, not shown
                    regrounds += 1
                    contents.append(response.candidates[0].content)
                    contents.append(types.Content(role="user", parts=[types.Part.from_text(
                        text=REGROUND_MESSAGE.format(numbers=", ".join(untraced)))]))
                    continue
                self.history = [*self.history, question_content,
                                types.Content(role="model", parts=[types.Part.from_text(text=text)])]
                self.history = self.history[-2 * HISTORY_TURNS:]
                return Answer(text=text, tool_calls=calls, llm_calls=step, unverified_numbers=untraced)

            # Keep the model's turn as-is (it carries the signatures Gemini needs), then answer each call
            contents.append(response.candidates[0].content)
            parts = []
            for fc in function_calls:
                args = dict(fc.args or {})
                result = run_tool(fc.name, args, self.api)
                calls.append(ToolCall(name=fc.name, args=args, result=result))
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=getattr(fc, "id", None), name=fc.name, response=result)))
            contents.append(types.Content(role="user", parts=parts))

        raise CopilotError(f"No answer after {MAX_STEPS} steps. Try a more specific question.")

    def reset(self) -> None:
        self.history = []
