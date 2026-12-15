"""Marketing Measurement Copilot: the front end.

A thin client over the live API (Cloud Run). Every number on this page comes from the API, which serves the
Bayesian media mix model; the app only asks questions and draws the answers.

Run locally:   streamlit run app/streamlit_app.py
Point it at another API (e.g. a local one):   API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py
"""

import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Streamlit runs this file from app/, so make the repository's packages (copilot/) importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.agent import Copilot, CopilotError, RateLimited  # noqa: E402
from copilot.tools import http_caller  # noqa: E402

DEFAULT_API_URL = "https://marketing-measurement-api-418287038513.us-central1.run.app"
REPO_URL = "https://github.com/shayanraja123/marketing-measurement-copilot"
TIMEOUT_SECONDS = 60  # the API scales to zero, so the first request may wait for it to start

CHANNEL_NAMES = {"paid_search": "Paid search", "paid_social": "Paid social", "tiktok": "TikTok",
                 "display": "Display", "email": "Email"}
MODEL_COLOR = "#257de0"     # the model's estimate
PLATFORM_COLOR = "#f47230"  # what the platforms claim
MUTED = "#9c9c9c"           # reference lines and the current plan


def setting(name: str) -> str | None:
    """From an environment variable, else Streamlit secrets (the app's settings on Streamlit Cloud)."""
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except Exception:  # no secrets file: fine
            value = None
    return value


def api_url() -> str:
    return (setting("API_URL") or DEFAULT_API_URL).rstrip("/")


class ApiError(Exception):
    pass


def call(method: str, path: str, body: dict | None = None) -> dict | list:
    try:
        response = requests.request(method, api_url() + path, json=body, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        raise ApiError(f"Couldn't reach the model API ({error.__class__.__name__}). Try again in a moment.") from error
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        if isinstance(detail, list):  # FastAPI validation errors: a list of {loc, msg, ...}
            detail = "; ".join(d.get("msg", str(d)) for d in detail)
        raise ApiError(str(detail))
    return response.json()


# Cached so moving a widget doesn't re-ask the API the same question. The body is passed as a JSON string
# so the cache can hash it.
@st.cache_data(ttl=3600, show_spinner=False)
def get(path: str) -> dict | list:
    return call("GET", path)


@st.cache_data(ttl=3600, show_spinner=False)
def post(path: str, body_json: str) -> dict:
    return call("POST", path, json.loads(body_json))


def name(channel: str) -> str:
    return CHANNEL_NAMES.get(channel, channel)


def money(value: float, signed: bool = False) -> str:
    if abs(value) < 0.5:  # avoid "-$0" from rounding
        return "$0"
    sign = "+" if signed and value > 0 else ("-" if value < 0 else "")
    return f"{sign}${abs(value):,.0f}"


def chance(p: float) -> str:
    """A probability without false certainty: 0.998 is ">99%", not "100%"."""
    if p > 0.99:
        return ">99%"
    if p < 0.01:
        return "<1%"
    return f"{p:.0%}"


def interval_text(iv: dict, fmt: str = "{:.2f}") -> str:
    return f"{fmt.format(iv['low'])} to {fmt.format(iv['high'])}"


def pays_off_text(result: dict) -> str:
    p = result.get("probability_pays_off")  # missing only while an older API is still deployed
    return chance(p) if p is not None else "n/a"


def verdict(iv: dict) -> str:
    """Is $1 of this channel worth more than $1? Only a call when the whole 94% interval agrees."""
    if iv["low"] > 1:
        return "Profitable"
    if iv["high"] < 1:
        return "Losing money"
    return "Uncertain"


# ---- page

st.set_page_config(page_title="Marketing Measurement Copilot", page_icon="📈", layout="wide")
st.title("Marketing Measurement Copilot")
st.markdown(
    "**Which ad dollars actually drive sales?** Ad platforms credit themselves with every sale their ads touched, "
    "including sales that would have happened anyway. This app shows what each channel *really* returns, "
    "estimated by a Bayesian media mix model, and where the next dollar should go."
)

try:
    with st.spinner("Waking up the model API (the first visit can take about 10 seconds) ..."):
        info = get("/model")
        channels = get("/channels")
except ApiError as error:
    st.error(str(error))
    st.stop()

st.caption(
    f"Brand: Saguaro Supply Co. (simulated, so the model can be graded against the known truth). "
    f"Model: {info['description']}, trained on {info['trained_on'][0]} to {info['trained_on'][1]}, "
    f"{info['posterior_draws']:,} posterior samples. [Code and method]({REPO_URL})"
)

summary = pd.DataFrame([
    {
        "channel": c["channel"],
        "Channel": name(c["channel"]),
        "spend": c["current_daily_spend"],
        "platform": c.get("platform_reported_roas"),
        "iroas": c["iroas"]["estimate"],
        "iroas_low": c["iroas"]["low"],
        "iroas_high": c["iroas"]["high"],
        "marginal": c["marginal_iroas"]["estimate"],
        "marginal_low": c["marginal_iroas"]["low"],
        "marginal_high": c["marginal_iroas"]["high"],
        "verdict": verdict(c["iroas"]),
        "observed_min": c["observed_daily_spend"]["min"],
        "observed_max": c["observed_daily_spend"]["max"],
    }
    for c in channels
])
order = summary["Channel"].tolist()
current_plan = dict(zip(summary["channel"], summary["spend"]))
total_budget = float(summary["spend"].sum())

tab_copilot, tab_returns, tab_curves, tab_whatif, tab_optimize = st.tabs(
    ["Ask the copilot", "What each channel returns", "Diminishing returns", "What if?", "Recommended budget"])

# ---- 0. copilot

QUESTION_LIMIT = 15  # per visit: the free LLM tier is shared by every visitor
EXAMPLES = [
    "Which channels deserve more budget, and which less?",
    "Should I move $300 a day from TikTok to paid social?",
    "Why is the platform's ROAS so different from the model's?",
    "What's the best split of a $6,000 daily budget?",
]


def show_working(tool_calls: list) -> None:
    if not tool_calls:
        return
    with st.expander(f"How I got this: {len(tool_calls)} call{'s' if len(tool_calls) != 1 else ''} to the model"):
        for call in tool_calls:
            st.markdown(f"**{call.name}**" + (f"  `{json.dumps(call.args)}`" if call.args else ""))
            st.json(call.result, expanded=False)


with tab_copilot:
    st.subheader("Ask in plain English")
    st.markdown(
        "The copilot is an LLM that answers by calling the same model API as the other tabs. Every number it "
        "gives comes from those calls, and you can check them under **How I got this**."
    )
    gemini_key = setting("GEMINI_API_KEY")
    if not gemini_key:
        st.info("The copilot is switched off here: no GEMINI_API_KEY is set. The other tabs still work.")
    else:
        if "copilot" not in st.session_state:
            st.session_state.copilot = Copilot(api=http_caller(api_url()), api_key=gemini_key,
                                               model=setting("GEMINI_MODEL"))
            st.session_state.chat = []
        chat = st.session_state.chat

        # The conversation goes in this container, so new messages appear above the input box, not below it
        conversation = st.container()
        with conversation:
            for message in chat:
                with st.chat_message(message["role"]):
                    st.markdown(message["text"])
                    show_working(message.get("tool_calls", []))

        examples = st.empty()  # cleared as soon as a question is asked, so it never shows under an answer
        if not chat:
            with examples.container():
                st.caption("Try one of these:")
                cols = st.columns(len(EXAMPLES))
                for col, example in zip(cols, EXAMPLES):
                    if col.button(example, width="stretch"):
                        st.session_state.pending_question = example
                        st.rerun()

        asked = sum(m["role"] == "user" for m in chat)
        typed = st.chat_input("Ask about channels, returns or budget", disabled=asked >= QUESTION_LIMIT)
        question = typed or st.session_state.pop("pending_question", None)
        if asked >= QUESTION_LIMIT:
            st.info(f"This demo allows {QUESTION_LIMIT} questions per visit, because the free LLM tier is "
                    "shared. Reload the page to start over.")
        elif question:
            examples.empty()
            chat.append({"role": "user", "text": question})
            with conversation, st.chat_message("user"):
                st.markdown(question)
            with conversation, st.chat_message("assistant"):
                try:
                    with st.spinner("Checking the model ..."):
                        answer = st.session_state.copilot.ask(question)
                except RateLimited as error:
                    chat.pop()
                    st.warning(str(error))
                except CopilotError as error:
                    chat.pop()
                    st.error(str(error))
                else:
                    st.markdown(answer.text)
                    if answer.unverified_numbers:
                        st.warning("These numbers could not be traced to the model: "
                                   f"{', '.join(answer.unverified_numbers)}. Treat them with caution.")
                    show_working(answer.tool_calls)
                    chat.append({"role": "assistant", "text": answer.text, "tool_calls": answer.tool_calls})

        if chat and st.button("Clear the conversation"):
            st.session_state.chat = []
            st.session_state.copilot.reset()
            st.rerun()

# ---- 1. platform-reported vs model

with tab_returns:
    st.subheader("Platforms over-claim. Here's what each dollar really brings back.")
    st.markdown(
        "**Platform-reported ROAS** is the revenue each ad platform attributes to itself per $1. "
        "**Incremental ROAS (iROAS)** is the revenue the ads actually *caused*: the model's estimate, with its "
        "94% interval. Below **1.0** (the dashed line), a channel brings back less than it costs."
    )
    long = pd.concat([
        summary.assign(measure="Platform-reported ROAS", value=summary["platform"], low=None, high=None),
        summary.assign(measure="Model iROAS (94% interval)", value=summary["iroas"],
                       low=summary["iroas_low"], high=summary["iroas_high"]),
    ])[["Channel", "measure", "value", "low", "high"]].dropna(subset=["value"])
    color = alt.Color("measure:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=["Platform-reported ROAS", "Model iROAS (94% interval)"],
                                      range=[PLATFORM_COLOR, MODEL_COLOR]))
    y = alt.Y("Channel:N", sort=order, title=None)
    x_scale = alt.Scale(type="log", domain=[0.01, 30], clamp=True, nice=False)
    tooltip = [alt.Tooltip("Channel:N"), alt.Tooltip("measure:N", title="Measure"),
               alt.Tooltip("value:Q", title="Revenue per $1", format=".2f"),
               alt.Tooltip("low:Q", title="94% low", format=".2f"),
               alt.Tooltip("high:Q", title="94% high", format=".2f")]
    base = alt.Chart(long).encode(y=y)
    bars = base.transform_filter("datum.low != null").mark_rule(strokeWidth=2, color=MODEL_COLOR).encode(
        x=alt.X("low:Q", scale=x_scale), x2="high:Q")
    dots = base.mark_point(filled=True, size=110, opacity=1).encode(
        x=alt.X("value:Q", scale=x_scale, title="Revenue per $1 of spend (log scale)"),
        color=color, shape=alt.Shape("measure:N", legend=None), tooltip=tooltip)
    breakeven = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(x="x:Q")
    st.altair_chart((breakeven + bars + dots).properties(height=280))

    table = pd.DataFrame({
        "Channel": summary["Channel"],
        "Daily spend": summary["spend"].map(money),
        "Platform says": summary["platform"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "n/a"),
        "Model iROAS": summary["iroas"].map("{:.2f}".format),
        "94% interval": [f"{lo:.2f} to {hi:.2f}" for lo, hi in zip(summary["iroas_low"], summary["iroas_high"])],
        "Next $1 returns": summary["marginal"].map("{:.2f}".format),
        "Verdict": summary["verdict"],
    })
    st.dataframe(table, hide_index=True)
    st.caption(
        "**Next $1 returns** (marginal iROAS) is what one more dollar a day would bring at today's spend. "
        "It is lower than the average because returns diminish, and it is what budget decisions should use. "
        "Verdicts are only called when the whole 94% interval is on one side of 1.0."
    )

# ---- 2. response curves

with tab_curves:
    st.subheader("Each extra dollar buys less")
    choice = st.selectbox("Channel", order, index=order.index("Paid social"))
    channel = summary.loc[summary["Channel"] == choice].iloc[0]
    try:
        top = max(2 * channel["spend"], 1.1 * channel["observed_max"])
        curve = get(f"/channels/{channel['channel']}/response-curve?points=61&max_spend={top:.0f}")
    except ApiError as error:
        st.error(str(error))
        st.stop()
    points = pd.DataFrame(curve["points"])
    tried = pd.DataFrame({"start": [channel["observed_min"]], "end": [channel["observed_max"]]})
    shade = alt.Chart(tried).mark_rect(opacity=0.12, color=MUTED).encode(
        x="start:Q", x2="end:Q", tooltip=alt.value(None))
    x = alt.X("daily_spend:Q", title="Daily spend ($)", axis=alt.Axis(format="$,.0f"))
    curve_tooltip = [alt.Tooltip("daily_spend:Q", title="Daily spend", format="$,.0f"),
                     alt.Tooltip("estimate:Q", title="Revenue added", format="$,.0f"),
                     alt.Tooltip("low:Q", title="94% low", format="$,.0f"),
                     alt.Tooltip("high:Q", title="94% high", format="$,.0f"),
                     alt.Tooltip("outside_observed_range:N", title="Extrapolating?")]
    band = alt.Chart(points).mark_area(opacity=0.2, color=MODEL_COLOR).encode(
        x=x, y="low:Q", y2="high:Q", tooltip=curve_tooltip)
    line = alt.Chart(points).mark_line(strokeWidth=2, color=MODEL_COLOR).encode(
        x=x, y=alt.Y("estimate:Q", title="Revenue the channel adds per day ($)", axis=alt.Axis(format="$,.0f")),
        tooltip=curve_tooltip)
    now = alt.Chart(pd.DataFrame({"x": [curve["current_daily_spend"]], "label": ["today"]}))
    now_rule = now.mark_rule(strokeDash=[4, 4], color=MUTED).encode(x="x:Q")
    now_text = now.mark_text(align="left", dx=4, color=MUTED).encode(x="x:Q", y=alt.value(12), text="label:N")
    st.altair_chart((shade + band + line + now_rule + now_text).properties(height=360))
    c1, c2, c3 = st.columns(3)
    c1.metric("Spend today", f"{money(channel['spend'])}/day")
    c2.metric("Average return (iROAS)", f"{channel['iroas']:.2f}")
    c3.metric("Next $1 returns", f"{channel['marginal']:.2f}",
              help="Marginal iROAS: the slope of the curve at today's spend")
    st.caption(
        "Line: the model's estimate. Blue band: 94% interval. Grey area: the daily spend range the brand has "
        "actually tried. Outside it the model is extrapolating, so treat those numbers with care."
    )

# ---- 3. scenario

with tab_whatif:
    st.subheader("Try a different plan")
    st.markdown("Set a daily spend for each channel. The model estimates how revenue would change, with its "
                "uncertainty.")
    with st.form("scenario"):
        cols = st.columns(len(summary))
        plan = {}
        for col, row in zip(cols, summary.itertuples()):
            plan[row.channel] = col.number_input(
                f"{row.Channel} ($/day)", min_value=0.0, max_value=float(round(row.spend * 3, -1)),
                value=float(row.spend), step=25.0, format="%.0f", key=f"whatif_{row.channel}")
        submitted = st.form_submit_button("Estimate the impact", type="primary")
    unchanged = all(abs(plan[ch] - current_plan[ch]) < 0.5 for ch in plan)
    if submitted and unchanged:
        st.info("That's today's plan. Change a channel's daily spend, then estimate the impact.")
    elif submitted:
        try:
            result = post("/scenarios", json.dumps({"daily_spend": plan}, sort_keys=True))
        except ApiError as error:
            st.error(str(error))
        else:
            rev = result["total_revenue_change_per_day"]
            extra_spend = result["spend_change_per_day"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Spend change", f"{money(extra_spend, signed=True)}/day")
            c2.metric("Revenue change", f"{money(rev['estimate'], signed=True)}/day",
                      help=f"94% interval: {money(rev['low'], True)} to {money(rev['high'], True)} per day")
            c3.metric("Revenue minus spend change", f"{money(rev['estimate'] - extra_spend, signed=True)}/day")
            c4.metric("Chance it pays for itself", pays_off_text(result),
                      help="Share of the model's 1,000 posterior samples in which the revenue change is larger "
                           "than the spend change")
            st.caption(f"Revenue change, 94% interval: {money(rev['low'], True)} to {money(rev['high'], True)} "
                       "per day.")
            if result["extrapolating"]:
                st.warning("Some channels are outside the spend range the brand has tried, so the model is "
                           "extrapolating there. Treat those estimates with extra caution.")
            rows = [{"Channel": name(c["channel"]), "Today": money(c["current_daily_spend"]),
                     "Scenario": money(c["scenario_daily_spend"]),
                     "Revenue change/day": money(c["revenue_change_per_day"]["estimate"], signed=True),
                     "94% interval": f"{money(c['revenue_change_per_day']['low'], True)} to "
                                     f"{money(c['revenue_change_per_day']['high'], True)}",
                     "Extrapolating": "yes" if c["outside_observed_range"] else ""}
                    for c in result["channels"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True)

# ---- 4. optimizer

with tab_optimize:
    st.subheader("Where should the budget go?")
    st.markdown("The optimizer splits a daily budget to maximize expected revenue, keeping each channel "
                "within limits around today's spend so the plan stays close to what the model has seen.")
    with st.form("optimize"):
        c1, c2 = st.columns(2)
        budget = c1.number_input("Total daily budget ($)", min_value=0.0, value=float(round(total_budget)),
                                 step=100.0, help=f"Today's total: {money(total_budget)} per day")
        limits = c2.slider("Each channel's spend, as a share of today's", min_value=0, max_value=300,
                           value=(50, 150), step=10, format="%d%%")
        run = st.form_submit_button("Recommend a plan", type="primary")
    if run and limits[0] > 100:
        st.error("The lower limit can't be above 100% of today's spend.")
    elif run:
        body = {"total_budget": budget, "min_share_of_current": limits[0] / 100,
                "max_share_of_current": max(limits[1], 100) / 100}
        try:
            with st.spinner("Optimizing ..."):
                result = post("/optimize", json.dumps(body, sort_keys=True))
        except ApiError as error:
            st.error(str(error))
        else:
            rev = result["total_revenue_change_per_day"]
            extra_spend = result["spend_change_per_day"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Expected revenue change", f"{money(rev['estimate'], signed=True)}/day",
                      help=f"94% interval: {money(rev['low'], True)} to {money(rev['high'], True)} per day")
            c2.metric("Spend change", f"{money(extra_spend, signed=True)}/day")
            c3.metric("Chance it pays for itself", pays_off_text(result),
                      help="Share of the model's 1,000 posterior samples in which the revenue change is larger "
                           "than the spend change")

            alloc = pd.DataFrame([
                {"Channel": name(c["channel"]), "Plan": plan_name, "Daily spend": value}
                for c in result["channels"]
                for plan_name, value in [("Today", c["current_daily_spend"]),
                                         ("Recommended", c["scenario_daily_spend"])]
            ])
            chart = alt.Chart(alloc).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Channel:N", sort=order, title=None),
                yOffset=alt.YOffset("Plan:N", sort=["Today", "Recommended"]),
                x=alt.X("Daily spend:Q", title="Daily spend ($)", axis=alt.Axis(format="$,.0f")),
                color=alt.Color("Plan:N", sort=["Today", "Recommended"], legend=alt.Legend(orient="top", title=None),
                                scale=alt.Scale(domain=["Today", "Recommended"], range=[MUTED, MODEL_COLOR])),
                tooltip=["Channel:N", "Plan:N", alt.Tooltip("Daily spend:Q", format="$,.0f")],
            ).properties(height=300)
            st.altair_chart(chart)
            rows = [{"Channel": name(c["channel"]), "Today": money(c["current_daily_spend"]),
                     "Recommended": money(c["scenario_daily_spend"]),
                     "Change": f"{c['scenario_daily_spend'] / c['current_daily_spend'] - 1:+.0%}",
                     "Revenue change/day": money(c["revenue_change_per_day"]["estimate"], signed=True)}
                    for c in result["channels"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            if result["extrapolating"]:
                st.warning("The plan puts some channels outside the spend range the brand has tried. "
                           "Consider narrower limits, or test the change on a few regions first.")

st.divider()
st.caption(
    "How good is the model? Because the brand is simulated, the true return of every channel is known. "
    "Following the recommended plan captures about 93% of the best possible gain, measured against that truth. "
    f"Full method and grading in the [README]({REPO_URL}#readme). Numbers come from the model, never from an LLM."
)
