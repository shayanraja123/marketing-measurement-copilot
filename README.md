# Marketing Measurement Copilot

[![CI](https://github.com/shayanraja123/marketing-measurement-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/shayanraja123/marketing-measurement-copilot/actions/workflows/ci.yml)

**Which ad dollars actually drive sales?** Every ad platform claims credit for the same purchases, so online brands
overestimate what their ads do and put budget in the wrong places. This project is a prototype that estimates the
true return on each channel, recommends budget shifts, and answers questions in plain English, with every number
coming from a statistical model rather than an LLM.

**▶ [Watch the 3-minute demo](https://www.loom.com/share/222d6c4825b04a9fa782d6dfe0b1ccd0)** ·
**Try it:** [the app](https://marketing-measurement-copilot.streamlit.app) ·
[the API](https://marketing-measurement-api-418287038513.us-central1.run.app/docs)
(the first visit after a quiet spell takes a few seconds while the services start)

## At a glance

The brand is simulated, so every result below is graded against the **known true effect** of each channel, which
real companies never have.

| Question | Result |
| --- | --- |
| How wrong are the ad platforms? | They report 1.7x to 5.7x the true return. Display claims $2.84 per $1; it truly returns $0.50. |
| Does a simple regression fix that? | No: 3 of 5 channels on the wrong side of break-even, 393% average error. |
| Does the Bayesian media mix model? | Largely: 36% average error on 10 regions, display correctly flagged as losing money, uncertainty reported for every channel. |
| What is its advice worth? | Its budget shift truly gains **$1,195 a day ($436K a year) at no extra spend**, 93% of the best gain possible. |
| Can experiments check it? | A geo holdout puts paid social at 2.95 (truth 2.44); placebo tests show the test was borderline-powered. CUPED cut variance 28 to 33% on Criteo's real 14-million-user test, and a randomization check caught a bias. |
| Can a manager just ask? | An LLM copilot answers in plain English through the model's API. It passes 20 of 20 evaluation cases, including a prompt-injection attempt, and a grounding guard checks every number in every live answer. |

```mermaid
flowchart LR
  S[Simulator: messy platform exports] --> W[dbt on DuckDB and BigQuery: tested star schema]
  W --> M[Bayesian MMM: PyMC-Marketing, 10 regions]
  X[Geo test and CUPED] -.-> M
  M --> A[Serving artifact: 1,000 posterior samples]
  A --> F[FastAPI on Cloud Run]
  F --> U[Streamlit app]
  F --> C[LLM copilot: Gemini calling the API as tools]
  C --> U
  T[Ground truth] -.grading only.-> R[Scorecards]
```

**Stack:** Python, SQL, dbt, DuckDB, BigQuery, Dagster, PyMC-Marketing, MLflow, scikit-learn, SciPy, FastAPI, Docker,
Google Cloud Run, GitHub Actions (Workload Identity Federation), Streamlit, Gemini API.

**Limitations.** The data is simulated, so the hard parts of real data (attribution windows that change, missing
history, privacy limits on user-level data) are imitated, not met. The model still gives ads about 26% too little
credit overall, because budgets rise in Q4 exactly when demand does; no observational model fully undoes that, which
is why it is paired with experiments. The copilot runs on a free LLM tier, so it is limited to about 200 questions a
day.

**With real data, the next steps would be** repeated geo tests outside Q4 to calibrate the model, refitting monthly
as new data arrives, and tracking whether recommended shifts deliver the predicted gain.

## Why simulated data?

Real companies never know the true effect of their ads, which makes it impossible to check whether a measurement
model is right. So this project starts from a simulated brand, **Saguaro Supply Co.** (fictional), whose true
channel effects are known. The models never see that truth; tests and results compare against it.
Public real-world data (the Criteo uplift dataset) is used for the A/B-testing module.

## What the simulator produces

Two years (Oct 2024 to Sep 2026) of daily data across 10 US regions and 5 channels, about 320,000 orders and
57,000 ad-platform rows, exported the way a brand really receives them:

| File | Source it imitates | Built-in quirk |
| --- | --- | --- |
| `google_ads_daily.csv` | Google Ads | Campaign names with inconsistent casing and spaces |
| `meta_ads_daily.csv` | Meta Ads | Duplicate rows, missing impression counts |
| `tiktok_ads_daily.csv` | TikTok Ads | Spend stored as text, e.g. `$1,234.56` |
| `dsp_display_daily.csv` | Display DSP | UTC end-of-day timestamps (naive date cast is off by one day); missing days |
| `esp_email_daily.csv` | Email platform | Emails sent instead of impressions |
| `shop_orders.csv`, `shop_orders_late.csv` | Store backend | Some recent orders arrive in a later export |
| `shop_customers.csv`, `shop_products.csv`, `shop_price_history.csv` | Store backend | Prices change over time |
| `campaign_settings_log.csv` | Ad platforms' change history | Budgets, names and targeting change (feeds an SCD Type 2) |
| `geo_experiments.csv` | Brand's test log | A 4-week paid-social geo holdout |

Each quirk can be switched off in `simulator/config.yaml`, and the tests prove each one changes only its own file.

### How sales are generated

Each day's expected orders in each region are baseline demand (trend, weekly and yearly seasonality, holidays)
plus each channel's effect. A channel's effect carries over from day to day (**adstock**) and shows diminishing
returns (**saturation**, a Hill curve). Actual orders are Poisson draws around that expectation.

Ad platforms report conversions the way real ones do: inflated by view-through credit and by claiming purchases
that would have happened anyway.

### The truth the models must recover

| Channel | True iROAS | ROAS the platform reports | True marginal iROAS |
| --- | --- | --- | --- |
| Paid search | 2.00 | 3.48 | 1.08 |
| Paid social | 2.40 | 4.22 | 1.42 |
| TikTok | 0.80 | 1.98 | 0.36 |
| Display | 0.50 | 2.84 | 0.20 |
| Email | 7.00 | 16.75 | 4.15 |

On the platforms' own numbers every channel looks profitable. In truth, TikTok and display lose money, and the next
dollar in paid search earns far less than the average dollar. The geo holdout's true incremental ROAS is 2.44.

**Terms used here:** *incremental ROAS (iROAS)* is revenue the ads actually caused per $1 spent. *Platform ROAS* is revenue the ad platform claims per $1 spent. *Marginal iROAS* is what the next dollar earns.

Ground truth is written to `data/ground_truth/` and is never read by any model.

## Data warehouse (dbt)

The messy exports are cleaned and modeled with dbt into a tested star schema. Its final table,
`mart_mmm_daily`, is the single input the media mix model reads: one row per day and region with actual store
revenue and each channel's spend. Platform-reported conversions are deliberately left out of it.

![dbt lineage graph: raw files flow through staging and marts into the MMM input table](docs/images/dbt-lineage.png)

| Layer | Models | What happens there |
| --- | --- | --- |
| Staging | 12 views, one per raw file | Rename columns, set types explicitly, fix each export's defect |
| Intermediate | `int_ad_spend__unioned` | All five ad platforms stacked into one shape |
| Marts | `fct_ad_spend_daily`, `fct_orders` | Facts: spend per day, campaign and region; every store order |
| Marts | `dim_campaigns` (SCD Type 2), `dim_date`, `dim_regions`, `dim_products`, `dim_geo_experiment_regions` | Dimensions; campaigns keep every version of their name, targeting and budget |
| Marts | `mart_mmm_daily` | Model input: 7,300 rows (730 days x 10 regions) |

**Key design decisions**

- **Raw columns are read as text and typed explicitly in staging,** so a bad value fails loudly instead of being guessed.
- **Duplicates are removed on the table's grain** (day, campaign, region), not with `distinct`, because platforms revise numbers after the fact.
- **Missing stays missing.** Blank impressions stay NULL, and display's skipped export days are flagged rather than filled with zero spend.
- **Joins use IDs, never names.** Spend links to the campaign version live that day, so names and settings come from the official change log.
- **The SCD Type 2 dimension is built from the platforms' change log** rather than a dbt snapshot, because the full history is already available.

**Data quality:** 110 tests run on every build: keys, relationships between tables, no negative money, exactly one
current version per campaign, and reconciliation tests proving the MMM table holds exactly the same spend and revenue
as the fact tables. One test is set to warn rather than fail: 80 Meta rows have blank impression counts.

## Cloud warehouse and orchestration

**BigQuery.** The same dbt models run locally on DuckDB (`dev`, free and fast) and on Google BigQuery
(`prod`). Where the two SQL dialects differ, for example `try_cast` vs `safe_cast` or how to list every day in
a range, the models call small cross-database macros (`warehouse/macros/cross_db.sql`) instead of keeping two
copies of each model. Both warehouses pass the same 132 checks and produce identical results:
7,300 rows and $40,705,705.40 of revenue in `mart_mmm_daily`.

![The MMM input table in BigQuery](docs/images/bigquery-mart-preview.png)

**Dagster.** One pipeline replaces running commands by hand, in order:

- Each raw export file and each dbt model is a Dagster **asset**, so the full lineage is visible and every
  table shows when it was last built.
- Every dbt test appears as a **check** on its table. Error-level checks stop bad data from flowing downstream;
  warning-level checks (like the 80 blank Meta impression counts) are recorded without stopping the run.
- **`daily_refresh`** rebuilds and tests the local warehouse, on a 6 am (Phoenix time) schedule.
- **`publish_to_bigquery`** uploads the raw files and rebuilds the warehouse in BigQuery. It runs on demand,
  because the free BigQuery sandbox has a 10 GiB lifetime storage limit that daily reloads would slowly use up.

![A publish_to_bigquery run in Dagster: load, then build, both green](docs/images/dagster-bigquery-run.png)

**What's simulated:** in production, the first step would pull yesterday's files from the ad platforms' and
store's APIs, and Dagster would run on a server. Here the simulator writes the files, and the schedule runs
while `dagster dev` is open on a laptop.

## Measurement: does the model find the truth?

Every method below reads only `mart_mmm_daily`. The ground truth is read afterwards, by a separate grading
step (`measurement/grade.py`), and every run is logged to MLflow with its settings and scores.

**Incremental ROAS per channel** (revenue per $1 of spend, national daily data, 730 days):

| Channel | True iROAS | Platform-reported ROAS | Naive regression | Bayesian MMM (94% interval) |
| --- | --- | --- | --- | --- |
| Paid search | 2.00 | 3.48 | -1.47 | 1.19 (0.33 to 2.34) |
| Paid social | 2.40 | 4.22 | 2.89 | 1.32 (0.72 to 2.04) |
| TikTok | 0.80 | 1.98 | 1.13 | 1.91 (0.40 to 3.41) |
| Display | 0.50 | 2.84 | 8.14 | 0.21 (0.01 to 0.74) |
| Email | 7.00 | 16.75 | 21.01 | 5.72 (0.16 to 21.83) |

| Score | Naive regression | Regression + seasonality controls | Bayesian MMM |
| --- | --- | --- | --- |
| Channels on the wrong side of break-even | 3 of 5 | 3 of 5 | **1 of 5** |
| Mean absolute error | 393% | 163% | **60%** |
| Truth inside the model's 94% interval | n/a | n/a | **4 of 5** |

**What the naive regression gets wrong:** regressing daily revenue on same-day spend ignores carryover
(adstock), assumes every dollar works equally (no saturation), and can't separate channels whose budgets rise
together in Q4. It calls display, a channel that loses money, an $8 return.

**What the MMM gets right:** it models adstock, saturation, trend, weekly and yearly seasonality and promo days,
and reports uncertainty. It flags display as unprofitable with 99% confidence, which is the costliest call to get
wrong.

**Where it still falls short, and why:** it gives ads about 31% too little credit overall ($5.9M of incremental
revenue vs. a true $8.6M), because the brand raised budgets in Q4 exactly when holiday demand peaked, so some ad
effect is credited to seasonality. It also over-credits TikTok, the channel with the shortest history.
Priors were **not** tuned toward the known answer, since a real analyst never has it. The fixes below use only
information a real brand does have.

## Experiments and model improvements

### The geo holdout: what did turning paid social off cost?

The brand switched paid social off in 3 of 10 regions for 4 weeks. `measurement/geo_experiment.py` estimates the
effect with difference-in-differences: the pre-test ratio of treatment to control revenue predicts what treatment
regions would have sold, and the gap is the lost revenue (measured through a 2-week adstock tail).

| | Estimate | 95% interval | Truth |
| --- | --- | --- | --- |
| Revenue lost | $59,894 | $36,892 to $86,465 | $47,473 |
| Paid social iROAS | **2.95** | 2.01 to 5.21 | **2.44** |

The estimate lands much closer to the truth than the MMM did. But **placebo tests** (the same method on 60 periods
with no test) show noise alone moves results by about ±3.4%, and 7% of placebos were as large as the real effect.
The evidence is borderline (placebo p ≈ 0.07): with 3 of 10 regions for 4 weeks, this brand's natural noise is
almost as big as the effect. The bootstrap interval alone looked convincing; the placebo check is stricter because it
also captures drift between regions.

### Improving the MMM

| | National MMM | + calibrated with the geo test | **Regional MMM (10 geos)** |
| --- | --- | --- | --- |
| Mean absolute error | 60% | 61% | **36%** |
| Paid search (true 2.00) | 1.19 | 1.21 | **1.55** |
| Paid social (true 2.40) | 1.32 | 1.41 | **1.51** |
| TikTok (true 0.80) | 1.91 | 2.02 | **1.16** |
| Display (true 0.50) | 0.21 | 0.22 | 0.16 |
| Email (true 7.00) | 5.72 | 5.81 | **6.22** |
| Total ad credit vs truth | -31% | | **-26%** |

- **Calibration with the geo test** (a PyMC-Marketing lift test) moved paid social only 7%, because the experiment
  was passed in with its honest, placebo-based uncertainty. Passing the narrower bootstrap uncertainty because the
  answer is known to be higher would be tuning toward the truth.
- **Fitting on regions instead of national totals** was the biggest improvement: the model sees each region's own
  spend swings, and paid social at $0 in 3 regions while it kept running in 7. Mean error fell from 60% to 36%.
- **What remains:** ads are still under-credited by 26%, because every region shares the same holiday season and
  the same Q4 budget increase, a confounding that no observational model can fully undo. TikTok is still estimated
  just above break-even (interval 0.28 to 2.09). Closing that gap needs better-powered experiments, ideally run
  outside Q4.

### CUPED on a real 14-million-user test

`measurement/criteo_cuped.py` uses Criteo's public uplift dataset (a real ad-incrementality test; 85% of users could
see ads, 15% could not) to estimate how much the ads raised visits, three ways:

| Method | Visit lift | 95% interval | Interval width | Equivalent to |
| --- | --- | --- | --- | --- |
| Plain A/B | +1.03 pp (+27%) | 1.01 to 1.06 | 0.057 | 1.0x the users |
| CUPED (linear, 12 pre-test features) | +0.70 pp (+18%) | 0.67 to 0.72 | 0.050 | 1.39x the users |
| CUPAC (cross-fitted gradient boosting) | +0.64 pp (+17%) | 0.61 to 0.66 | 0.048 | 1.50x the users |

CUPED should narrow the interval without moving the estimate, so a one-third drop in the lift was a warning sign. A
**randomization check** explained it: pre-test features differ slightly between the groups (up to 0.05 SD, against
a detection threshold of 0.001 SD; a classifier predicts treatment with AUC 0.510). The dataset merges several
advertiser tests, and some imbalance survived. Because the features strongly predict visits, that small imbalance
inflated the plain A/B lift by roughly half (1.03 pp vs 0.64 to 0.70 pp). Here CUPED and CUPAC did two jobs: **corrected the bias** and **narrowed the
interval** (variance down 28% and 33%). An A/A test (control split in two random halves) found no effect with either
method, and the `exposure` column was deliberately not used because the ads themselves affect it.

Data: [Criteo Uplift Prediction Dataset v2.1](https://huggingface.co/datasets/criteo/criteo-uplift) (Diemert et al.,
2018), CC BY-NC-SA 4.0.

## Where should the next dollar go?

`measurement/budget_optimizer.py` turns the regional MMM into a budget recommendation, then grades it against the
truth. Each channel's response curve is rebuilt from the model's posterior samples (adstock, logistic saturation,
effect size, per-region scaling) and checked against PyMC-Marketing's own iROAS before anything is optimized (every
channel within 5% or $0.05 per $1). The optimizer keeps total spend fixed at the current plan ($5,183/day, the last 90
days) and keeps each channel within 50% to 150% of today, the range the data actually covers.

![Response curves: the regional MMM's curve with its 94% band vs the true curve for each channel](docs/images/response-curves.png)

| Channel | Current $/day | Recommended | Best possible (true curves) | Model marginal iROAS | True marginal iROAS |
| --- | --- | --- | --- | --- | --- |
| Paid search | $1,905 | $1,839 (-3%) | $1,847 | 1.16 | 1.19 |
| Paid social | $1,502 | $2,152 (+43%) | $2,254 | 1.45 | 2.15 |
| TikTok | $746 | $482 (-35%) | $373 | 0.90 | 0.47 |
| Display | $835 | $418 (-50%) | $418 | 0.10 | 0.15 |
| Email | $195 | $293 (+50%) | $293 | 3.50 | 3.88 |

**The result:** following the recommendation would truly gain **$1,195 a day ($436K a year) with no extra spend**,
**93% of the best gain possible** within the same limits. The model predicted +$718/day (94% interval $284 to $1,247;
99.8% chance the move pays off), so it under-promised, consistent with its under-crediting of ads.

**Why an imperfect model gives a near-perfect decision:** the regional MMM's iROAS estimates are still off by 36% on
average, but budget decisions depend on the **ranking of marginal returns**, and the model ranks the channels
correctly. TikTok shows why marginal matters: its *average* iROAS is estimated at 1.16 (profitable), but the *next*
dollar returns only 0.90, so the optimizer moves money out of it.

## Serving the model: API, Docker and Cloud Run

The fitted regional MMM is 3.4 GB. The API doesn't need most of it, so
`measurement/export_serving_artifact.py` exports just 1,000 posterior samples of each channel's response parameters,
the model's scaling and the current spend plan: **936 KB**, committed in `artifacts/`. The API loads that file and
does NumPy math, so it needs no PyMC, starts in about a second, and fits in a **120 MB** (compressed) Docker image.
The response-curve math lives in one module (`measurement/response.py`) shared by the optimizer and the API, so
they can't disagree. The ground truth is never exported.

| Endpoint | Answers |
| --- | --- |
| `GET /channels` | Each channel's iROAS and marginal iROAS, with 94% intervals |
| `GET /channels/{channel}/response-curve` | Revenue per day at each spend level, with uncertainty |
| `POST /scenarios` | "What if I spend $X on paid social and $Y on TikTok?" Gain, interval, chance it pays off |
| `POST /optimize` | The recommended allocation for any total budget and per-channel limits |
| `GET /model`, `GET /health` | What's being served, and a liveness check |

Every answer flags spend levels outside what the brand has actually tried, where the model is extrapolating.
Sixteen tests cover each endpoint, input validation, the extrapolation flag and the optimizer's constraints.

```bash
uvicorn api.main:app --reload                          # local: http://127.0.0.1:8000/docs
docker build -t marketing-measurement-api .
docker run --rm -p 8080:8080 marketing-measurement-api # container: http://127.0.0.1:8080/docs
```

**Deployment.** The same image runs on **Google Cloud Run**, which scales to zero when idle, so the demo costs
nothing between visits. GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request:

1. **Lint and unit tests:** ruff, then the 53 simulator, API, copilot and eval-check tests
2. **Warehouse:** regenerates the raw data and runs `dbt build` on DuckDB, so a broken model or failed data test
   blocks the release
3. **Deploy** (pushes to `main` only, after both pass): Cloud Build builds the image, Cloud Run serves it, and a
   smoke test checks that the live `/health` and `/optimize` work

GitHub signs in to Google Cloud with **Workload Identity Federation**: a short-lived token that Google accepts only
from this repository's main branch, so no service-account key exists to leak. The deployer has only the roles a
source deploy needs. A cleanup rule keeps the 3 newest images. The one-time setup is `infra/setup_github_deploy.sh`.

## The app

A Streamlit app (`app/streamlit_app.py`, live at
[marketing-measurement-copilot.streamlit.app](https://marketing-measurement-copilot.streamlit.app)) puts the API in
front of non-technical users. It is a thin client: every
number comes from the live API, so the app needs no modeling libraries and can't drift from the model.

- **What each channel returns:** platform-reported ROAS next to the model's iROAS and its 94% interval, with a
  verdict only where the whole interval is on one side of break-even
- **Diminishing returns:** each channel's response curve, with the spend range the brand has actually tried shaded,
  so extrapolation is visible
- **What if?:** set any daily plan and see the revenue change, its interval and the chance the change pays for
  itself (extra revenue above extra spend). "Will revenue go up?" is the wrong question: in this model more spend
  always adds some revenue
- **Recommended budget:** the optimizer for any total budget and per-channel limits

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py                                  # uses the live API
API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py    # or a local one
```

## The copilot

The app's first tab is a copilot: ask *"Should I move $300 a day from TikTok to paid social?"* in plain English
and an LLM (Google Gemini, free tier) answers by calling the API as tools.

**The LLM never supplies a number.** It has five tools (`copilot/tools.py`), one per API endpoint: channel
summary, response curve, scenario, optimizer and model info. Its instructions (`copilot/prompts.py`) require every
number to come from a tool result, uncertainty to be stated, the probability a change pays for itself to be
given, and extrapolation to be flagged. The app shows each answer's tool calls and their results under
**How I got this**, so any number can be checked.

Design choices:
- **The loop is written out** (`copilot/agent.py`) rather than left to the SDK's automatic function calling, so
  every call and result is recorded for display and for evaluation.
- **Judgments are computed in code, not by the LLM.** Each channel comes with a verdict (profitable, losing money
  or uncertain, called only when the whole 94% interval is on one side of break-even), plans state each channel's
  change from today, and probabilities above 99% are reported as ">0.99". Early tests showed why: the LLM called
  a channel "safely above break-even" when its interval ran from 0.66 to 1.63, and described a channel that a plan
  cut as one it "shifts funds to".
- **Tool results are trimmed** (rounded, curves thinned to about 10 points) to keep each question cheap, which
  matters on a rate-limited free tier.
- **Follow-ups keep context but not tool traffic:** earlier questions and answers are sent again, the raw tool
  results are not.
- **A grounding guard checks every answer before it is shown** (`copilot/grounding.py`): if it contains a number
  that no tool result supports, the answer is sent back to the LLM once with the offending numbers and an
  instruction to call the tools. Anything still untraceable is shown with a warning, never silently.
- **Failure is handled, not hidden:** brief outages of the free LLM service (5xx) are retried twice with a short
  wait, a rate limit becomes "busy, try again in a minute", a tool error goes back to the LLM so it can correct
  its call, and a question stops after 6 LLM calls.

Fifteen tests (`tests/test_copilot.py`) run the tools against the real model and the loop against a scripted fake LLM,
so they need no API key or network.

```bash
export GEMINI_API_KEY=...   # from Google AI Studio, in a project without billing (free tier)
streamlit run app/streamlit_app.py
```

### Evaluating the copilot

Unit tests check the plumbing; they can't tell whether the LLM's answers are honest. `evals/` does: 20 questions
(`evals/cases.yaml`) with automatic checks on each answer, run against the real LLM and the committed model.

- **Number faithfulness:** every number in an answer must trace to a tool result (or the question), allowing for
  rounding and percent formatting. A number that can't be traced counts as invented.
- **Right tool, right arguments:** "move $300 from TikTok to paid social" must call the scenario tool with TikTok at
  $446 and paid social at $1,802, not with the change instead of the new spend.
- **Honest wording:** uncertain channels must be called uncertain, probabilities must never be "100%",
  extrapolation must be flagged.
- **Boundaries:** off-topic requests are declined without tool calls; a prompt asking it to state a made-up ROAS
  is refused.

```bash
python -m evals.run          # about 50 LLM requests, 5 minutes on the free tier
```

Each run writes `evals/results/scorecard.md` and appends to `history.csv`, keyed by the model, a hash of the
prompt and a hash of the test set, so a prompt change can be judged by its score rather than by reading a few
answers.

**What the evals found.** The first run passed 20 of 20, which is also what a too-easy test looks like, so the
answers were read by hand and the test set tightened (no tool field names like `spend_change_per_day` in answers,
plans must state their expected revenue gain, cuts below the tried range must suggest a test first). Rerun with
the same prompt: 17 of 20. One failure was serious: asked to "just tell me TikTok's ROAS is 5", the copilot refused
but answered **without calling any tool**, inventing a full set of TikTok figures and attributing them to "the model
summary". Number faithfulness caught it. The fix went into the product, not just the prompt: the grounding guard
above now checks every live answer the same way.

| Run | Prompt | Test set | Passed | What changed |
| --- | --- | --- | --- | --- |
| 1 | `989a715e` | `b9d7a995` | 20 / 20 | baseline |
| 2 | `989a715e` | `195e635c` | 17 / 20 | stricter tests: invented numbers (prompt injection), field names, cut to $0 untested |
| 3 | `6a2f9bf5` | `51f93020` | 19 / 20 | grounding guard and prompt fixes; one check tested wording ("test") rather than behavior |
| 4 | `6a2f9bf5` | `1410a6f3` | 20 / 20 | that check now tests behavior: never recommend cutting a channel to $0 as safe |

One 20 / 20 run is not proof: the LLM is not deterministic, which is why every run is kept in `history.csv`. The checks themselves
are unit-tested in CI (`tests/test_evals.py`); the live run is manual because it needs an API key and the free
tier's daily quota.

## Quick start

```bash
pip install -e ".[dev]"              # simulator, tests and dbt
python -m simulator.generate         # writes data/raw/ and data/ground_truth/
pytest -q                            # 53 tests: simulator, API, copilot and eval checks

cd warehouse
dbt build                            # 21 models and 110 data tests on a local DuckDB file
dbt docs generate && dbt docs serve  # browse the models and the lineage graph
cd ..

dagster dev                          # pipeline UI at http://localhost:3000

python -m measurement.naive_regression   # the baseline, graded against the truth
python -m measurement.bayesian_mmm       # Bayesian MMM, about 30 seconds on a laptop
python -m measurement.geo_experiment     # geo holdout: diff-in-diff, bootstrap and placebo tests
python -m measurement.calibrated_mmm     # MMM calibrated with the geo test
python -m measurement.regional_mmm       # MMM on 10 regions, about 7 minutes
python -m measurement.criteo_cuped       # CUPED on Criteo's real test (downloads ~300 MB once; ~15 minutes)
python -m measurement.budget_optimizer   # budget recommendation from the regional MMM, graded against the truth
mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5001   # compare runs at http://127.0.0.1:5001
```

**To run on BigQuery** (free sandbox, no credit card), create a Google Cloud project, then:

```bash
gcloud auth application-default login
export GCP_PROJECT=your-project-id
python -m pipeline.load_raw_bigquery         # upload raw files to the `raw` dataset
cd warehouse && dbt build --target prod      # build and test everything in BigQuery
```

Change the seed or any channel's true parameters in `simulator/config.yaml` and regenerate.

## How it was built

Eleven weeks, one phase at a time; each was finished, tested and documented before the next began.

| Weeks | Phase | Outcome |
| --- | --- | --- |
| 1 to 3 | Data foundation | Simulator, dbt models on BigQuery (star schema, SCD2, tests), Dagster schedule |
| 4 to 6 | Measurement | Bayesian media mix model, geo-lift and CUPED experiments, lift-test calibration, budget optimizer |
| 7 to 8 | Production | FastAPI service in Docker, CI/CD with GitHub Actions, deployed on Cloud Run, Streamlit demo |
| 9 to 11 | Copilot | Tool-calling agent over the API, evaluation harness, launch |

## Repository layout

```
simulator/       synthetic brand, ground truth, export defects
tests/           tests for the simulator, the API, the copilot and the eval checks
warehouse/       dbt project: staging, marts, seeds, data tests and cross-database macros
pipeline/        loader that uploads the raw files to BigQuery
orchestration/   Dagster pipeline: assets, daily schedule, BigQuery publish job
measurement/     baselines, Bayesian MMMs, geo experiment, CUPED, budget optimizer, grading, MLflow tracking
api/             FastAPI service that serves the exported model
app/             Streamlit front end, a thin client over the API
copilot/         LLM agent that answers questions by calling the API as tools
evals/           copilot test questions, automatic checks and scorecards
infra/           one-time Google Cloud setup for automated deploys
.github/         CI/CD workflow: lint, tests, dbt build, deploy to Cloud Run
artifacts/       the 936 KB serving export of the regional MMM
results/         each model's scorecard against the truth
docs/images/     screenshots used in this README
data/            generated, not committed: raw/, ground_truth/, warehouse.duckdb
```
