"""Request and response shapes. FastAPI uses these to validate input and to document the API at /docs."""

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class Channel(StrEnum):
    paid_search = "paid_search"
    paid_social = "paid_social"
    tiktok = "tiktok"
    display = "display"
    email = "email"


class Interval(BaseModel):
    estimate: float = Field(description="Posterior mean")
    low: float = Field(description="Lower end of the 94% interval")
    high: float = Field(description="Upper end of the 94% interval")


class ObservedRange(BaseModel):
    min: float
    max: float


class ChannelSummary(BaseModel):
    channel: Channel
    current_daily_spend: float = Field(description="Average daily spend over the current plan period, in USD")
    iroas: Interval = Field(description="Incremental revenue per $1 of spend over the training period")
    platform_reported_roas: float | None = Field(
        default=None, description="Revenue per $1 the ad platform itself reports (attributed, not incremental)")
    marginal_iroas: Interval = Field(description="Revenue from the next $1 per day at current spend")
    observed_daily_spend: ObservedRange = Field(description="Lowest and highest daily spend the model has seen")


class CurvePoint(Interval):
    daily_spend: float
    outside_observed_range: bool


class ResponseCurve(BaseModel):
    channel: Channel
    current_daily_spend: float
    points: list[CurvePoint]


class ScenarioRequest(BaseModel):
    daily_spend: dict[Channel, float] = Field(
        description="New daily spend in USD for the channels you want to change; the others stay at the current plan",
        examples=[{"paid_social": 2000, "tiktok": 500}],
    )

    @model_validator(mode="after")
    def non_negative(self):
        if not self.daily_spend:
            raise ValueError("daily_spend must name at least one channel")
        bad = [ch.value for ch, v in self.daily_spend.items() if v < 0]
        if bad:
            raise ValueError(f"daily spend can't be negative: {', '.join(bad)}")
        return self


class ChannelChange(BaseModel):
    channel: Channel
    current_daily_spend: float
    scenario_daily_spend: float
    revenue_change_per_day: Interval
    outside_observed_range: bool = Field(description="True when the model is extrapolating beyond spend it has seen")


class Budget(BaseModel):
    current: float
    scenario: float


class ScenarioResponse(BaseModel):
    daily_budget: Budget
    channels: list[ChannelChange]
    total_revenue_change_per_day: Interval
    spend_change_per_day: float
    probability_revenue_increases: float = Field(
        description="Share of posterior samples where revenue rises. Near 1 whenever spend only goes up")
    probability_pays_off: float = Field(
        description="Share of posterior samples where the revenue change exceeds the spend change")
    extrapolating: bool


class OptimizeRequest(BaseModel):
    total_budget: float | None = Field(
        default=None, gt=0, description="Total daily budget in USD; defaults to the current plan's total")
    min_share_of_current: float = Field(default=0.5, ge=0, le=1,
                                        description="Each channel's floor, as a share of its current spend")
    max_share_of_current: float = Field(default=1.5, ge=1, le=3,
                                        description="Each channel's ceiling, as a share of its current spend")


class OptimizeResponse(ScenarioResponse):
    bounds: list[float]
    recommended_daily_spend: dict[Channel, float]


class ModelInfo(BaseModel):
    name: str
    description: str
    trained_on: list[str]
    rows: int
    posterior_draws: int
    adstock_l_max: int
    exported_at: str
    current_plan_days: int
