"""Marketing Measurement API: channel returns, response curves, budget scenarios and optimization.

Run locally:   uvicorn api.main:app --reload
Then open:     http://127.0.0.1:8000/docs  (interactive documentation, generated from api/schemas.py)
"""

from fastapi import FastAPI, HTTPException, Query

from api.model import get_model
from api.schemas import (
    Channel,
    ChannelSummary,
    ModelInfo,
    OptimizeRequest,
    OptimizeResponse,
    ResponseCurve,
    ScenarioRequest,
    ScenarioResponse,
)

app = FastAPI(
    title="Marketing Measurement API",
    description="What each ad channel truly returns, and where the next dollar should go. "
                "Every number comes from a Bayesian media mix model, with a 94% interval.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    """Liveness check; also confirms the model artifact loads."""
    get_model()
    return {"status": "ok"}


@app.get("/model", response_model=ModelInfo)
def model_info() -> dict:
    """Which model is being served, what data it was trained on, and when it was exported."""
    m = get_model()
    return {**m.info, "current_plan_days": m.plan_days}


@app.get("/channels", response_model=list[ChannelSummary])
def channels() -> list[dict]:
    """Each channel's iROAS (average return) and marginal iROAS (return on the next dollar)."""
    return get_model().channel_summaries()


@app.get("/channels/{channel}/response-curve", response_model=ResponseCurve)
def response_curve(
    channel: Channel,
    max_spend: float | None = Query(
        default=None, gt=0, description="Highest daily spend to show (default: 2x current)"
    ),
    points: int = Query(default=25, ge=2, le=200, description="Number of points on the curve"),
) -> dict:
    """Incremental revenue per day at each daily spend level, other channels held at the current plan."""
    return get_model().response_curve(channel.value, max_spend, points)


@app.post("/scenarios", response_model=ScenarioResponse)
def scenario(request: ScenarioRequest) -> dict:
    """What happens to revenue if some channels' daily spend changes? Compared with the current plan."""
    m = get_model()
    spend = m.spend_vector({ch.value: v for ch, v in request.daily_spend.items()})
    return m.compare(spend)


@app.post("/optimize", response_model=OptimizeResponse)
def optimize(request: OptimizeRequest) -> dict:
    """The allocation that maximizes expected revenue for a total budget, within per-channel limits."""
    m = get_model()
    bounds = (request.min_share_of_current, request.max_share_of_current)
    try:
        return m.optimize(request.total_budget, bounds)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
