"""API tests: every endpoint, plus the rules that keep answers trustworthy.

Run with:  pytest -q tests/test_api.py
They use the committed model artifact (artifacts/regional_mmm_serving.json).
"""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from api.model import ARTIFACT_PATH, get_model  # noqa: E402

pytestmark = pytest.mark.skipif(not ARTIFACT_PATH.exists(), reason="run measurement.export_serving_artifact first")
client = TestClient(app)
CHANNELS = ["paid_search", "paid_social", "tiktok", "display", "email"]


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info_has_no_ground_truth():
    info = client.get("/model").json()
    assert info["posterior_draws"] >= 100
    assert "truth" not in str(info).lower()


def test_channels_cover_all_with_valid_intervals():
    rows = client.get("/channels").json()
    assert [r["channel"] for r in rows] == CHANNELS
    for r in rows:
        for key in ("iroas", "marginal_iroas"):
            assert r[key]["low"] <= r[key]["estimate"] <= r[key]["high"]
        assert r["current_daily_spend"] > 0
        assert r["platform_reported_roas"] > 0


def test_response_curve_starts_at_zero_and_increases():
    curve = client.get("/channels/paid_social/response-curve", params={"points": 20}).json()
    means = [p["estimate"] for p in curve["points"]]
    assert len(means) == 20
    assert means[0] == pytest.approx(0, abs=1e-6)
    assert all(b >= a for a, b in zip(means, means[1:]))


def test_unknown_channel_is_rejected():
    assert client.get("/channels/radio/response-curve").status_code == 422


def test_current_plan_scenario_changes_nothing():
    m = get_model()
    body = {"daily_spend": {ch: float(v) for ch, v in zip(m.channels, m.current)}}
    result = client.post("/scenarios", json=body).json()
    assert result["total_revenue_change_per_day"]["estimate"] == pytest.approx(0, abs=1e-6)
    assert result["spend_change_per_day"] == pytest.approx(0, abs=1e-6)


def test_cutting_spend_lowers_revenue():
    result = client.post("/scenarios", json={"daily_spend": {"paid_social": 0}}).json()
    assert result["total_revenue_change_per_day"]["estimate"] < 0
    assert result["probability_revenue_increases"] < 0.5


def test_more_spend_raises_revenue_but_need_not_pay_off():
    # TikTok's next dollar returns about $0.90: revenue goes up, but not by enough to cover the spend
    result = client.post("/scenarios", json={"daily_spend": {"tiktok": 1221}}).json()
    assert result["probability_revenue_increases"] > 0.99
    assert result["probability_pays_off"] < 0.5
    display = client.post("/scenarios", json={"daily_spend": {"display": 1235}}).json()
    assert display["probability_pays_off"] < 0.05


def test_extreme_spend_is_flagged_as_extrapolation():
    result = client.post("/scenarios", json={"daily_spend": {"email": 50_000}}).json()
    assert result["extrapolating"] is True
    email = next(c for c in result["channels"] if c["channel"] == "email")
    assert email["outside_observed_range"] is True


@pytest.mark.parametrize("body", [
    {"daily_spend": {"tiktok": -10}},
    {"daily_spend": {"radio": 100}},
    {"daily_spend": {}},
])
def test_bad_scenarios_are_rejected(body):
    assert client.post("/scenarios", json=body).status_code == 422


def test_optimize_keeps_budget_and_bounds_and_does_not_lose_money():
    m = get_model()
    result = client.post("/optimize", json={}).json()
    spend = result["recommended_daily_spend"]
    assert sum(spend.values()) == pytest.approx(m.current.sum(), rel=1e-6)
    for c, ch in enumerate(m.channels):
        assert 0.5 * m.current[c] - 1e-6 <= spend[ch] <= 1.5 * m.current[c] + 1e-6
    assert result["total_revenue_change_per_day"]["estimate"] >= 0


def test_optimize_reaches_the_optimum():
    """Channels not at a limit must earn the same on their next dollar; otherwise money could still move."""
    import numpy as np

    from measurement.response import optimality_gap

    m = get_model()
    result = client.post("/optimize", json={}).json()
    spend = np.array([result["recommended_daily_spend"][ch] for ch in m.channels])
    assert optimality_gap(m.mean_gradient(spend), spend, m.current, (0.5, 1.5)) < 0.01


def test_gradient_matches_numerical_slope():
    import numpy as np

    from measurement.response import marginal

    m = get_model()
    exact = m.mean_gradient(m.current)
    numeric = marginal(m.mean_response, m.current)
    assert np.allclose(exact, numeric, rtol=1e-3)


def test_optimize_rejects_impossible_budget():
    m = get_model()
    response = client.post("/optimize", json={"total_budget": float(m.current.sum() * 10)})
    assert response.status_code == 422
