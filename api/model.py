"""The served model: loads the exported artifact once and answers questions with fast NumPy math.

Every answer is computed from 1,000 posterior samples, so each comes with a 94% interval and, where it
matters, the probability that a move pays off. Spend levels outside what the brand has actually spent
are flagged: there the model is extrapolating.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from measurement.response import marginal, model_response, model_response_gradient, optimize

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "regional_mmm_serving.json"
LOW_Q, HIGH_Q = 0.03, 0.97  # 94% interval


def interval(samples: np.ndarray) -> dict:
    return {"estimate": float(samples.mean()), "low": float(np.quantile(samples, LOW_Q)),
            "high": float(np.quantile(samples, HIGH_Q))}


class ServedModel:
    def __init__(self, artifact: dict):
        self.info = artifact["model"]
        self.channels: list[str] = artifact["channels"]
        self.post = {k: np.asarray(v, dtype=float) for k, v in artifact["posterior"].items()}
        self.chan_scale = np.asarray(artifact["channel_scale"], dtype=float)
        self.target_scale = np.asarray(artifact["target_scale"], dtype=float)
        self.shares = np.asarray(artifact["regional_shares"], dtype=float)
        self.current = np.asarray(artifact["current_plan"]["daily_spend"], dtype=float)
        self.plan_days = artifact["current_plan"]["days"]
        self.observed_min = np.asarray(artifact["observed_daily_spend"]["min"], dtype=float)
        self.observed_max = np.asarray(artifact["observed_daily_spend"]["max"], dtype=float)
        self.default_bounds = tuple(artifact["default_bounds"])
        self.historical_iroas = artifact["historical_iroas"]
        self.platform_roas = artifact.get("platform_reported_roas", {})

    # ---- building blocks

    def samples(self, spend: np.ndarray) -> np.ndarray:
        """Incremental revenue per day for each posterior sample: (samples, channels)."""
        return model_response(spend, self.post, self.shares, self.chan_scale, self.target_scale)

    def mean_response(self, spend: np.ndarray) -> np.ndarray:
        return self.samples(spend).mean(axis=0)

    def mean_gradient(self, spend: np.ndarray) -> np.ndarray:
        """Exact marginal return of each channel at this spend, averaged over posterior samples."""
        return model_response_gradient(spend, self.post, self.shares, self.chan_scale, self.target_scale).mean(axis=0)

    def spend_vector(self, overrides: dict[str, float]) -> np.ndarray:
        """Current plan with some channels changed."""
        spend = self.current.copy()
        for ch, value in overrides.items():
            spend[self.channels.index(ch)] = value
        return spend

    def range_flags(self, spend: np.ndarray) -> dict[str, bool]:
        return {ch: bool(s < self.observed_min[c] or s > self.observed_max[c])
                for c, (ch, s) in enumerate(zip(self.channels, spend))}

    # ---- answers

    def channel_summaries(self) -> list[dict]:
        marg = marginal(self.samples, self.current)                                 # (S, C)
        return [
            {
                "channel": ch,
                "current_daily_spend": float(self.current[c]),
                "iroas": self.historical_iroas[ch],
                "platform_reported_roas": self.platform_roas.get(ch),
                "marginal_iroas": interval(marg[:, c]),
                "observed_daily_spend": {"min": float(self.observed_min[c]), "max": float(self.observed_max[c])},
            }
            for c, ch in enumerate(self.channels)
        ]

    def response_curve(self, channel: str, max_spend: float | None, points: int) -> dict:
        c = self.channels.index(channel)
        top = max_spend if max_spend is not None else 2 * self.current[c]
        rows = []
        for s in np.linspace(0, top, points):
            spend = self.current.copy()
            spend[c] = s
            rows.append({"daily_spend": float(s), **interval(self.samples(spend)[:, c]),
                         "outside_observed_range": bool(s < self.observed_min[c] or s > self.observed_max[c])})
        return {"channel": channel, "current_daily_spend": float(self.current[c]), "points": rows}

    def compare(self, spend: np.ndarray) -> dict:
        """A spend plan vs the current plan, per channel and in total."""
        now, new = self.samples(self.current), self.samples(spend)
        diff = new - now
        total = diff.sum(axis=1)
        flags = self.range_flags(spend)
        return {
            "daily_budget": {"current": float(self.current.sum()), "scenario": float(spend.sum())},
            "channels": [
                {"channel": ch, "current_daily_spend": float(self.current[c]), "scenario_daily_spend": float(spend[c]),
                 "revenue_change_per_day": interval(diff[:, c]), "outside_observed_range": flags[ch]}
                for c, ch in enumerate(self.channels)
            ],
            "total_revenue_change_per_day": interval(total),
            "spend_change_per_day": float(spend.sum() - self.current.sum()),
            "probability_revenue_increases": float((total > 0).mean()),
            # The question a marketer asks: does the extra revenue cover the extra spend?
            "probability_pays_off": float((total > spend.sum() - self.current.sum()).mean()),
            "extrapolating": any(flags.values()),
        }

    def optimize(self, total_budget: float | None, bounds: tuple[float, float] | None) -> dict:
        bounds = bounds or self.default_bounds
        budget = float(self.current.sum()) if total_budget is None else float(total_budget)
        low, high = bounds[0] * self.current.sum(), bounds[1] * self.current.sum()
        if not low <= budget <= high:
            raise ValueError(f"total_budget must be between ${low:,.0f} and ${high:,.0f} per day with these bounds")
        recommended = optimize(lambda s: self.mean_response(s).sum(), self.current, bounds, budget,
                               gradient=self.mean_gradient)
        return {"bounds": list(bounds), "recommended_daily_spend": dict(zip(self.channels, map(float, recommended))),
                **self.compare(recommended)}


@lru_cache(maxsize=1)
def get_model(path: str = str(ARTIFACT_PATH)) -> ServedModel:
    with open(path) as f:
        return ServedModel(json.load(f))
