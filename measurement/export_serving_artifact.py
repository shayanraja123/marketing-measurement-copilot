"""Export what the API needs from the fitted regional MMM into one small JSON file.

The fitted model (data/models/regional_mmm.nc) is several GB: every posterior sample of every quantity
for every region and day. Serving needs far less: 1,000 posterior samples of each channel's three
response parameters, the scaling the model used, and the brand's current spend. This script writes that
to artifacts/regional_mmm_serving.json, which is small enough to commit and to bake into a Docker image.

Separating training (heavy, occasional) from serving (light, always on) is the standard pattern: the API
never needs PyMC, starts in about a second, and can't drift from the model it was exported from.

The ground truth is NOT exported. A real product never has it; grading happens only in measurement/.

Usage:
    python -m measurement.export_serving_artifact
"""

import json
from datetime import UTC, datetime

import numpy as np

from measurement.budget_optimizer import (
    BOUNDS,
    L_MAX,
    N_DRAWS,
    PLAN_DAYS,
    historical_iroas,
    load_posterior,
    regional_arrays,
    scales,
)
from measurement.data import CHANNELS, ROOT, load_mmm_daily, load_platform_roas

ARTIFACT_PATH = ROOT / "artifacts" / "regional_mmm_serving.json"
SIG_DIGITS = 6


def rounded(arr) -> list:
    """Nested lists with 6 significant digits: plenty for posterior samples, and keeps the file small."""
    return np.vectorize(lambda v: float(f"{v:.{SIG_DIGITS}g}"))(np.asarray(arr, dtype=float)).tolist()


def main() -> None:
    from measurement.regional_mmm import regional_daily

    df = regional_daily(load_mmm_daily())
    geos, spend, revenue = regional_arrays(df)
    post = load_posterior(geos=geos)
    chan_scale, target_scale = scales(spend, revenue, per_geo=True)

    iroas = historical_iroas(post, spend, chan_scale, target_scale)               # (S, C)
    recent = spend[:, -PLAN_DAYS:, :]
    current = recent.sum(axis=0).mean(axis=0)
    shares = recent.sum(axis=1) / recent.sum(axis=(0, 1))
    national_daily = spend.sum(axis=0)                                           # (T, C)
    active = [national_daily[national_daily[:, c] > 0, c] for c in range(len(CHANNELS))]

    dates = sorted(df["date_day"].unique())
    start, end = str(dates[0])[:10], str(dates[-1])[:10]
    artifact = {
        "model": {
            "name": "regional_mmm",
            "description": "PyMC-Marketing MMM on 10 regions: geometric adstock, logistic saturation, "
                           "shared channel parameters, per-region scaling",
            "trained_on": [start, end],
            "rows": int(len(df)),
            "posterior_draws": N_DRAWS,
            "adstock_l_max": L_MAX,
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "channels": CHANNELS,
        "geos": geos,
        "posterior": {k: rounded(v) for k, v in post.items()},
        "channel_scale": rounded(chan_scale),
        "target_scale": rounded(target_scale),
        "regional_shares": rounded(shares),
        "current_plan": {"days": PLAN_DAYS, "daily_spend": rounded(current)},
        "observed_daily_spend": {
            "min": rounded([a.min() for a in active]),
            "max": rounded([a.max() for a in active]),
        },
        "default_bounds": list(BOUNDS),
        "historical_iroas": {
            ch: {"estimate": float(iroas[:, c].mean()),
                 "low": float(np.quantile(iroas[:, c], 0.03)),
                 "high": float(np.quantile(iroas[:, c], 0.97))}
            for c, ch in enumerate(CHANNELS)
        },
        # What the ad platforms claim over the same period: shown next to the model's estimate
        "platform_reported_roas": {ch: round(v, 4) for ch, v in load_platform_roas(start, end).items()},
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_PATH, "w") as f:
        json.dump(artifact, f, separators=(",", ":"))
    size_kb = ARTIFACT_PATH.stat().st_size / 1024
    print(f"Wrote {ARTIFACT_PATH} ({size_kb:,.0f} KB) from a {N_DRAWS}-draw posterior on {len(geos)} regions")


if __name__ == "__main__":
    main()
