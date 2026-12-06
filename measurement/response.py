"""Response-curve math shared by the budget optimizer script and the API.

Lightweight on purpose (NumPy and SciPy only), so the API can use it without PyMC.

Shapes: posterior arrays are (samples, geos, channels); a geo axis of size 1 means the parameter is
shared across regions. Spend vectors are national dollars per day, one entry per channel.
"""

import numpy as np
from scipy.optimize import minimize


def logistic_saturation(x: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """PyMC-Marketing's logistic saturation: 0 at no spend, approaching 1 as spend grows."""
    return (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))


def model_response(daily_spend: np.ndarray, post: dict, shares: np.ndarray,
                   chan_scale: np.ndarray, target_scale: np.ndarray) -> np.ndarray:
    """Steady-state incremental revenue per day for a national daily spend per channel: (samples, channels).

    National spend is split across regions in each channel's current regional mix. Held constant,
    normalized adstock leaves the spend level unchanged, so only saturation shapes the curve.
    """
    x = daily_spend[None, :] * shares / chan_scale                                       # (G, C)
    sat = logistic_saturation(x[None], post["lam"])                                       # (S, G, C)
    return (post["beta"] * sat * target_scale[None, :, None]).sum(axis=1)


def optimize(objective, current: np.ndarray, bounds: tuple[float, float], budget: float | None = None) -> np.ndarray:
    """Maximize objective(spend) for a fixed total budget, each channel within bounds x current spend."""
    budget = float(current.sum()) if budget is None else float(budget)
    result = minimize(
        lambda s: -objective(s) / 1_000,
        x0=current * budget / current.sum(),
        method="SLSQP",
        bounds=[(bounds[0] * c, bounds[1] * c) for c in current],
        constraints=[{"type": "eq", "fun": lambda s: s.sum() - budget}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Optimizer did not converge: {result.message}")
    return result.x


def marginal(response_fn, spend: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Revenue from the next $1 per day in each channel (central difference).

    response_fn(spend) may return (channels,) or (samples, channels); the result has the same shape.
    """
    out = []
    for c in range(len(spend)):
        up, down = spend.copy(), spend.copy()
        up[c] += step
        down[c] -= step
        out.append((response_fn(up)[..., c] - response_fn(down)[..., c]) / (2 * step))
    return np.stack(out, axis=-1)
