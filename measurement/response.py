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


def model_response_gradient(daily_spend: np.ndarray, post: dict, shares: np.ndarray,
                            chan_scale: np.ndarray, target_scale: np.ndarray) -> np.ndarray:
    """Exact slope of each channel's response: extra revenue per day from the next $1 per day, (samples, channels).

    d/dx of (1 - e^-u) / (1 + e^-u) with u = lam * x is 2 * lam * e^-u / (1 + e^-u)^2, and x = spend * share / scale.
    Channels don't affect each other's response, so the gradient of the total is this per-channel slope.
    """
    ratio = shares / chan_scale                                                           # (G, C)
    u = post["lam"] * (daily_spend[None, :] * ratio)[None]                               # (S, G, C)
    slope = 2 * post["lam"] * np.exp(-u) / (1 + np.exp(-u)) ** 2 * ratio[None]
    return (post["beta"] * slope * target_scale[None, :, None]).sum(axis=1)


def optimality_gap(marginals: np.ndarray, spend: np.ndarray, current: np.ndarray, bounds: tuple[float, float]) -> float:
    """At the best allocation, every channel not at a limit earns the same on its next dollar.

    Returns the relative spread of marginal returns among those channels (0 = perfectly optimal).
    """
    low, high = bounds[0] * current, bounds[1] * current
    tol = 1e-3 * current
    interior = (spend > low + tol) & (spend < high - tol)
    if interior.sum() < 2:
        return 0.0
    m = marginals[interior]
    return float((m.max() - m.min()) / np.abs(m).mean())


def optimize(objective, current: np.ndarray, bounds: tuple[float, float], budget: float | None = None,
             gradient=None, max_gap: float = 0.01) -> np.ndarray:
    """Maximize objective(spend) for a fixed total budget, each channel within bounds x current spend.

    gradient(spend) -> (channels,) gives exact slopes; without it SciPy estimates them numerically, which can
    stop short of the optimum on a flat objective. With a gradient, the result is checked: channels not at a
    limit must have marginal returns within max_gap of each other, or an error is raised.
    """
    budget = float(current.sum()) if budget is None else float(budget)
    result = minimize(
        lambda s: -objective(s) / 1_000,
        x0=current * budget / current.sum(),
        jac=(lambda s: -gradient(s) / 1_000) if gradient is not None else None,
        method="SLSQP",
        bounds=[(bounds[0] * c, bounds[1] * c) for c in current],
        constraints=[{"type": "eq", "fun": lambda s: s.sum() - budget, "jac": lambda s: np.ones_like(s)}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Optimizer did not converge: {result.message}")
    if gradient is not None:
        gap = optimality_gap(gradient(result.x), result.x, current, bounds)
        if gap > max_gap:
            raise RuntimeError(f"Optimizer stopped short of the optimum: marginal returns differ by {gap:.1%}")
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
