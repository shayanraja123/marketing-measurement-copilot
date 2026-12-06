"""Where should the next dollar go? Budget optimization on the regional MMM, graded against the truth.

Steps:
  1. Rebuild each channel's response curve from the fitted regional MMM's own posterior samples:
     spend is divided by its scale, carried over (normalized geometric adstock, 14 days), saturated
     (logistic: (1 - e^-lam*x) / (1 + e^-lam*x)), multiplied by the effect size beta and by the
     revenue scale. Doing this by hand keeps every number explainable.
  2. Validate the rebuild: it must reproduce the iROAS PyMC-Marketing reported for the same model
     (results/regional_mmm). If it doesn't, the script stops instead of optimizing a wrong curve.
  3. Optimize: keep total daily spend fixed at the current plan (average of the last 90 days) and move
     money between channels to maximize expected incremental revenue, averaged over posterior samples.
     Each channel stays within 50%-150% of its current spend, the range the data actually covers;
     outside it the model would be guessing.
  4. Grade: run both plans through the simulator's TRUE response functions. Would following the model
     have made money, and how much of the best possible gain did it capture?

Response curves here are "steady state": what a channel returns per day if a spend level is held
for weeks. That is the right lens for a budget plan, though it ignores timing (e.g. Q4).

Usage:
    python -m measurement.budget_optimizer
"""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from measurement.data import CHANNELS, ROOT, SPEND_COLUMNS, load_mmm_daily

MODEL_PATH = ROOT / "data" / "models" / "regional_mmm.nc"
LIBRARY_RESULTS = ROOT / "results" / "regional_mmm" / "iroas_vs_truth.csv"
RESULTS_DIR = ROOT / "results" / "budget_optimizer"
CHART_PATH = ROOT / "docs" / "images" / "response-curves.png"
TRUTH_PATH = ROOT / "data" / "ground_truth" / "ground_truth.json"

L_MAX = 14              # adstock window used when the model was fitted
N_DRAWS = 1000          # posterior samples used (evenly thinned from 4,000)
PLAN_DAYS = 90          # "current plan" = average daily spend over the last 90 days
BOUNDS = (0.5, 1.5)     # each channel may move between 50% and 150% of its current spend
VALIDATION_TOLERANCE = 0.05      # pass if within 5% ...
VALIDATION_ABS_TOLERANCE = 0.05  # ... or within $0.05 per $1: near-zero channels wobble by cents between subsets
SEED = 42


# --------------------------------------------------------------------------- inputs


def load_posterior(path=MODEL_PATH, n_draws: int = N_DRAWS, geos: list[str] | None = None) -> dict:
    """beta, lam and alpha as arrays of shape (samples, geos, channels), channels in CHANNELS order."""
    import arviz as az

    posterior = az.from_netcdf(str(path)).posterior
    channel_coord = [f"spend_{c}" for c in CHANNELS]
    out = {}
    for key, name in [("beta", "saturation_beta"), ("lam", "saturation_lam"), ("alpha", "adstock_alpha")]:
        da = posterior[name].stack(sample=("chain", "draw")).sel(channel=channel_coord)
        if "geo" in da.dims:
            da = da.sel(geo=geos).transpose("sample", "geo", "channel")
            arr = da.to_numpy()
        else:
            arr = da.transpose("sample", "channel").to_numpy()[:, None, :]
        keep = np.linspace(0, arr.shape[0] - 1, n_draws).astype(int)
        out[key] = arr[keep]
    return out


def regional_arrays(df: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    """spend (geos, days, channels) and revenue (geos, days) from the regional MMM's input data."""
    geos = sorted(df["geo"].unique())
    df = df.sort_values(["geo", "date_day"])
    spend = np.stack([df.loc[df["geo"] == g, SPEND_COLUMNS].to_numpy(float) for g in geos])
    revenue = np.stack([df.loc[df["geo"] == g, "revenue"].to_numpy(float) for g in geos])
    return geos, spend, revenue


def scales(spend: np.ndarray, revenue: np.ndarray, per_geo: bool) -> tuple[np.ndarray, np.ndarray]:
    """The 'max' scaling the model used: per region, or one scale for all regions."""
    if per_geo:
        return spend.max(axis=1), revenue.max(axis=1)
    return np.broadcast_to(spend.max(axis=(0, 1)), spend[:, 0, :].shape), np.full(revenue.shape[0], revenue.max())


# --------------------------------------------------------------------------- the model's response


def logistic_saturation(x: np.ndarray, lam: np.ndarray) -> np.ndarray:
    return (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))


def historical_iroas(post: dict, spend: np.ndarray, chan_scale: np.ndarray, target_scale: np.ndarray) -> np.ndarray:
    """Posterior iROAS per channel over the fitted history: (samples, channels)."""
    n_s, n_g, n_t, n_c = post["beta"].shape[0], spend.shape[0], spend.shape[1], spend.shape[2]
    lags = np.arange(L_MAX)
    iroas = np.zeros((n_s, n_c))
    for c in range(n_c):
        x = spend[:, :, c] / chan_scale[:, c][:, None]                                  # (G, T)
        shifted = np.stack([np.pad(x, ((0, 0), (lag, 0)))[:, :n_t] for lag in lags])    # (L, G, T)
        alpha = np.broadcast_to(post["alpha"][:, :, c], (n_s, n_g))                    # (S, G)
        weights = alpha[..., None] ** lags                                              # (S, G, L)
        weights /= weights.sum(axis=-1, keepdims=True)
        adstocked = np.einsum("sgl,lgt->sgt", weights, shifted)
        lam = np.broadcast_to(post["lam"][:, :, c], (n_s, n_g))[..., None]
        beta = np.broadcast_to(post["beta"][:, :, c], (n_s, n_g))[..., None]
        contribution = beta * logistic_saturation(adstocked, lam) * target_scale[None, :, None]
        iroas[:, c] = contribution.sum(axis=(1, 2)) / spend[:, :, c].sum()
    return iroas


def model_response(daily_spend: np.ndarray, post: dict, shares: np.ndarray,
                   chan_scale: np.ndarray, target_scale: np.ndarray) -> np.ndarray:
    """Steady-state incremental revenue per day for a national daily spend per channel: (samples, channels).

    National spend is split across regions in each channel's current regional mix. Held constant,
    normalized adstock leaves the spend level unchanged, so only saturation shapes the curve.
    """
    x = daily_spend[None, :] * shares / chan_scale                                       # (G, C)
    sat = logistic_saturation(x[None], post["lam"])                                       # (S, G, C)
    return (post["beta"] * sat * target_scale[None, :, None]).sum(axis=1)


# --------------------------------------------------------------------------- the truth (grading only)


def true_response(daily_spend: np.ndarray, truth: dict) -> np.ndarray:
    """The simulator's true steady-state incremental revenue per day, per channel.

    In the simulator, adstock is not normalized, so a constant daily spend s builds to s / (1 - decay);
    the Hill curve then reaches half its maximum at the channel's half-saturation level K.
    """
    out = []
    for s, ch in zip(daily_spend, CHANNELS):
        t = truth[ch]
        x = s / ((1 - t["adstock_decay"]) * t["half_saturation_national_usd"])
        out.append(t["beta_max_daily_revenue_usd"] * x ** t["hill_shape"] / (x ** t["hill_shape"] + 1))
    return np.array(out)


# --------------------------------------------------------------------------- optimization


def optimize(objective, current: np.ndarray) -> np.ndarray:
    """Maximize objective(spend) with total spend fixed and each channel within BOUNDS of today."""
    budget = current.sum()
    result = minimize(
        lambda s: -objective(s) / 1_000,
        x0=current,
        method="SLSQP",
        bounds=[(BOUNDS[0] * c, BOUNDS[1] * c) for c in current],
        constraints=[{"type": "eq", "fun": lambda s: s.sum() - budget}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Optimizer did not converge: {result.message}")
    return result.x


def marginal(response_fn, spend: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Revenue from the next $1 per day in each channel (central difference)."""
    out = []
    for c in range(len(spend)):
        up, down = spend.copy(), spend.copy()
        up[c] += step
        down[c] -= step
        out.append((response_fn(up)[c] - response_fn(down)[c]) / (2 * step))
    return np.array(out)


# --------------------------------------------------------------------------- chart


def plot_curves(current, recommended, post, shares, chan_scale, target_scale, truth, path=CHART_PATH):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    names = {"paid_search": "Paid search", "paid_social": "Paid social", "tiktok": "TikTok",
             "display": "Display", "email": "Email"}
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), dpi=150)
    for c, (ax, ch) in enumerate(zip(axes, CHANNELS)):
        grid_x = np.linspace(0, 2 * current[c], 120)
        model_y, true_y = [], []
        for s in grid_x:
            spend = current.copy()
            spend[c] = s
            model_y.append(model_response(spend, post, shares, chan_scale, target_scale)[:, c])
            true_y.append(true_response(spend, truth)[c])
        model_y = np.array(model_y)
        mean, low, high = model_y.mean(axis=1), np.quantile(model_y, 0.03, axis=1), np.quantile(model_y, 0.97, axis=1)
        ax.fill_between(grid_x, low, high, color=blue, alpha=0.15, linewidth=0)
        ax.plot(grid_x, mean, color=blue, linewidth=2, label="Regional MMM (94% band)")
        ax.plot(grid_x, true_y, color=orange, linewidth=2, label="True curve")
        ax.axvline(current[c], color=ink2, linewidth=1, linestyle=(0, (3, 3)))
        ax.axvline(recommended[c], color=ink, linewidth=1.2)
        ax.set_title(names[ch], color=ink, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlim(0, 2 * current[c])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.set_xlabel("Spend per day", color=ink2, fontsize=8)
    axes[0].set_ylabel("Incremental revenue per day", color=ink2, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=ink2, linewidth=1, linestyle=(0, (3, 3))),
                plt.Line2D([], [], color=ink, linewidth=1.2)]
    labels += ["Current spend", "Recommended spend"]
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02), labelcolor=ink)
    fig.suptitle("Response curves: the model's view of each channel vs the truth", x=0.01, y=1.10,
                 ha="left", fontsize=13, color=ink, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main() -> None:
    from measurement.regional_mmm import regional_daily

    df = regional_daily(load_mmm_daily())
    geos, spend, revenue = regional_arrays(df)
    post = load_posterior(geos=geos)

    # ---- 1-2. rebuild the model's channel effects and check them against the library's own numbers
    library = pd.read_csv(LIBRARY_RESULTS, index_col="channel")["regional MMM"].reindex(CHANNELS)
    candidates = {}
    for per_geo in (True, False):
        cs, ts = scales(spend, revenue, per_geo)
        rebuilt = historical_iroas(post, spend, cs, ts).mean(axis=0)
        rel = np.abs(rebuilt / library.to_numpy() - 1)
        absd = np.abs(rebuilt - library.to_numpy())
        ok = (rel <= VALIDATION_TOLERANCE) | (absd <= VALIDATION_ABS_TOLERANCE)
        candidates[per_geo] = (cs, ts, rebuilt, rel.max(), ok.all())
    per_geo = min(candidates, key=lambda k: candidates[k][3])
    chan_scale, target_scale, rebuilt, worst, passed = candidates[per_geo]

    print("Check: rebuilt iROAS vs what PyMC-Marketing reported for the same model")
    for ch, lib, mine in zip(CHANNELS, library, rebuilt):
        print(f"  {ch:<12} library {lib:5.2f}   rebuilt {mine:5.2f}   ({mine / lib - 1:+.1%}, {mine - lib:+.3f} per $1)")
    print(f"  scaling: {'per region' if per_geo else 'one scale for all regions'}; "
          f"rule: within {VALIDATION_TOLERANCE:.0%} or ${VALIDATION_ABS_TOLERANCE:.2f} per $1 -> "
          f"{'PASS' if passed else 'FAIL'}\n")
    if not passed:
        raise SystemExit("The rebuilt response curves don't match the library's results closely enough, "
                         "so the optimizer won't run on them. Paste this output to get it fixed.")

    # ---- 3. current plan and the model's recommendation
    recent = spend[:, -PLAN_DAYS:, :]                                    # (G, days, C)
    current = recent.sum(axis=0).mean(axis=0)                           # national $/day per channel
    shares = recent.sum(axis=1) / recent.sum(axis=(0, 1))                # (G, C) regional mix per channel

    def model_fn(s):
        return model_response(s, post, shares, chan_scale, target_scale).mean(axis=0)

    recommended = optimize(lambda s: model_fn(s).sum(), current)

    samples_now = model_response(current, post, shares, chan_scale, target_scale).sum(axis=1)
    samples_rec = model_response(recommended, post, shares, chan_scale, target_scale).sum(axis=1)
    gain = samples_rec - samples_now
    predicted = {"mean": float(gain.mean()), "low": float(np.quantile(gain, 0.03)),
                 "high": float(np.quantile(gain, 0.97)), "prob_positive": float((gain > 0).mean())}

    # ---- 4. grading against the truth (read only here)
    truth = json.load(open(TRUTH_PATH))["channels"]

    def truth_fn(s):
        return true_response(s, truth)

    true_gain = float(truth_fn(recommended).sum() - truth_fn(current).sum())
    best = optimize(lambda s: truth_fn(s).sum(), current)
    best_gain = float(truth_fn(best).sum() - truth_fn(current).sum())

    table = pd.DataFrame({
        "current $/day": current,
        "recommended $/day": recommended,
        "change": recommended / current - 1,
        "model marginal iROAS": marginal(model_fn, current),
        "true marginal iROAS": marginal(truth_fn, current),
        "best possible $/day": best,
    }, index=CHANNELS)

    pd.set_option("display.width", 170)
    fmt = table.copy()
    for col in ["current $/day", "recommended $/day", "best possible $/day"]:
        fmt[col] = fmt[col].map(lambda v: f"${v:,.0f}")
    fmt["change"] = fmt["change"].map(lambda v: f"{v:+.0%}")
    for col in ["model marginal iROAS", "true marginal iROAS"]:
        fmt[col] = fmt[col].map(lambda v: f"{v:.2f}")
    print(f"Current plan: ${current.sum():,.0f}/day (average of the last {PLAN_DAYS} days). "
          f"Same total, each channel within {BOUNDS[0]:.0%}-{BOUNDS[1]:.0%} of today.\n")
    print(fmt.to_string())
    print(f"\nModel's prediction: +${predicted['mean']:,.0f}/day (94% interval ${predicted['low']:,.0f} to "
          f"${predicted['high']:,.0f}); {predicted['prob_positive']:.0%} chance the move pays off")
    print(f"  = +${predicted['mean'] * 365:,.0f} a year from moving budget, with no extra spend")
    print(f"\nTruth: following the recommendation gains ${true_gain:,.0f}/day (${true_gain * 365:,.0f} a year)")
    print(f"       the best possible move within the same limits gains ${best_gain:,.0f}/day")
    print(f"       the model's plan captures {true_gain / best_gain:.0%} of the achievable gain")

    plot_curves(current, recommended, post, shares, chan_scale, target_scale, truth)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "allocation.csv")
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump({"current_daily_budget": float(current.sum()), "plan_days": PLAN_DAYS, "bounds": BOUNDS,
                   "scaling": "per region" if per_geo else "global", "validation_worst_diff": float(worst),
                   "predicted_gain_per_day": predicted, "true_gain_per_day": true_gain,
                   "best_possible_gain_per_day": best_gain, "share_of_best_captured": true_gain / best_gain},
                  f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'allocation.csv'}, summary.json and {CHART_PATH}")


if __name__ == "__main__":
    main()
