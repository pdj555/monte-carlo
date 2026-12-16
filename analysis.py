"""High-level analytics for simulated price paths."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

_DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.75, 0.95)
TRADING_DAYS_PER_YEAR = 252


def growth_optimal_fraction(returns: np.ndarray, cash_return: float = 0.0) -> float:
    """Stake in [0, 1] that maximizes expected log wealth against cash (the Kelly stake).

    Wealth over the horizon is ``(1 - f)(1 + cash) + f(1 + R)``. Its expected log is
    concave in ``f``, so the optimum is where the derivative crosses zero. Unlike the
    binary-bet formula ``p - (1 - p) / payoff``, this uses every simulated outcome
    and does not assume a loss takes the whole stake.
    """

    gross = 1.0 + np.asarray(returns, dtype=float)
    cash = 1.0 + float(cash_return)
    excess = gross - cash

    def slope(f: float) -> float:
        return float(np.mean(excess / ((1.0 - f) * cash + f * gross)))

    if slope(0.0) <= 0.0:
        return 0.0
    if slope(1.0) >= 0.0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if slope(middle) > 0.0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _median_first_hit_day(hit_frame: pd.DataFrame) -> float:
    """Return the median first-hit day using the frame index values."""

    hit_mask = hit_frame.to_numpy(dtype=bool)
    touched = hit_mask.any(axis=0)
    if not bool(touched.any()):
        return float("nan")

    first_positions = hit_mask.argmax(axis=0)[touched]
    first_days = pd.Index(hit_frame.index).take(first_positions)
    return float(pd.Series(first_days, dtype=float).median())


def summarize_final_prices(
    df: pd.DataFrame,
    *,
    current_price: float | None = None,
    quantiles: Sequence[float] | None = None,
    target_return_pct: float | None = None,
    max_loss_pct: float | None = None,
    benchmark_return_pct: float | None = None,
    horizon_days: float | None = None,
) -> pd.Series:
    """Return summary statistics for the final simulated prices.

    ``kelly_fraction`` is the growth-optimal stake against cash earning
    ``benchmark_return_pct`` over the horizon. ``growth_edge`` is the extra log
    growth a year that stake earns over cash. Both stay put when only the horizon
    changes, so a decision built on them does not flip with ``--days``.
    ``horizon_days`` defaults to the number of simulated rows.
    """

    if df.empty:
        raise ValueError("df must contain simulation results")

    final_prices = df.iloc[-1]
    summary = {
        "mean": float(final_prices.mean()),
        "median": float(final_prices.median()),
        "std": float(final_prices.std(ddof=1)),
        "min": float(final_prices.min()),
        "max": float(final_prices.max()),
    }

    quantiles = tuple(_DEFAULT_QUANTILES if quantiles is None else quantiles)
    for q in quantiles:
        if not 0 <= q <= 1:
            raise ValueError("quantiles must lie between 0 and 1")
        summary[f"q{int(q * 100):02d}"] = float(final_prices.quantile(q))

    if current_price is not None:
        if current_price <= 0:
            raise ValueError("current_price must be positive when provided")

        current_price = float(current_price)
        summary["expected_return"] = float(final_prices.mean() / current_price - 1.0)
        summary["prob_above_current"] = float((final_prices > current_price).mean())
        summary["prob_below_current"] = float((final_prices < current_price).mean())

        simple_returns = final_prices / current_price - 1.0
        wins = simple_returns[simple_returns > 0]
        losses = simple_returns[simple_returns < 0]
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = float((-losses).mean()) if not losses.empty else 0.0
        payoff_ratio = avg_win / avg_loss if avg_loss > 0 else 10.0

        cash_return = 0.0 if benchmark_return_pct is None else float(benchmark_return_pct)
        outcomes = simple_returns.to_numpy(dtype=float)
        kelly_fraction = growth_optimal_fraction(outcomes, cash_return)
        horizon = float(len(df.index) if horizon_days is None else horizon_days)
        if horizon <= 0:
            raise ValueError("horizon_days must be positive when provided")
        # Log of wealth relative to all-cash; exactly 0 when the stake is 0.
        relative = kelly_fraction * (outcomes - cash_return) / (1.0 + cash_return)
        log_edge = float(np.mean(np.log1p(relative)))

        summary["avg_upside_pct"] = avg_win
        summary["avg_downside_pct"] = avg_loss
        summary["payoff_ratio"] = float(payoff_ratio)
        summary["kelly_fraction"] = float(kelly_fraction)
        summary["growth_edge"] = max(0.0, log_edge) * TRADING_DAYS_PER_YEAR / horizon

        q05 = float(final_prices.quantile(0.05))
        q01 = float(final_prices.quantile(0.01))
        tail_95 = final_prices[final_prices <= q05]
        tail_99 = final_prices[final_prices <= q01]

        summary["value_at_risk_95"] = float(max(0.0, current_price - q05))
        summary["expected_shortfall_95"] = float(
            max(0.0, current_price - float(tail_95.mean())) if not tail_95.empty else 0.0
        )
        summary["value_at_risk_99"] = float(max(0.0, current_price - q01))
        summary["expected_shortfall_99"] = float(
            max(0.0, current_price - float(tail_99.mean())) if not tail_99.empty else 0.0
        )
        summary["value_at_risk_95_pct"] = float(summary["value_at_risk_95"] / current_price)
        summary["expected_shortfall_95_pct"] = float(
            summary["expected_shortfall_95"] / current_price
        )
        summary["value_at_risk_99_pct"] = float(summary["value_at_risk_99"] / current_price)
        summary["expected_shortfall_99_pct"] = float(
            summary["expected_shortfall_99"] / current_price
        )

        realized_returns = final_prices / current_price - 1.0
        if benchmark_return_pct is not None:
            benchmark_return_pct = float(benchmark_return_pct)
            summary["benchmark_return_pct"] = benchmark_return_pct
            summary["expected_excess_return"] = float(
                summary["expected_return"] - benchmark_return_pct
            )
            summary["prob_beat_benchmark"] = float(
                (realized_returns >= benchmark_return_pct).mean()
            )

        if target_return_pct is not None:
            target_return_pct = float(target_return_pct)
            summary["target_return_pct"] = target_return_pct
            summary["prob_hit_target"] = float((realized_returns >= target_return_pct).mean())

            target_price = current_price * (1.0 + target_return_pct)
            target_hits = df >= target_price
            summary["prob_touch_target"] = float(target_hits.any(axis=0).mean())
            summary["median_days_to_target"] = _median_first_hit_day(target_hits)

        if max_loss_pct is not None:
            if max_loss_pct < 0:
                raise ValueError("max_loss_pct must be non-negative when provided")

            max_loss_pct = float(max_loss_pct)
            loss_floor = current_price * (1.0 - max_loss_pct)
            loss_hits = df <= loss_floor

            summary["max_loss_pct"] = max_loss_pct
            summary["prob_breach_max_loss"] = float((final_prices <= loss_floor).mean())
            summary["prob_touch_max_loss"] = float(loss_hits.any(axis=0).mean())
            summary["median_days_to_max_loss"] = _median_first_hit_day(loss_hits)

    # Drawdown runs from the starting price when it is known: a path that falls on its
    # first day is already in drawdown, which a peak taken from day 1 would miss.
    paths = df
    if current_price is not None:
        start = pd.DataFrame([[float(current_price)] * df.shape[1]], columns=df.columns)
        paths = pd.concat([start, df], ignore_index=True)
    if len(paths.index) > 1:
        running_peaks = paths.cummax()
        drawdown = 1.0 - paths.div(running_peaks)
        max_drawdown = drawdown.max(axis=0)

        summary["max_drawdown_mean"] = float(max_drawdown.mean())
        summary["max_drawdown_median"] = float(max_drawdown.median())
        summary["max_drawdown_q95"] = float(max_drawdown.quantile(0.95))
        summary["prob_drawdown_10_pct"] = float((max_drawdown >= 0.10).mean())
        summary["prob_drawdown_20_pct"] = float((max_drawdown >= 0.20).mean())

    return pd.Series(summary)


def summarize_weighted_portfolio(
    simulations: pd.DataFrame,
    *,
    current_prices: Mapping[str, float],
    weights: Mapping[str, float] | pd.Series,
    quantiles: Sequence[float] | None = None,
    benchmark_return_pct: float | None = None,
    horizon_days: float | None = None,
) -> pd.Series:
    """Return path-aware summary statistics for a weighted portfolio.

    The portfolio starts at ``1.0``. Supplied weights are invested weights; any
    unused capital stays in cash at ``1.0`` for the simulated horizon. Scenario
    columns are matched by scenario id across tickers, preserving the simulated
    cross-name outcomes instead of adding standalone VaR numbers together.
    """

    if simulations.empty:
        raise ValueError("simulations must contain scenario paths")
    if not isinstance(simulations.columns, pd.MultiIndex):
        raise ValueError("simulations must use a ticker/scenario MultiIndex")

    tickers = list(simulations.columns.get_level_values("ticker").unique())
    if not tickers:
        raise ValueError("simulations must include at least one ticker")

    missing_prices = [ticker for ticker in tickers if ticker not in current_prices]
    if missing_prices:
        joined = ", ".join(sorted(missing_prices))
        raise ValueError(f"current_prices missing entries for: {joined}")

    initial_prices = pd.Series(
        {ticker: float(current_prices[ticker]) for ticker in tickers},
        dtype=float,
    )
    if (initial_prices <= 0).any():
        raise ValueError("all current prices must be positive")

    weight_series = pd.Series(weights, dtype=float).reindex(tickers).fillna(0.0)
    if (weight_series < 0).any():
        raise ValueError("portfolio weights must be non-negative")
    if float(weight_series.sum()) > 1.0 + 1e-9:
        raise ValueError("portfolio weights cannot sum above 1.0")

    cash_weight = max(0.0, 1.0 - float(weight_series.sum()))
    scenarios = simulations.columns.get_level_values("scenario").unique()
    # One array operation per ticker; a pandas pass per scenario took about 1.8 s
    # for 1,000 scenarios, nearly all of a simulate run.
    portfolio = np.full((len(simulations.index), len(scenarios)), cash_weight)
    for ticker in tickers:
        weight = float(weight_series[ticker])
        if weight == 0.0:
            continue
        frame = simulations.xs(ticker, axis=1, level="ticker").reindex(columns=scenarios)
        growth = frame.to_numpy(dtype=float) / float(initial_prices[ticker])
        portfolio += weight * np.nan_to_num(growth, nan=0.0)

    portfolio_paths = pd.DataFrame(
        portfolio,
        index=simulations.index,
        columns=pd.Index(scenarios, name="scenario"),
    )
    summary = summarize_final_prices(
        portfolio_paths,
        current_price=1.0,
        quantiles=quantiles,
        benchmark_return_pct=benchmark_return_pct,
        horizon_days=horizon_days,
    )
    summary["component_count"] = float((weight_series > 0).sum())
    summary["invested_weight"] = float(weight_series.sum())
    summary["cash_weight"] = float(cash_weight)
    return summary


def summarize_equal_weight_portfolio(
    simulations: pd.DataFrame,
    *,
    current_prices: Mapping[str, float],
    quantiles: Sequence[float] | None = None,
    benchmark_return_pct: float | None = None,
    horizon_days: float | None = None,
) -> pd.Series:
    """Return summary statistics for an equal-weight portfolio."""

    if simulations.empty:
        raise ValueError("simulations must contain scenario paths")
    if not isinstance(simulations.columns, pd.MultiIndex):
        raise ValueError("simulations must use a ticker/scenario MultiIndex")

    tickers = list(simulations.columns.get_level_values("ticker").unique())
    if not tickers:
        raise ValueError("simulations must include at least one ticker")

    weights = pd.Series(1.0 / len(tickers), index=tickers, dtype=float)
    return summarize_weighted_portfolio(
        simulations,
        current_prices=current_prices,
        weights=weights,
        quantiles=quantiles,
        benchmark_return_pct=benchmark_return_pct,
        horizon_days=horizon_days,
    )


__all__ = [
    "growth_optimal_fraction",
    "summarize_final_prices",
    "summarize_equal_weight_portfolio",
    "summarize_weighted_portfolio",
]
