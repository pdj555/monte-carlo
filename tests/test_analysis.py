import numpy as np
import pandas as pd
import pytest

from analysis import (
    summarize_equal_weight_portfolio,
    summarize_final_prices,
    summarize_weighted_portfolio,
)


def test_summarize_final_prices_reports_key_metrics():
    base = np.linspace(100, 120, 50)
    df = pd.DataFrame({i: base * (1 + 0.01 * i) for i in range(1, 6)})

    summary = summarize_final_prices(df, current_price=100.0, quantiles=(0.1, 0.9))

    assert {
        "mean",
        "median",
        "std",
        "expected_return",
        "value_at_risk_95",
        "expected_shortfall_95",
        "value_at_risk_99",
        "expected_shortfall_99",
        "avg_upside_pct",
        "avg_downside_pct",
        "payoff_ratio",
        "kelly_fraction",
    } <= set(summary.index)
    assert 0.0 <= summary["prob_above_current"] <= 1.0
    assert 0.0 <= summary["prob_below_current"] <= 1.0
    assert summary["q10"] <= summary["q90"]
    assert summary["value_at_risk_99"] >= summary["value_at_risk_95"]
    assert summary["expected_shortfall_95"] >= summary["value_at_risk_95"]
    assert 0.0 <= summary["max_drawdown_q95"] <= 1.0
    assert 0.0 <= summary["prob_drawdown_20_pct"] <= 1.0
    assert 0.0 <= summary["kelly_fraction"] <= 1.0


def test_summarize_final_prices_reports_target_and_loss_probabilities():
    df = pd.DataFrame(
        {
            0: [100.0, 110.0],
            1: [100.0, 120.0],
            2: [100.0, 95.0],
            3: [100.0, 85.0],
        }
    )

    summary = summarize_final_prices(
        df,
        current_price=100.0,
        target_return_pct=0.1,
        max_loss_pct=0.1,
    )

    assert summary["target_return_pct"] == pytest.approx(0.1)
    assert summary["max_loss_pct"] == pytest.approx(0.1)
    assert summary["prob_hit_target"] == pytest.approx(0.5)
    assert summary["prob_breach_max_loss"] == pytest.approx(0.25)


def test_summarize_final_prices_reports_path_touch_metrics_for_targets_and_stops():
    df = pd.DataFrame(
        {
            0: [100.0, 108.0, 111.0],
            1: [100.0, 96.0, 89.0],
            2: [100.0, 101.0, 103.0],
            3: [100.0, 112.0, 109.0],
        },
        index=pd.Index([1, 2, 3], name="day"),
    )

    summary = summarize_final_prices(
        df,
        current_price=100.0,
        target_return_pct=0.1,
        max_loss_pct=0.1,
    )

    assert summary["prob_hit_target"] == pytest.approx(0.25)
    assert summary["prob_touch_target"] == pytest.approx(0.5)
    assert summary["median_days_to_target"] == pytest.approx(2.5)
    assert summary["prob_breach_max_loss"] == pytest.approx(0.25)
    assert summary["prob_touch_max_loss"] == pytest.approx(0.25)
    assert summary["median_days_to_max_loss"] == pytest.approx(3.0)


def test_summarize_final_prices_requires_data():
    with pytest.raises(ValueError):
        summarize_final_prices(pd.DataFrame())


def test_summarize_equal_weight_portfolio_combines_tickers():
    sims = pd.DataFrame(
        {
            ("AAPL", 0): [100.0, 110.0],
            ("AAPL", 1): [100.0, 120.0],
            ("MSFT", 0): [50.0, 55.0],
            ("MSFT", 1): [50.0, 50.0],
        }
    )
    sims.columns = pd.MultiIndex.from_tuples(sims.columns, names=["ticker", "scenario"])

    summary = summarize_equal_weight_portfolio(
        sims,
        current_prices={"AAPL": 100.0, "MSFT": 50.0},
    )

    assert summary["component_count"] == 2.0
    assert summary["mean"] == pytest.approx(1.1)
    assert summary["expected_return"] == pytest.approx(0.1)


def test_summarize_weighted_portfolio_keeps_uninvested_cash_stable():
    sims = pd.DataFrame(
        {
            ("AAPL", 0): [100.0, 80.0],
            ("AAPL", 1): [100.0, 120.0],
            ("MSFT", 0): [50.0, 50.0],
            ("MSFT", 1): [50.0, 60.0],
        }
    )
    sims.columns = pd.MultiIndex.from_tuples(sims.columns, names=["ticker", "scenario"])

    summary = summarize_weighted_portfolio(
        sims,
        current_prices={"AAPL": 100.0, "MSFT": 50.0},
        weights={"AAPL": 0.25, "MSFT": 0.25},
    )

    assert summary["invested_weight"] == pytest.approx(0.5)
    assert summary["cash_weight"] == pytest.approx(0.5)
    assert summary["component_count"] == pytest.approx(2.0)
    assert summary["mean"] == pytest.approx(1.025)


def test_summarize_weighted_portfolio_rejects_leverage():
    sims = pd.DataFrame({("AAPL", 0): [100.0, 101.0]})
    sims.columns = pd.MultiIndex.from_tuples(sims.columns, names=["ticker", "scenario"])

    with pytest.raises(ValueError, match="cannot sum above 1.0"):
        summarize_weighted_portfolio(
            sims,
            current_prices={"AAPL": 100.0},
            weights={"AAPL": 1.2},
        )


def test_summarize_equal_weight_portfolio_uses_full_paths_for_drawdown_metrics():
    sims = pd.DataFrame(
        {
            ("AAPL", 0): [100.0, 0.0, 100.0],
            ("AAPL", 1): [100.0, 0.0, 100.0],
            ("MSFT", 0): [100.0, 100.0, 100.0],
            ("MSFT", 1): [100.0, 100.0, 100.0],
        }
    )
    sims.columns = pd.MultiIndex.from_tuples(sims.columns, names=["ticker", "scenario"])

    summary = summarize_equal_weight_portfolio(
        sims,
        current_prices={"AAPL": 100.0, "MSFT": 100.0},
    )

    assert summary["max_drawdown_q95"] == pytest.approx(0.5)
    assert summary["prob_drawdown_20_pct"] == pytest.approx(1.0)


def test_summarize_final_prices_reports_benchmark_metrics():
    df = pd.DataFrame(
        {
            0: [100.0, 106.0],
            1: [100.0, 102.0],
            2: [100.0, 98.0],
            3: [100.0, 95.0],
        }
    )

    summary = summarize_final_prices(
        df,
        current_price=100.0,
        benchmark_return_pct=0.02,
    )

    assert summary["benchmark_return_pct"] == pytest.approx(0.02)
    assert summary["expected_excess_return"] == pytest.approx(summary["expected_return"] - 0.02)
    assert summary["prob_beat_benchmark"] == pytest.approx(0.5)


def test_drawdown_counts_from_the_starting_price():
    from analysis import summarize_final_prices

    paths = pd.DataFrame(
        {1: [88.0, 95.0], 2: [100.0, 110.0]}, index=pd.RangeIndex(1, 3, name="day")
    )
    with_start = summarize_final_prices(paths, current_price=100.0)
    # Path 1 fell 12% on its first day; measured from day 1 it would show no drawdown.
    assert with_start["max_drawdown_mean"] == pytest.approx(0.06)
    assert with_start["prob_drawdown_10_pct"] == pytest.approx(0.5)
    assert summarize_final_prices(paths)["max_drawdown_mean"] == pytest.approx(0.0)


def _two_point_paths(up: float, down: float, p_up: float, scenarios: int = 100) -> pd.DataFrame:
    """Final prices from 100: ``scenarios * p_up`` end at 100*(1+up), the rest at 100*(1-down)."""

    ups = round(scenarios * p_up)
    finals = [100.0 * (1.0 + up)] * ups + [100.0 * (1.0 - down)] * (scenarios - ups)
    return pd.DataFrame([finals], index=pd.RangeIndex(1, 2, name="day"))


def test_kelly_fraction_is_the_growth_optimal_stake_not_the_binary_bet_formula():
    # +50% with probability 0.55, -50% otherwise. Growth-optimal stake:
    # f* = p/b - (1 - p)/a = 0.55/0.5 - 0.45/0.5 = 0.20.
    # The binary-bet formula p - (1 - p)/(a/b) assumes a loss wipes out the whole
    # stake and gives 0.10, half the right size.
    summary = summarize_final_prices(_two_point_paths(0.5, 0.5, 0.55), current_price=100.0)

    assert summary["kelly_fraction"] == pytest.approx(0.20, abs=1e-6)


def test_kelly_fraction_is_measured_against_cash():
    # +6% or -2% with equal odds: a 2% expected return. Against no cash return the
    # stake is positive; against 3% cash over the same horizon it is zero.
    paths = _two_point_paths(0.06, 0.02, 0.5)

    assert summarize_final_prices(paths, current_price=100.0)["kelly_fraction"] > 0.5
    against_cash = summarize_final_prices(paths, current_price=100.0, benchmark_return_pct=0.03)
    assert against_cash["kelly_fraction"] == 0.0
    # Exactly zero, so the ranking reads AVOID rather than a rounding-error WATCH.
    assert against_cash["growth_edge"] == 0.0


def test_growth_edge_is_annual_log_growth_over_cash_at_the_kelly_stake():
    paths = _two_point_paths(0.5, 0.5, 0.55)
    summary = summarize_final_prices(paths, current_price=100.0, horizon_days=126)

    f = 0.20
    per_horizon = 0.55 * np.log(1 + f * 0.5) + 0.45 * np.log(1 - f * 0.5)
    assert summary["growth_edge"] == pytest.approx(per_horizon * 252 / 126, rel=1e-6)


def test_portfolio_growth_edge_uses_the_supplied_horizon():
    # Two rows of path but a 252-day horizon, as with --days 126 --dt 2: the edge
    # must annualize over the horizon, not over the number of rows.
    sims = pd.DataFrame({("AAPL", 0): [100.0, 80.0], ("AAPL", 1): [100.0, 140.0]})
    sims.columns = pd.MultiIndex.from_tuples(sims.columns, names=["ticker", "scenario"])
    alone = summarize_final_prices(sims["AAPL"], current_price=100.0, horizon_days=252)
    assert alone["growth_edge"] > 0.0

    weighted = summarize_weighted_portfolio(
        sims, current_prices={"AAPL": 100.0}, weights={"AAPL": 1.0}, horizon_days=252
    )
    equal = summarize_equal_weight_portfolio(
        sims, current_prices={"AAPL": 100.0}, horizon_days=252
    )

    assert weighted["growth_edge"] == pytest.approx(alone["growth_edge"])
    assert equal["growth_edge"] == pytest.approx(alone["growth_edge"])
