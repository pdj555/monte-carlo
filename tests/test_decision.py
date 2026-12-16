import pandas as pd
import pytest

from decision import (
    apply_risk_guards,
    build_action_plan,
    build_execution_plan,
    enforce_portfolio_risk_budget,
    horizon_var_budget,
    rank_tickers,
    recommend_allocations,
)


def _summaries(**columns):
    base = {
        "expected_return": 0.10,
        "prob_above_current": 0.6,
        "value_at_risk_95_pct": 0.2,
        "kelly_fraction": 0.5,
        "growth_edge": 0.03,
    }
    tickers = sorted({ticker for values in columns.values() for ticker in values})
    frame = {name: {ticker: value for ticker in tickers} for name, value in base.items()}
    for name, values in columns.items():
        frame.setdefault(name, {}).update(values)
    return pd.DataFrame(frame)


def test_rank_tickers_orders_by_growth_edge_and_labels_it():
    summaries = _summaries(
        growth_edge={"AAPL": 0.05, "MSFT": 0.01, "TSLA": 0.0},
        kelly_fraction={"AAPL": 0.8, "MSFT": 0.2, "TSLA": 0.0},
    )

    ranked = rank_tickers(summaries)

    assert list(ranked.index) == ["AAPL", "MSFT", "TSLA"]
    assert ranked["score"].tolist() == pytest.approx([5.0, 1.0, 0.0])
    assert ranked["recommendation"].tolist() == ["BUY", "WATCH", "AVOID"]


def test_rank_tickers_does_not_penalize_volatility_twice():
    # Same growth edge, very different tails: the edge already prices the variance.
    summaries = _summaries(
        growth_edge={"CALM": 0.04, "WILD": 0.04},
        value_at_risk_95_pct={"CALM": 0.15, "WILD": 0.45},
    )

    ranked = rank_tickers(summaries)

    assert set(ranked["recommendation"]) == {"BUY"}


def test_rank_tickers_requires_the_growth_edge():
    with pytest.raises(ValueError, match="growth_edge"):
        rank_tickers(_summaries(growth_edge={"AAPL": 0.03}).drop(columns="growth_edge"))


def test_recommend_allocations_sizes_at_half_kelly():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 6.0, "MSFT": 3.0},
            "value_at_risk_95_pct": {"AAPL": 0.3, "MSFT": 0.2},
            "kelly_fraction": {"AAPL": 0.8, "MSFT": 0.4},
            "recommendation": {"AAPL": "BUY", "MSFT": "BUY"},
        }
    )

    allocation = recommend_allocations(rankings)

    assert allocation["weight"].to_dict() == pytest.approx({"AAPL": 0.4, "MSFT": 0.2})


def test_recommend_allocations_respects_kelly_signal_boost():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 10.0, "MSFT": 10.0},
            "value_at_risk_95_pct": {"AAPL": 0.08, "MSFT": 0.08},
            "kelly_fraction": {"AAPL": 0.7, "MSFT": 0.1},
            "recommendation": {"AAPL": "BUY", "MSFT": "BUY"},
        }
    )

    allocation = recommend_allocations(rankings)

    assert allocation.loc["AAPL", "weight"] > allocation.loc["MSFT", "weight"]


def test_recommend_allocations_scales_stakes_that_add_up_past_one():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 14.0, "MSFT": 7.0, "NVDA": 5.0, "TSLA": 0.0},
            "value_at_risk_95_pct": {"AAPL": 0.10, "MSFT": 0.04, "NVDA": 0.3, "TSLA": 0.25},
            "kelly_fraction": {"AAPL": 1.0, "MSFT": 1.0, "NVDA": 1.0, "TSLA": 0.0},
            "recommendation": {"AAPL": "BUY", "MSFT": "BUY", "NVDA": "BUY", "TSLA": "AVOID"},
        }
    )

    allocation = recommend_allocations(rankings)

    assert sorted(allocation.index) == ["AAPL", "MSFT", "NVDA"]
    assert allocation["weight"].sum() == pytest.approx(1.0)
    assert allocation["weight"].tolist() == pytest.approx([1 / 3] * 3)


def test_recommend_allocations_returns_empty_when_only_avoid():
    rankings = pd.DataFrame(
        {
            "score": {"TSLA": 0.0},
            "value_at_risk_95_pct": {"TSLA": 0.30},
            "kelly_fraction": {"TSLA": 0.0},
            "recommendation": {"TSLA": "AVOID"},
        }
    )

    allocation = recommend_allocations(rankings)

    assert allocation.empty


def test_build_action_plan_returns_risk_on_for_high_conviction():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 16.0, "MSFT": 6.0, "TSLA": -4.0},
            "expected_return": {"AAPL": 0.20, "MSFT": 0.09, "TSLA": -0.01},
            "prob_above_current": {"AAPL": 0.65, "MSFT": 0.58, "TSLA": 0.45},
            "value_at_risk_95_pct": {"AAPL": 0.08, "MSFT": 0.05, "TSLA": 0.25},
            "recommendation": {"AAPL": "BUY", "MSFT": "WATCH", "TSLA": "AVOID"},
        }
    )
    allocations = pd.DataFrame(
        {
            "score": {"AAPL": 16.0, "MSFT": 6.0},
            "value_at_risk_95_pct": {"AAPL": 0.08, "MSFT": 0.05},
            "weight": {"AAPL": 0.62, "MSFT": 0.38},
        }
    )

    plan = build_action_plan(rankings, allocations)

    assert plan["stance"] == "RISK_ON"
    assert plan["primary_pick"]["ticker"] == "AAPL"
    assert plan["avoid_list"] == ["TSLA"]


def test_recommend_allocations_leaves_cash_when_cap_is_binding():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 15.0},
            "value_at_risk_95_pct": {"AAPL": 0.08},
            "kelly_fraction": {"AAPL": 1.0},
            "recommendation": {"AAPL": "BUY"},
        }
    )

    assert recommend_allocations(rankings).loc["AAPL", "weight"] == pytest.approx(0.5)
    capped = recommend_allocations(rankings, max_weight=0.3)
    assert capped.loc["AAPL", "weight"] == pytest.approx(0.3)


def test_apply_risk_guards_has_no_per_name_var_cap_by_default():
    rankings = pd.DataFrame(
        {
            "score": {"NVDA": 9.0},
            "expected_return": {"NVDA": 0.3},
            "prob_above_current": {"NVDA": 0.62},
            "value_at_risk_95_pct": {"NVDA": 0.45},
            "recommendation": {"NVDA": "BUY"},
        }
    )

    assert apply_risk_guards(rankings).loc["NVDA", "recommendation"] == "BUY"


def test_horizon_var_budget_scales_with_the_square_root_of_time():
    assert horizon_var_budget(0.02, 1) == pytest.approx(0.02)
    assert horizon_var_budget(0.02, 25) == pytest.approx(0.10)
    assert horizon_var_budget(0.02, 252) == pytest.approx(0.02 * 252**0.5)


def test_build_action_plan_reports_cash_buffer_when_not_fully_invested():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 15.0},
            "expected_return": {"AAPL": 0.2},
            "prob_above_current": {"AAPL": 0.62},
            "value_at_risk_95_pct": {"AAPL": 0.08},
            "recommendation": {"AAPL": "BUY"},
        }
    )
    allocations = pd.DataFrame(
        {
            "score": {"AAPL": 15.0},
            "value_at_risk_95_pct": {"AAPL": 0.08},
            "weight": {"AAPL": 0.6},
        }
    )

    plan = build_action_plan(rankings, allocations)

    assert plan["cash_weight"] == pytest.approx(0.4)
    assert "Keep 40.0% in cash." in plan["headline"]

    # Weights that add up to 1 up to rounding leave no cash worth a sentence.
    full = allocations.assign(weight=[0.7 + 0.1 + 0.1 + 0.1])
    plan = build_action_plan(rankings, full)
    assert plan["cash_weight"] == 0.0
    assert "Keep" not in plan["headline"]


def test_build_action_plan_returns_no_trade_when_empty():
    plan = build_action_plan(pd.DataFrame(), pd.DataFrame())

    assert plan["stance"] == "NO_TRADE"
    assert plan["primary_pick"] is None


def test_apply_risk_guards_marks_failures_as_avoid():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 12.0, "TSLA": 11.0},
            "expected_return": {"AAPL": 0.12, "TSLA": 0.09},
            "prob_above_current": {"AAPL": 0.64, "TSLA": 0.49},
            "value_at_risk_95_pct": {"AAPL": 0.09, "TSLA": 0.31},
            "max_drawdown_q95": {"AAPL": 0.12, "TSLA": 0.44},
            "recommendation": {"AAPL": "BUY", "TSLA": "BUY"},
        }
    )

    guarded = apply_risk_guards(
        rankings,
        min_expected_return=0.1,
        min_prob_above_current=0.55,
        max_value_at_risk_95_pct=0.2,
    )

    assert guarded.loc["AAPL", "recommendation"] == "BUY"
    assert guarded.loc["TSLA", "recommendation"] == "AVOID"
    assert "prob_above_current<55%" in guarded.loc["TSLA", "guardrail_reasons"]


def test_apply_risk_guards_enforces_drawdown_cap_when_configured():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 13.0, "TSLA": 14.0},
            "expected_return": {"AAPL": 0.13, "TSLA": 0.2},
            "prob_above_current": {"AAPL": 0.63, "TSLA": 0.61},
            "value_at_risk_95_pct": {"AAPL": 0.08, "TSLA": 0.11},
            "max_drawdown_q95": {"AAPL": 0.25, "TSLA": 0.42},
            "recommendation": {"AAPL": "BUY", "TSLA": "BUY"},
        }
    )

    guarded = apply_risk_guards(rankings, max_drawdown_q95=0.3)

    assert guarded.loc["AAPL", "recommendation"] == "BUY"
    assert guarded.loc["TSLA", "recommendation"] == "AVOID"
    assert "max_drawdown_q95>30.0%" in guarded.loc["TSLA", "guardrail_reasons"]


def test_apply_risk_guards_can_enforce_target_and_loss_breach_probabilities():
    rankings = pd.DataFrame(
        {
            "score": {"AAPL": 12.0, "TSLA": 13.0},
            "expected_return": {"AAPL": 0.12, "TSLA": 0.14},
            "prob_above_current": {"AAPL": 0.62, "TSLA": 0.61},
            "value_at_risk_95_pct": {"AAPL": 0.08, "TSLA": 0.09},
            "prob_hit_target": {"AAPL": 0.42, "TSLA": 0.30},
            "prob_breach_max_loss": {"AAPL": 0.16, "TSLA": 0.28},
            "recommendation": {"AAPL": "BUY", "TSLA": "BUY"},
        }
    )

    guarded = apply_risk_guards(
        rankings,
        min_prob_hit_target=0.4,
        max_prob_breach_loss=0.2,
    )

    assert guarded.loc["AAPL", "recommendation"] == "BUY"
    assert guarded.loc["TSLA", "recommendation"] == "AVOID"
    assert "prob_hit_target<40%" in guarded.loc["TSLA", "guardrail_reasons"]
    assert "prob_breach_max_loss>20%" in guarded.loc["TSLA", "guardrail_reasons"]


def test_enforce_portfolio_risk_budget_scales_weights_when_budget_exceeded():
    rankings = pd.DataFrame(
        {
            "value_at_risk_95_pct": {"AAPL": 0.20, "MSFT": 0.10},
        }
    )
    allocations = pd.DataFrame(
        {
            "weight": {"AAPL": 0.6, "MSFT": 0.4},
        }
    )

    constrained = enforce_portfolio_risk_budget(
        allocations,
        rankings,
        max_portfolio_var_95_pct=0.08,
    )

    blended = float((constrained["weight"] * rankings["value_at_risk_95_pct"]).sum())
    assert blended == pytest.approx(0.08)
    assert constrained["weight"].sum() < allocations["weight"].sum()


def test_enforce_portfolio_risk_budget_uses_path_aware_var_when_supplied():
    rankings = pd.DataFrame(
        {
            "value_at_risk_95_pct": {"AAPL": 0.05, "MSFT": 0.05},
        }
    )
    allocations = pd.DataFrame(
        {
            "weight": {"AAPL": 0.5, "MSFT": 0.5},
        }
    )

    constrained = enforce_portfolio_risk_budget(
        allocations,
        rankings,
        max_portfolio_var_95_pct=0.08,
        portfolio_var_95_pct=0.10,
    )

    assert constrained["weight"].sum() == pytest.approx(0.8)
    assert constrained.loc["AAPL", "weight"] == pytest.approx(0.4)


def test_enforce_portfolio_risk_budget_keeps_weights_when_under_budget():
    rankings = pd.DataFrame(
        {
            "value_at_risk_95_pct": {"AAPL": 0.05, "MSFT": 0.03},
        }
    )
    allocations = pd.DataFrame(
        {
            "weight": {"AAPL": 0.5, "MSFT": 0.5},
        }
    )

    constrained = enforce_portfolio_risk_budget(
        allocations,
        rankings,
        max_portfolio_var_95_pct=0.08,
    )

    pd.testing.assert_frame_equal(constrained, allocations)


def test_build_execution_plan_rounds_to_whole_shares_by_default():
    allocations = pd.DataFrame(
        {
            "weight": {"AAPL": 0.6, "MSFT": 0.4},
            "score": {"AAPL": 12.0, "MSFT": 9.0},
            "value_at_risk_95_pct": {"AAPL": 0.1, "MSFT": 0.06},
        }
    )

    plan = build_execution_plan(
        allocations,
        current_prices={"AAPL": 101.0, "MSFT": 50.0},
        capital=1000.0,
    )

    assert plan.loc["AAPL", "shares"] == pytest.approx(5.0)
    assert plan.loc["MSFT", "shares"] == pytest.approx(8.0)
    assert plan.loc["AAPL", "cash_drift"] == pytest.approx(95.0)


def test_build_execution_plan_supports_fractional_shares():
    allocations = pd.DataFrame({"weight": {"AAPL": 0.5}})

    plan = build_execution_plan(
        allocations,
        current_prices={"AAPL": 120.0},
        capital=1000.0,
        allow_fractional_shares=True,
    )

    assert plan.loc["AAPL", "shares"] == pytest.approx(1000.0 * 0.5 / 120.0)
    assert plan.loc["AAPL", "cash_drift"] == pytest.approx(0.0)
