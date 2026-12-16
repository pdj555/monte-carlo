"""Decision rules built on top of simulation summaries."""

import math
from collections.abc import Mapping

import pandas as pd


# Score is annual compound growth over cash, in percentage points, earned at the
# growth-optimal (Kelly) stake. It is zero when holding the asset cannot beat cash.
BUY_EDGE_POINTS = 2.0
# Half Kelly: most of the growth of full Kelly for about half the volatility, and a
# margin for the error in a drift estimated from history.
KELLY_SCALE = 0.5


def rank_tickers(summaries: pd.DataFrame) -> pd.DataFrame:
    """Rank tickers by the compound growth over cash their Kelly stake earns.

    The score is ``100 * growth_edge``: points a year of log growth over cash.
    Drift and variance both scale with the horizon, so the stake and the edge do
    not change when only ``--days`` does, and neither does the verdict. AVOID means
    no stake beats cash; BUY means at least ``BUY_EDGE_POINTS`` a year.
    """

    if summaries.empty:
        return pd.DataFrame(
            columns=[
                "score",
                "expected_return",
                "prob_above_current",
                "value_at_risk_95_pct",
                "kelly_fraction",
                "recommendation",
            ]
        )

    required = {
        "expected_return",
        "prob_above_current",
        "value_at_risk_95_pct",
        "kelly_fraction",
        "growth_edge",
    }
    missing = sorted(required - set(summaries.columns))
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"summaries missing required columns: {joined}")

    carried = [
        "expected_return",
        "prob_above_current",
        "value_at_risk_95_pct",
        "kelly_fraction",
        "max_drawdown_q95",
        "expected_shortfall_95_pct",
        "expected_excess_return",
        "prob_beat_benchmark",
        "prob_hit_target",
        "prob_breach_max_loss",
    ]
    ranking = summaries.loc[:, [column for column in carried if column in summaries.columns]].copy()
    ranking["kelly_fraction"] = ranking["kelly_fraction"].clip(lower=0.0, upper=1.0)
    ranking["score"] = summaries["growth_edge"].clip(lower=0.0) * 100.0

    ranking["recommendation"] = "WATCH"
    ranking.loc[ranking["score"] >= BUY_EDGE_POINTS, "recommendation"] = "BUY"
    ranking.loc[ranking["score"] <= 0.0, "recommendation"] = "AVOID"
    ranking = ranking.sort_values("score", ascending=False, kind="stable")
    ranking.index.name = "ticker"
    return ranking


def recommend_allocations(
    rankings: pd.DataFrame,
    *,
    max_weight: float = 0.6,
    kelly_scale: float = KELLY_SCALE,
) -> pd.DataFrame:
    """Size each eligible ticker at a fraction of its Kelly stake.

    Each weight is ``kelly_scale * kelly_fraction``, capped at ``max_weight``. If
    the weights add up to more than 1 they are scaled down together; whatever is
    left stays in cash.
    """

    if rankings.empty:
        return pd.DataFrame(columns=["score", "value_at_risk_95_pct", "weight"])

    required = {"score", "value_at_risk_95_pct", "recommendation", "kelly_fraction"}
    missing = sorted(required - set(rankings.columns))
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"rankings missing required columns: {joined}")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be between 0 and 1")
    if not 0 < kelly_scale <= 1:
        raise ValueError("kelly_scale must be between 0 and 1")

    eligible = rankings[rankings["recommendation"] != "AVOID"].copy()
    weights = (eligible["kelly_fraction"].clip(lower=0.0, upper=1.0) * kelly_scale).clip(
        upper=max_weight
    )
    eligible = eligible[weights > 0.0]
    weights = weights[weights > 0.0]
    if eligible.empty:
        return pd.DataFrame(columns=["score", "value_at_risk_95_pct", "weight"])

    total = float(weights.sum())
    if total > 1.0:
        weights = weights / total

    allocation = eligible.loc[:, ["score", "value_at_risk_95_pct"]].copy()
    allocation["weight"] = weights
    allocation = allocation.sort_values("weight", ascending=False, kind="stable")
    allocation.index.name = "ticker"
    return allocation


def horizon_var_budget(daily_var_95_pct: float, days: float) -> float:
    """A 95% VaR budget stated per trading day, scaled to ``days`` by sqrt(time).

    VaR grows with the square root of the horizon. A fixed budget compared to VaR
    at whatever horizon was asked for is strict at a year and loose at a week.
    """

    if daily_var_95_pct < 0:
        raise ValueError("daily_var_95_pct must be non-negative")
    if days <= 0:
        raise ValueError("days must be positive")
    return float(daily_var_95_pct) * math.sqrt(float(days))


def enforce_portfolio_risk_budget(
    allocations: pd.DataFrame,
    rankings: pd.DataFrame,
    *,
    max_portfolio_var_95_pct: float,
    portfolio_var_95_pct: float | None = None,
) -> pd.DataFrame:
    """Scale allocations so portfolio 95% VaR stays within a hard budget.

    When ``portfolio_var_95_pct`` is supplied, the guard uses path-aware
    simulated portfolio VaR without allowing it to understate the conservative
    standalone ticker VaR blend. Otherwise it falls back to the standalone
    blend. Scaling is linear because the excess exposure is moved to cash.
    """

    if allocations.empty:
        return allocations.copy()
    if max_portfolio_var_95_pct < 0:
        raise ValueError("max_portfolio_var_95_pct must be non-negative")
    if portfolio_var_95_pct is not None and portfolio_var_95_pct < 0:
        raise ValueError("portfolio_var_95_pct must be non-negative when provided")
    if "weight" not in allocations.columns:
        raise ValueError("allocations missing required columns: weight")
    if "value_at_risk_95_pct" not in rankings.columns:
        raise ValueError("rankings missing required columns: value_at_risk_95_pct")

    scoped = allocations.copy()
    scoped_var = rankings.reindex(scoped.index)["value_at_risk_95_pct"].fillna(0.0)
    blended_var = float((scoped["weight"] * scoped_var).sum())
    if portfolio_var_95_pct is None:
        budget_var = blended_var
    else:
        budget_var = max(float(portfolio_var_95_pct), blended_var)

    if budget_var <= max_portfolio_var_95_pct or budget_var <= 0.0:
        return scoped

    scale = max_portfolio_var_95_pct / budget_var
    scoped["weight"] = scoped["weight"] * scale
    return scoped


def apply_risk_guards(
    rankings: pd.DataFrame,
    *,
    min_expected_return: float = 0.0,
    min_prob_above_current: float = 0.5,
    max_value_at_risk_95_pct: float | None = None,
    max_drawdown_q95: float | None = None,
    min_prob_hit_target: float | None = None,
    max_prob_breach_loss: float | None = None,
) -> pd.DataFrame:
    """Apply hard risk/reward filters to ranking output.

    There is no per-name VaR cap unless ``max_value_at_risk_95_pct`` is given:
    position size is set by the Kelly stake and the portfolio VaR budget, which
    shrink a volatile name instead of refusing it.
    """

    if rankings.empty:
        return rankings.copy()

    required = {
        "expected_return",
        "prob_above_current",
        "value_at_risk_95_pct",
        "recommendation",
    }
    missing = sorted(required - set(rankings.columns))
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"rankings missing required columns: {joined}")

    if not 0 <= min_prob_above_current <= 1:
        raise ValueError("min_prob_above_current must be between 0 and 1")
    if min_prob_hit_target is not None and not 0 <= min_prob_hit_target <= 1:
        raise ValueError("min_prob_hit_target must be between 0 and 1 when provided")
    if max_prob_breach_loss is not None and not 0 <= max_prob_breach_loss <= 1:
        raise ValueError("max_prob_breach_loss must be between 0 and 1 when provided")
    if max_value_at_risk_95_pct is not None and max_value_at_risk_95_pct < 0:
        raise ValueError("max_value_at_risk_95_pct must be non-negative when provided")
    if max_drawdown_q95 is not None and max_drawdown_q95 < 0:
        raise ValueError("max_drawdown_q95 must be non-negative when provided")

    guarded = rankings.copy()
    guarded["guardrail_reasons"] = ""

    fail_expected = guarded["expected_return"] < min_expected_return
    fail_prob = guarded["prob_above_current"] < min_prob_above_current
    fail_var = (
        guarded["value_at_risk_95_pct"] > max_value_at_risk_95_pct
        if max_value_at_risk_95_pct is not None
        else pd.Series(False, index=guarded.index)
    )
    fail_drawdown = (
        guarded["max_drawdown_q95"] > max_drawdown_q95
        if max_drawdown_q95 is not None and "max_drawdown_q95" in guarded.columns
        else pd.Series(False, index=guarded.index)
    )
    fail_target = (
        guarded["prob_hit_target"] < min_prob_hit_target
        if min_prob_hit_target is not None and "prob_hit_target" in guarded.columns
        else pd.Series(False, index=guarded.index)
    )
    fail_loss_breach = (
        guarded["prob_breach_max_loss"] > max_prob_breach_loss
        if max_prob_breach_loss is not None and "prob_breach_max_loss" in guarded.columns
        else pd.Series(False, index=guarded.index)
    )

    reasons = []
    for ticker in guarded.index:
        ticker_reasons: list[str] = []
        if bool(fail_expected.loc[ticker]):
            ticker_reasons.append(f"expected_return<{min_expected_return:.1%}")
        if bool(fail_prob.loc[ticker]):
            ticker_reasons.append(f"prob_above_current<{min_prob_above_current:.0%}")
        if bool(fail_var.loc[ticker]):
            ticker_reasons.append(f"value_at_risk_95_pct>{max_value_at_risk_95_pct:.1%}")
        if bool(fail_drawdown.loc[ticker]):
            ticker_reasons.append(f"max_drawdown_q95>{max_drawdown_q95:.1%}")
        if bool(fail_target.loc[ticker]):
            ticker_reasons.append(f"prob_hit_target<{min_prob_hit_target:.0%}")
        if bool(fail_loss_breach.loc[ticker]):
            ticker_reasons.append(f"prob_breach_max_loss>{max_prob_breach_loss:.0%}")
        reasons.append("; ".join(ticker_reasons))

    guarded["guardrail_reasons"] = reasons
    failed_any = (
        fail_expected
        | fail_prob
        | fail_var
        | fail_drawdown
        | fail_target
        | fail_loss_breach
    )
    guarded.loc[failed_any, "recommendation"] = "AVOID"
    return guarded


def build_action_plan(
    rankings: pd.DataFrame,
    allocations: pd.DataFrame,
) -> dict[str, object]:
    """Build a lean action plan from ranking and allocation tables."""

    if rankings.empty:
        return {
            "stance": "NO_TRADE",
            "headline": "No valid opportunities found.",
            "primary_pick": None,
            "focus_list": [],
            "avoid_list": [],
            "cash_weight": 1.0,
        }

    avoid_list = rankings.index[rankings["recommendation"] == "AVOID"].tolist()
    focus = rankings[rankings["recommendation"] != "AVOID"]

    if focus.empty or allocations.empty:
        return {
            "stance": "DEFENSIVE",
            "headline": "All candidates are high-risk or low-conviction. Hold cash.",
            "primary_pick": None,
            "focus_list": [],
            "avoid_list": avoid_list,
            "cash_weight": 1.0,
        }

    top_ticker = allocations.index[0]
    top_row = rankings.loc[top_ticker]
    top_weight = float(allocations.loc[top_ticker, "weight"])
    top_score = float(top_row["score"])

    if top_row["recommendation"] == "BUY" and top_weight >= 0.5:
        stance = "RISK_ON"
        verb = "Concentrate"
    elif top_score > 0:
        stance = "SELECTIVE"
        verb = "Accumulate"
    else:
        stance = "DEFENSIVE"
        verb = "Stay light"

    focus_list = allocations.index.tolist()
    headline = (
        f"{verb} in {top_ticker} ({top_weight:.1%} weight, "
        f"{top_score:+.1f} pts/yr compound growth over cash)."
    )
    if avoid_list:
        headline = f"{headline} Avoid {', '.join(avoid_list)}."
    cash_weight = 1.0 - float(allocations["weight"].sum())
    cash_weight = cash_weight if cash_weight >= 1e-9 else 0.0
    if cash_weight >= 0.0005:
        headline = f"{headline} Keep {cash_weight:.1%} in cash."

    return {
        "stance": stance,
        "headline": headline,
        "primary_pick": {
            "ticker": top_ticker,
            "weight": top_weight,
            "score": top_score,
            "expected_return": float(top_row["expected_return"]),
            "prob_above_current": float(top_row["prob_above_current"]),
            "value_at_risk_95_pct": float(top_row["value_at_risk_95_pct"]),
        },
        "focus_list": focus_list,
        "avoid_list": avoid_list,
        "cash_weight": cash_weight,
    }


def build_execution_plan(
    allocations: pd.DataFrame,
    *,
    current_prices: Mapping[str, float],
    capital: float,
    allow_fractional_shares: bool = False,
) -> pd.DataFrame:
    """Translate allocation weights into executable order sizes."""

    if allocations.empty:
        return pd.DataFrame(
            columns=["weight", "price", "target_dollars", "shares", "est_cost", "cash_drift"]
        )
    if capital <= 0:
        raise ValueError("capital must be positive")
    if "weight" not in allocations.columns:
        raise ValueError("allocations missing required columns: weight")

    plan = allocations.copy()
    plan["price"] = pd.Series(current_prices).reindex(plan.index)
    if plan["price"].isna().any():
        missing = ", ".join(plan.index[plan["price"].isna()].tolist())
        raise ValueError(f"missing current prices for: {missing}")
    if (plan["price"] <= 0).any():
        raise ValueError("current_prices must be positive")

    plan["target_dollars"] = plan["weight"].clip(lower=0.0) * float(capital)
    if allow_fractional_shares:
        plan["shares"] = plan["target_dollars"] / plan["price"]
    else:
        plan["shares"] = (plan["target_dollars"] / plan["price"]).floordiv(1)
    plan["shares"] = plan["shares"].astype(float)
    plan["est_cost"] = plan["shares"] * plan["price"]
    plan["cash_drift"] = plan["target_dollars"] - plan["est_cost"]
    return plan


__all__ = [
    "BUY_EDGE_POINTS",
    "KELLY_SCALE",
    "apply_risk_guards",
    "build_action_plan",
    "build_execution_plan",
    "enforce_portfolio_risk_budget",
    "horizon_var_budget",
    "rank_tickers",
    "recommend_allocations",
]
