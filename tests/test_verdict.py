"""The verdict must come from the asset, not from the horizon the caller picks.

Before this test, the ranking score added an expected return (which grows with
the horizon h) to tail-loss penalties (which grow with sqrt(h)) under fixed
thresholds, and a fixed 25% per-name VaR cap and a fixed 2% portfolio VaR budget
were compared to VaR at whatever horizon was asked for. On ten years of prices
with a known drift and volatility, every asset, from a broad index to a
high-growth stock, came back AVOID with 100% cash at 20, 63, 126 and 252 days.
"""

import numpy as np
import pandas as pd
import pytest

from public_cli import execute_public_simulate, parse_public_args

PROFILES = {
    # name: (annual drift, annual volatility)
    "IDX": (0.09, 0.17),
    "TYP": (0.12, 0.30),
}


@pytest.fixture(scope="module")
def price_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("prices")
    dates = pd.bdate_range("2015-01-02", periods=252 * 10)
    for offset, (name, (mu, sigma)) in enumerate(PROFILES.items()):
        shocks = np.random.default_rng(100 + offset).standard_normal(len(dates) - 1)
        shocks = (shocks - shocks.mean()) / shocks.std()
        dt = 1 / 252
        log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
        close = 100 * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))
        pd.DataFrame({"Date": dates, "Close": close}).to_csv(directory / f"{name}.csv", index=False)
    return directory


def _simulate(price_dir, ticker: str, days: int) -> dict:
    args = parse_public_args(
        [
            "simulate",
            ticker,
            "--source",
            "offline",
            "--data-path",
            str(price_dir),
            "--days",
            str(days),
            "--scenarios",
            "20000",
            "--seed",
            "42",
        ]
    )
    report = execute_public_simulate(args)["report"]
    return {
        "ranking": report["rankings"][ticker],
        "weight": report["allocations"].get(ticker, {}).get("weight", 0.0),
        "summary": report["results"][ticker]["summary"],
    }


@pytest.mark.parametrize("ticker", sorted(PROFILES))
@pytest.mark.parametrize("days", [20, 252])
def test_an_asset_that_beats_cash_is_held_at_every_horizon(price_dir, ticker, days):
    run = _simulate(price_dir, ticker, days)

    assert run["ranking"]["recommendation"] != "AVOID", run["ranking"]
    assert run["weight"] > 0.25


def test_the_stake_does_not_depend_on_the_horizon(price_dir):
    short = _simulate(price_dir, "TYP", 20)["summary"]
    long = _simulate(price_dir, "TYP", 252)["summary"]

    # Drift 12%, volatility 30%, cash 4%: f* is about (0.12 - 0.04) / 0.30**2 = 0.89.
    assert short["kelly_fraction"] == pytest.approx(long["kelly_fraction"], abs=0.15)
    assert short["growth_edge"] == pytest.approx(long["growth_edge"], abs=0.015)
