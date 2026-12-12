import pandas as pd
import numpy as np

from quant_engine import (
    fetch_klines,
    build_horizon_returns,
    fit_evt_tails,
    calculate_indicators,
    generate_hybrid_signal,
)


def run_backtest():
    print("QUANT EXTREME AI — BACKTEST")

    df = fetch_klines("BTCUSDT", interval="1m", limit=720)

    if df is None or len(df) < 300:
        print("Za mało danych do testu.")
        return

    df = df.copy().reset_index(drop=True)
    df = df.iloc[:-1].copy()

    trades = []
    horizon = 5
    lookback = 300

    for i in range(lookback, len(df) - horizon):
        history = df.iloc[i - lookback:i].copy()
        current = df.iloc[i]

        returns = build_horizon_returns(history, horizon=horizon)
        tails = fit_evt_tails(returns, threshold_quantile=0.95)
        indicators = calculate_indicators(history)

        signal = generate_hybrid_signal(tails, indicators)

        if signal not in ("LONG", "SHORT"):
            continue

        entry = float(current["close"])
        future_price = float(df.iloc[i + horizon]["close"])

        if signal == "LONG":
            result = (future_price - entry) / entry
        else:
            result = (entry - future_price) / entry

        trades.append({
            "signal": signal,
            "entry": entry,
            "exit": future_price,
            "return_pct": result * 100,
        })

    if not trades:
        print("Brak transakcji.")
        return

    results = pd.DataFrame(trades)

    wins = results[results["return_pct"] > 0]
    losses = results[results["return_pct"] <= 0]

    print("\nLICZBA TRANSAKCJI:", len(results))
    print("WYGRANE:", len(wins))
    print("PRZEGRANE:", len(losses))
    print("SKUTECZNOŚĆ:", round(len(wins) / len(results) * 100, 2), "%")
    print("ŚREDNI WYNIK:", round(results["return_pct"].mean(), 4), "%")
    print("ŁĄCZNY WYNIK:", round(results["return_pct"].sum(), 4), "%")

    results.to_csv("backtest_results.csv", index=False)
    print("\nZapisano backtest_results.csv")


if __name__ == "__main__":
    run_backtest()
