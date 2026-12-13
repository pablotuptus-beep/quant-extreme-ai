
import json
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import plotly.graph_objects as go

from quant_engine import (
    fetch_klines,
    build_horizon_returns,
    fit_evt_tails,
    generate_hybrid_signal,
    calculate_indicators,
)

# ==========================================
# KONFIGURACJA
# ==========================================

st.set_page_config(
    page_title="QUANT EXTREME AI",
    page_icon="₿",
    layout="wide",
)

STATE_FILE = Path("paper_state.json")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

st_autorefresh(interval=30000, key="dashboard_refresh")

# ==========================================
# FUNKCJE
# ==========================================

def load_portfolio():
    """Odczytuje wspólny portfel zapisany przez paper_engine.py."""
    if not STATE_FILE.exists():
        return None

    try:
        with STATE_FILE.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def euro(value):
    try:
        return f"{float(value):,.2f} €"
    except (TypeError, ValueError):
        return "—"


def prepare_chart(data):
    chart = data.copy()

    chart["open_time"] = pd.to_datetime(
        chart["open_time"],
        utc=True,
        errors="coerce",
    )

    for column in ["open", "high", "low", "close"]:
        chart[column] = pd.to_numeric(
            chart[column],
            errors="coerce",
        )

    return (
        chart.dropna(
            subset=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
            ]
        )
        .sort_values("open_time")
        .drop_duplicates(subset=["open_time"])
        .reset_index(drop=True)
    )


def show_positions(positions):
    if not positions:
        st.info("Brak otwartych pozycji.")
        return

    rows = []

    for symbol, position in positions.items():
        if not isinstance(position, dict):
            continue

        rows.append({
            "Rynek": symbol,
            "Kierunek": position.get("direction", "—"),
            "Wejście": position.get(
                "entry",
                position.get("entry_price", "—"),
            ),
            "Stop Loss": position.get("stop", "—"),
            "Take Profit": position.get("target", "—"),
            "Wielkość pozycji": position.get(
                "quantity",
                position.get("notional", "—"),
            ),
        })

    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.json(positions)


# ==========================================
# NAGŁÓWEK
# ==========================================

st.title("₿ QUANT EXTREME AI")

st.caption(
    "PAPER RESEARCH MODE • BTC / ETH / SOL • "
    "Bez prawdziwych zleceń"
)

now = datetime.now(ZoneInfo("Europe/Berlin"))

st.caption(
    "Czas lokalny: " + now.strftime("%Y-%m-%d %H:%M:%S")
)

# ==========================================
# WSPÓLNY PORTFEL
# ==========================================

st.header("Portfel PAPER")

portfolio = load_portfolio()

if portfolio is None:
    st.error(
        "Nie można odczytać paper_state.json. "
        "Sprawdź, czy plik istnieje w repozytorium."
    )
    st.stop()

initial_cash = float(portfolio.get("initial_cash", 500.0))
cash = float(portfolio.get("cash", initial_cash))
realized_pnl = float(portfolio.get("realized_pnl", 0.0))

positions = portfolio.get("positions", {})
history = portfolio.get("history", [])

if not isinstance(positions, dict):
    positions = {}

if not isinstance(history, list):
    history = []

# W tym widoku wartość portfela pokazujemy jako gotówkę.
# Nie dodajemy niezrealizowanego PnL bez potwierdzonego
# formatu pozycji w paper_engine.py.

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Kapitał początkowy",
        euro(initial_cash),
    )

with col2:
    st.metric(
        "Gotówka",
        euro(cash),
    )

col3, col4 = st.columns(2)

with col3:
    st.metric(
        "Zrealizowany PnL",
        euro(realized_pnl),
        delta=euro(realized_pnl),
    )

with col4:
    st.metric(
        "Otwarte pozycje",
        len(positions),
    )

st.caption(
    "Dane portfela pochodzą z paper_state.json. "
    "Dashboard nie otwiera ani nie zamyka transakcji."
)

st.divider()

# ==========================================
# OTWARTE POZYCJE
# ==========================================

st.header("Otwarte pozycje")

show_positions(positions)

st.divider()

# ==========================================
# HISTORIA TRANSAKCJI
# ==========================================

st.header("Historia transakcji")

if history:
    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Brak zakończonych transakcji.")

st.divider()

# ==========================================
# ANALIZA RYNKÓW
# ==========================================

st.header("Analiza rynku")

market_data = {}

for symbol in SYMBOLS:
    with st.expander(symbol, expanded=(symbol == "BTCUSDT")):
        try:
            df = fetch_klines(symbol, "1m", 720)

            if df is None or len(df) < 100:
                st.warning("Za mało danych do analizy.")
                continue

            price = float(df["close"].iloc[-1])

            returns = build_horizon_returns(df, 5)
            model = fit_evt_tails(
                returns,
                quantile=0.95,
            )

            signal = generate_hybrid_signal(df, model)

            market_data[symbol] = {
                "df": df,
                "price": price,
                "signal": signal,
                "model": model,
            }

            signal_name = signal.get("signal", "WAIT")

            a, b, c = st.columns(3)

            a.metric(
                "Cena",
                f"{price:,.4f}",
            )

            b.metric(
                "Sygnał",
                signal_name,
            )

            b.metric(
                "RSI",
                f"{signal.get('rsi', 0):.2f}",
            )

            c.metric(
                "Ostatni zwrot 5 min",
                f"{returns.iloc[-1] * 100:+.4f}%",
            )

            st.write(
                "Powód sygnału:",
                signal.get("reason", "Brak informacji"),
            )

        except Exception as error:
            st.error(
                f"Błąd analizy {symbol}: {error}"
            )

st.divider()

# ==========================================
# WYKRES BTC
# ==========================================

st.header("BTC/USDT — wykres świecowy 1 min")

try:
    btc = market_data.get("BTCUSDT")

    if btc is None:
        st.warning(
            "Dane BTC nie są obecnie dostępne."
        )
    else:
        chart_df = prepare_chart(btc["df"])

        if len(chart_df) < 2:
            st.warning("Za mało świec do wykresu.")
        else:
            fig = go.Figure()

            fig.add_trace(
                go.Candlestick(
                    x=chart_df["open_time"],
                    open=chart_df["open"],
                    high=chart_df["high"],
                    low=chart_df["low"],
                    close=chart_df["close"],
                    name="BTC/USDT",
                )
            )

            fig.update_layout(
                template="plotly_dark",
                height=500,
                margin=dict(
                    l=10,
                    r=10,
                    t=30,
                    b=10,
                ),
                xaxis_title="Czas",
                yaxis_title="Cena USDT",
                xaxis_rangeslider_visible=False,
                showlegend=False,
            )

            fig.update_xaxes(
                type="date",
                showgrid=True,
            )

            fig.update_yaxes(
                autorange=True,
                fixedrange=False,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "displayModeBar": True,
                    "scrollZoom": True,
                },
            )

            st.caption(
                f"Liczba świec: {len(chart_df)} | "
                f"Ostatnia świeca: "
                f"{chart_df['open_time'].iloc[-1]}"
            )

except Exception as error:
    st.error(f"Błąd wykresu: {error}")

st.divider()

# ==========================================
# DIAGNOSTYKA PORTFELA
# ==========================================

st.header("Diagnostyka")

st.write(
    "Wersja stanu:",
    portfolio.get("version", "—"),
)

st.write(
    "Ostatnia aktualizacja portfela:",
    portfolio.get("updated_at", "—"),
)

st.write(
    "Ostatnie przetworzone świece:"
)

st.json(
    portfolio.get("last_processed", {})
)

st.warning(
    "To środowisko badawcze PAPER. "
    "Nie składa prawdziwych zleceń. "
    "Wyniki historyczne i sygnały modelu "
    "nie gwarantują zysku."
)

st.caption(
    "Ostatnie odświeżenie dashboardu: "
    + datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
)


     
