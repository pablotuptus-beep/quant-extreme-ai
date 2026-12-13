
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


# =====================================
# KONFIGURACJA
# =====================================

st.set_page_config(
    page_title="QUANT EXTREME AI",
    page_icon="₿",
    layout="wide",
)

STATE_FILE = Path(__file__).with_name("paper_state.json")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

INTERVAL = "1m"
CANDLE_LIMIT = 720
HORIZON = 5
EVT_QUANTILE = 0.95

REFRESH_INTERVAL = 60_000


# =====================================
# ODCZYT WSPÓLNEGO PORTFELA
# =====================================

def load_portfolio():
    if not STATE_FILE.exists():
        raise FileNotFoundError(
            "Nie znaleziono paper_state.json. "
            "Sprawdź, czy plik znajduje się w repozytorium."
        )

    with open(STATE_FILE, "r", encoding="utf-8") as file:
        state = json.load(file)

    required = [
        "initial_cash",
        "cash",
        "realized_pnl",
        "positions",
        "history",
        "last_processed",
    ]

    for key in required:
        if key not in state:
            raise ValueError(f"Brak pola w paper_state.json: {key}")

    return state


# =====================================
# DANE RYNKOWE
# =====================================

@st.cache_data(ttl=60, show_spinner=False)
def get_market_data(symbol):
    df = fetch_klines(
        symbol,
        interval=INTERVAL,
        limit=CANDLE_LIMIT,
    )

    if df is None or len(df) < 250:
        raise ValueError(f"{symbol}: za mało danych.")

    # Pomijamy potencjalnie otwartą świecę.
    closed = df.iloc[:-1].copy().reset_index(drop=True)

    indicators = calculate_indicators(closed)
    closed["atr"] = indicators["atr"]

    returns = build_horizon_returns(
        closed,
        horizon_minutes=HORIZON,
    )

    model = fit_evt_tails(
        returns,
        quantile=EVT_QUANTILE,
    )

    signal = generate_hybrid_signal(closed, model)

    last = closed.iloc[-1]

    return {
        "df": closed,
        "price": float(last["close"]),
        "atr": float(last["atr"]),
        "rsi": float(signal.get("rsi", 0.0)),
        "signal": signal.get("signal", "WAIT"),
        "reason": signal.get("reason", ""),
        "model": model,
        "last_candle": str(last["open_time"]),
    }


# =====================================
# PORTFEL
# =====================================

def calculate_equity(state, prices):
    equity = float(state["cash"])

    for symbol, position in state["positions"].items():
        mark_price = prices.get(
            symbol,
            float(position["entry"]),
        )

        equity += float(position["quantity"]) * mark_price

    return equity


# =====================================
# NAGŁÓWEK
# =====================================

st.title("₿ QUANT EXTREME AI")
st.caption(
    "PAPER RESEARCH MODE • BTC / ETH / SOL • "
    "Bez prawdziwych zleceń"
)

st.caption(
    "Czas lokalny: "
    + datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime("%Y-%m-%d %H:%M:%S")
)

st_autorefresh(
    interval=REFRESH_INTERVAL,
    key="quant_dashboard_refresh",
)

# =====================================
# PORTFEL — ODCZYT Z PAPER ENGINE
# =====================================

try:
    state = load_portfolio()
except Exception as error:
    st.error(f"Błąd odczytu portfela: {error}")
    st.info(
        "Dashboard odczytuje plik paper_state.json. "
        "Nie tworzy własnego portfela."
    )
    st.stop()


prices = {}
market_results = {}
market_errors = {}

with st.spinner("Pobieram dane rynkowe..."):
    for symbol in SYMBOLS:
        try:
            market_results[symbol] = get_market_data(symbol)
            prices[symbol] = market_results[symbol]["price"]
        except Exception as error:
            market_errors[symbol] = str(error)


equity = calculate_equity(state, prices)

initial_cash = float(state["initial_cash"])
cash = float(state["cash"])
realized_pnl = float(state["realized_pnl"])
total_pnl = equity - initial_cash

open_positions = state["positions"]
history = state["history"]


# =====================================
# GŁÓWNE METRYKI
# =====================================

st.header("Portfel PAPER")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Kapitał początkowy",
    f"{initial_cash:,.2f} €",
)

c2.metric(
    "Wartość portfela",
    f"{equity:,.2f} €",
    f"{total_pnl:+,.2f} €",
)

c3.metric(
    "Gotówka",
    f"{cash:,.2f} €",
)

c4.metric(
    "Zrealizowany PnL",
    f"{realized_pnl:+,.2f} €",
)

c5, c6, c7 = st.columns(3)

c5.metric(
    "Otwarte pozycje",
    len(open_positions),
)

c6.metric(
    "Zamknięte transakcje",
    len(history),
)

c7.metric(
    "Ryzyko na transakcję",
    "1%",
)

st.caption(
    "Wartość portfela uwzględnia gotówkę i wycenę "
    "otwartych pozycji według ostatnich dostępnych cen."
)


# =====================================
# STATUS SILNIKA
# =====================================

st.divider()
st.header("Sygnały rynkowe")

rows = []

for symbol in SYMBOLS:
    if symbol in market_results:
        market = market_results[symbol]

        rows.append({
            "Rynek": symbol,
            "Cena": market["price"],
            "Sygnał": market["signal"],
            "RSI": market["rsi"],
            "ATR": market["atr"],
            "Ostatnia świeca": market["last_candle"],
        })

    else:
        rows.append({
            "Rynek": symbol,
            "Cena": None,
            "Sygnał": "ERROR",
            "RSI": None,
            "ATR": None,
            "Ostatnia świeca": market_errors.get(symbol, ""),
        })

signals_df = pd.DataFrame(rows)

st.dataframe(
    signals_df,
    use_container_width=True,
    hide_index=True,
)

for symbol, error in market_errors.items():
    st.warning(f"{symbol}: {error}")


# =====================================
# AKTYWNE POZYCJE
# =====================================

st.divider()
st.header("Aktywne pozycje")

if open_positions:
    position_rows = []

    for symbol, position in open_positions.items():
        current_price = prices.get(
            symbol,
            float(position["entry"]),
        )

        quantity = float(position["quantity"])
        entry = float(position["entry"])

        unrealized = (current_price - entry) * quantity

        position_rows.append({
            "Rynek": symbol,
            "Kierunek": position["direction"],
            "Wejście": entry,
            "Aktualna cena": current_price,
            "Stop Loss": position["stop"],
            "Take Profit": position["target"],
            "Ilość": quantity,
            "Wynik niezrealizowany": unrealized,
        })

    st.dataframe(
        pd.DataFrame(position_rows),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Brak otwartych pozycji PAPER.")


# =====================================
# HISTORIA TRANSAKCJI
# =====================================

st.divider()
st.header("Historia transakcji")

if history:
    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df.sort_values(
            "exit_time",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Nie ma jeszcze zamkniętych transakcji.")


# =====================================
# WYKRES BTC
# =====================================

st.divider()
st.header("BTC/USDT — wykres 1 min")

if "BTCUSDT" in market_results:
    chart_df = market_results["BTCUSDT"]["df"].copy()

    chart_df["open_time"] = pd.to_datetime(
        chart_df["open_time"],
        utc=True,
        errors="coerce",
    )

    for column in ["open", "high", "low", "close"]:
        chart_df[column] = pd.to_numeric(
            chart_df[column],
            errors="coerce",
        )

    chart_df = (
        chart_df.dropna(
            subset=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
            ]
        )
        .sort_values("open_time")
        .drop_duplicates("open_time")
        .reset_index(drop=True)
    )

    if len(chart_df) >= 2:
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
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="Czas",
            yaxis_title="Cena USDT",
            xaxis_rangeslider_visible=False,
            showlegend=False,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displayModeBar": True,
                "scrollZoom": True,
            },
        )
    else:
        st.warning("Za mało danych do wykresu BTC.")
else:
    st.warning("Nie udało się pobrać danych BTC.")


# =====================================
# DIAGNOSTYKA EVT
# =====================================

st.divider()
st.header("Diagnostyka EVT / GPD")

if "BTCUSDT" in market_results:
    model = market_results["BTCUSDT"]["model"]

    left, right = st.columns(2)

    with left:
        st.markdown("**Ogon wzrostowy BTC**")
        st.write(
            f"Próg: {model['upper_threshold'] * 100:.4f}%"
        )
        st.json(model["upper_gpd"])

    with right:
        st.markdown("**Ogon spadkowy BTC**")
        st.write(
            f"Próg: {-model['lower_loss_threshold'] * 100:.4f}%"
        )
        st.json(model["lower_gpd"])

    st.write(
        f"Liczba obserwacji: {model['sample_size']}"
    )


# =====================================
# INFORMACJE O ZAPISIE
# =====================================

st.divider()
st.header("Synchronizacja portfela")

st.write(
    "**Ostatni zapis silnika:**",
    state.get("updated_at", "Brak informacji"),
)

st.write(
    "**Ostatnie przetworzone świece:**"
)

st.json(state["last_processed"])

st.caption(
    "Dashboard jest tylko do odczytu. "
    "Pozycjami zarządza paper_engine.py uruchamiany przez GitHub Actions. "
    "Dane portfela pochodzą z paper_state.json."
)

st.warning(
    "To symulator badawczy. Wyniki historyczne i sygnały modelu "
    "nie gwarantują zysku. Nie są składane prawdziwe zlecenia."
)

st.caption(
    "Ostatnie odświeżenie: "
    + datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
)
