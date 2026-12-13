
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh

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

REPO_OWNER = "pablotuptus-beep"
REPO_NAME = "quant-extreme-ai"
BRANCH = "main"

STATE_URL = (
    f"https://raw.githubusercontent.com/"
    f"{REPO_OWNER}/{REPO_NAME}/{BRANCH}/paper_state.json"
)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

REFRESH_SECONDS = 30


# ==========================================
# POBIERANIE WSPÓLNEGO PORTFELA Z GITHUB
# ==========================================

@st.cache_data(ttl=20)
def load_remote_state(cache_key):
    response = requests.get(
        STATE_URL,
        params={"v": cache_key},
        headers={"Cache-Control": "no-cache"},
        timeout=15,
    )
    response.raise_for_status()
    state = response.json()

    required = [
        "initial_cash",
        "cash",
        "realized_pnl",
        "positions",
        "history",
    ]

    for key in required:
        if key not in state:
            raise ValueError(f"Brak pola w paper_state.json: {key}")

    return state


# ==========================================
# FORMATOWANIE
# ==========================================

def euro(value):
    return f"{float(value):+,.2f} €"


def price_format(value):
    return f"{float(value):,.8f}".rstrip("0").rstrip(".")


# ==========================================
# NAGŁÓWEK I ODŚWIEŻANIE
# ==========================================

st_autorefresh(
    interval=REFRESH_SECONDS * 1000,
    key="quant_dashboard_refresh",
)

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

st.caption(
    f"Odświeżanie dashboardu co {REFRESH_SECONDS} sekund"
)


# ==========================================
# PORTFEL
# ==========================================

st.header("Portfel PAPER")

try:
    cache_key = int(time.time() // 20)
    state = load_remote_state(cache_key)

except Exception as error:
    st.error(
        "Nie udało się pobrać paper_state.json z GitHub."
    )
    st.code(str(error))
    st.info(
        "Sprawdź, czy repozytorium jest publiczne "
        "i czy plik paper_state.json znajduje się "
        "w głównym katalogu gałęzi main."
    )
    st.stop()


initial_cash = float(state["initial_cash"])
cash = float(state["cash"])
realized_pnl = float(state["realized_pnl"])
positions = state.get("positions", {})
history = state.get("history", [])

# Pobieramy aktualne ceny do wyceny pozycji.
prices = {}

for symbol in SYMBOLS:
    try:
        market_df = fetch_klines(
            symbol,
            interval="1m",
            limit=5,
        )

        if market_df is not None and not market_df.empty:
            prices[symbol] = float(
                market_df["close"].iloc[-1]
            )

    except Exception as error:
        st.warning(
            f"Nie udało się pobrać ceny {symbol}: {error}"
        )


market_value = 0.0
unrealized_pnl = 0.0

for symbol, position in positions.items():
    quantity = float(position["quantity"])
    entry = float(position["entry"])
    entry_fee = float(position.get("entry_fee", 0.0))

    current_price = prices.get(symbol, entry)

    market_value += quantity * current_price

    estimated_exit_fee = (
        quantity * current_price * 0.001
    )

    unrealized_pnl += (
        quantity * (current_price - entry)
        - entry_fee
        - estimated_exit_fee
    )

equity = cash + market_value
total_pnl = equity - initial_cash

# ==========================================
# METRYKI PORTFELA
# ==========================================

c1, c2 = st.columns(2)

c1.metric(
    "Kapitał początkowy",
    f"{initial_cash:,.2f} €",
)

c2.metric(
    "Wartość portfela",
    f"{equity:,.2f} €",
    delta=euro(total_pnl),
)

c3, c4 = st.columns(2)

c3.metric(
    "Gotówka",
    f"{cash:,.2f} €",
)

c4.metric(
    "Wartość otwartych pozycji",
    f"{market_value:,.2f} €",
)

c5, c6 = st.columns(2)

c5.metric(
    "Zrealizowany PnL",
    euro(realized_pnl),
)

c6.metric(
    "Niezrealizowany PnL",
    euro(unrealized_pnl),
)

st.metric(
    "Otwarte pozycje",
    len(positions),
)

st.caption(
    "Wycena niezrealizowanego wyniku jest orientacyjna "
    "i uwzględnia szacowaną prowizję wyjścia."
)


# ==========================================
# OTWARTE POZYCJE
# ==========================================

st.divider()
st.header("Otwarte pozycje")

if positions:
    rows = []

    for symbol, position in positions.items():
        current_price = prices.get(
            symbol,
            float(position["entry"]),
        )

        quantity = float(position["quantity"])
        entry = float(position["entry"])

        estimated_pnl = (
            quantity * (current_price - entry)
            - float(position.get("entry_fee", 0.0))
            - quantity * current_price * 0.001
        )

        rows.append({
            "Symbol": symbol,
            "Kierunek": position.get("direction", "LONG"),
            "Wejście": price_format(entry),
            "Aktualna cena": price_format(current_price),
            "Stop Loss": price_format(position["stop"]),
            "Take Profit": price_format(position["target"]),
            "Ilość": round(quantity, 8),
            "Wynik szacowany €": round(estimated_pnl, 2),
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )

else:
    st.info("Brak otwartych pozycji.")


# ==========================================
# HISTORIA TRANSAKCJI
# ==========================================

st.divider()
st.header("Historia transakcji")

if history:
    history_df = pd.DataFrame(history)

    preferred_columns = [
        "symbol",
        "direction",
        "entry_time",
        "exit_time",
        "entry",
        "exit",
        "quantity",
        "gross_pnl_eur",
        "pnl_eur",
        "fees_eur",
        "reason",
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in history_df.columns
    ]

    st.dataframe(
        history_df[available_columns],
        use_container_width=True,
        hide_index=True,
    )

    if "pnl_eur" in history_df.columns:
        st.metric(
            "Liczba zamkniętych transakcji",
            len(history_df),
        )

else:
    st.info("Nie ma jeszcze zamkniętych transakcji.")


# ==========================================
# WYKRES BTC
# ==========================================

st.divider()
st.header("BTC/USDT — wykres świecowy 1 min")

try:
    df = fetch_klines(
        "BTCUSDT",
        interval="1m",
        limit=300,
    )

    if df is None or len(df) < 2:
        st.warning("Za mało danych do wykresu.")

    else:
        chart_df = df.copy()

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
        )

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
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

except Exception as error:
    st.warning(f"Błąd wykresu BTC: {error}")


# ==========================================
# ANALIZA MODELU
# ==========================================

st.divider()
st.header("Analiza QUANT EXTREME AI")

selected_symbol = st.selectbox(
    "Wybierz rynek do analizy",
    SYMBOLS,
)

horizon = st.selectbox(
    "Horyzont zwrotu",
    [5, 10, 15],
    index=0,
)

quantile = st.select_slider(
    "Próg EVT",
    options=[0.90, 0.95, 0.975, 0.99],
    value=0.95,
)

try:
    analysis_df = fetch_klines(
        selected_symbol,
        interval="1m",
        limit=720,
    )

    if analysis_df is None or len(analysis_df) < 250:
        st.warning("Za mało danych do analizy modelu.")

    else:
        closed_df = (
            analysis_df.iloc[:-1]
            .copy()
            .reset_index(drop=True)
        )

        returns = build_horizon_returns(
            closed_df,
            horizon,
        )

        model = fit_evt_tails(
            returns,
            quantile=quantile,
        )

        signal = generate_hybrid_signal(
            closed_df,
            model,
        )

        latest_price = float(
            closed_df["close"].iloc[-1]
        )

        st.subheader(
            f"Sygnał: {selected_symbol}"
        )

        signal_name = signal.get("signal", "WAIT")

        if signal_name == "LONG":
            st.success("LONG")

        elif signal_name == "SHORT":
            st.error("SHORT")

        else:
            st.warning("WAIT — brak potwierdzenia")

        st.write(
            "Powód:",
            signal.get("reason", "Brak informacji"),
        )

        st.metric(
            "Ostatnia cena",
            f"{latest_price:,.8f}",
        )

        if "rsi" in signal:
            st.metric(
                "RSI",
                f"{float(signal['rsi']):.2f}",
            )

        left, right = st.columns(2)

        with left:
            st.markdown("**Ogon wzrostowy**")
            st.write(
                f"Próg: "
                f"{model['upper_threshold'] * 100:.4f}%"
            )
            st.json(model["upper_gpd"])

        with right:
            st.markdown("**Ogon spadkowy**")
            st.write(
                f"Próg: "
                f"{-model['lower_loss_threshold'] * 100:.4f}%"
            )
            st.json(model["lower_gpd"])

        st.write(
            "Liczba obserwacji:",
            model["sample_size"],
        )

        st.write(
            f"Ostatni zwrot {horizon} min: "
            f"{returns.iloc[-1] * 100:+.4f}%"
        )

except Exception as error:
    st.error(f"Błąd analizy modelu: {error}")


# ==========================================
# STATUS SYSTEMU
# ==========================================

st.divider()
st.header("Status systemu")

st.write(
    "Ostatni zapis portfela:",
    state.get("updated_at", "Brak informacji"),
)

st.write(
    "Ostatnia analiza świec:",
    state.get("last_processed", {}),
)

st.success(
    "Dashboard korzysta ze wspólnego paper_state.json "
    "z repozytorium GitHub."
)

st.warning(
    "To środowisko PAPER/RESEARCH. "
    "Nie wysyła prawdziwych zleceń. "
    "Wyniki symulacji nie gwarantują zysków."
)



