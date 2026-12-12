import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from quant_engine import fetch_klines, build_horizon_returns, fit_evt_tails, generate_hybrid_signal, calculate_indicators
from telegram_alert import send_telegram_message

st.set_page_config(page_title="QUANT EXTREME AI", page_icon="₿", layout="wide")
st_autorefresh(interval=10000, key="btc_refresh")
st.caption(
    "🕒 CZAS: " +
    datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M:%S")
)
if "cash" not in st.session_state:
    st.session_state.cash = 100.0
if "pnl" not in st.session_state:
    st.session_state.pnl = 0.0

st.title("₿ QUANT EXTREME AI")
st.caption("BTC/USDT • PAPER RESEARCH MODE • No real orders")

with st.sidebar:
    st.header("Ustawienia")
    st.metric("Kapitał wirtualny", f"{st.session_state.cash:,.2f} €")
    st.caption("Kapitał testowy — nie są to prawdziwe środki.")
    risk_pct = st.number_input(
        "Ryzyko na transakcję (%)",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1
    )

    leverage = 1.0
    risk_amount = st.session_state.cash * risk_pct / 100

    st.metric("Ryzyko na transakcję", f"{risk_amount:.2f} €")
    st.metric("Dźwignia", "1x")
    horizon = st.selectbox("Horyzont zwrotu", [5, 10, 15], index=0)
    quantile = st.select_slider("Próg EVT", options=[0.90, 0.95, 0.975, 0.99], value=0.95)
    refresh = st.button("Pobierz najnowsze dane", type="primary")

if "data" not in st.session_state or refresh:
    with st.spinner("Pobieram publiczne dane BTC/USDT…"):
        try:
            st.session_state.data = fetch_klines("BTCUSDT", "1m", 1000)
            st.session_state.error = None
        except Exception as e:
            st.session_state.error = str(e)

if st.session_state.get("error"):
    st.error("Nie udało się pobrać danych: " + st.session_state.error)
    st.info("Sprawdź połączenie internetowe i spróbuj ponownie.")
    st.stop()

df = st.session_state.data.copy()
price = float(df["close"].iloc[-1])
returns = build_horizon_returns(df, horizon)
model = fit_evt_tails(returns, quantile=quantile)
hybrid = generate_hybrid_signal(df, model)

st.subheader("QUANT EXTREME AI – HYBRID SIGNAL")

signal = hybrid["signal"]

if "last_notified_signal" not in st.session_state:
    st.session_state.last_notified_signal = None


if signal in ["LONG", "SHORT"] and signal != st.session_state.last_notified_signal:
    message = (
        "🚨 QUANT EXTREME AI\n\n"
        f"SYGNAŁ: {signal}\n"
        f"BTC/USDT: ${price:,.2f}\n"
        f"RSI: {hybrid.get('rsi', 0):.2f}\n"
        f"Powód: {hybrid['reason']}\n"
        "Tryb: PAPER TRADING"
    )

    if send_telegram_message(message):
        st.session_state.last_notified_signal = signal

elif signal == "WAIT":
    st.session_state.last_notified_signal = "WAIT"

if signal == "LONG":
    st.success("SYGNAŁ LONG")
elif signal == "SHORT":
    st.error("SYGNAŁ SHORT")
else:
    st.warning("WAIT – BRAK POTWIERDZENIA")

st.write("Powód:", hybrid["reason"])

if "price" in hybrid:
    st.metric("Cena sygnału", f"${hybrid['price']:,.2f}")

if "rsi" in hybrid:
    st.metric("RSI", f"{hybrid['rsi']:.2f}")

st.caption("Tryb badawczy – bez prawdziwych zleceń.")
c1, c2, c3 = st.columns(3)
c1.metric("BTC/USDT – ostatnia cena", f"${price:,.2f}")
c2.metric("Kapitał paper", f"{st.session_state.cash:,.2f} €")
c3.metric("Wynik paper", f"{st.session_state.pnl:+,.2f} €")

st.subheader("Wykres BTC – świece 1 min")

# Przygotowanie danych
chart_df = df.copy()

chart_df["open_time"] = pd.to_datetime(
    chart_df["open_time"], utc=True, errors="coerce"
)

for col in ["open", "high", "low", "close"]:
    chart_df[col] = pd.to_numeric(
        chart_df[col], errors="coerce"
    )

chart_df = (
    chart_df.dropna(subset=[
        "open_time", "open", "high", "low", "close"
    ])
    .sort_values("open_time")
    .drop_duplicates(subset=["open_time"])
    .reset_index(drop=True)
)

if len(chart_df) < 2:
    st.error("Za mało danych do narysowania wykresu.")
else:
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=chart_df["open_time"],
        open=chart_df["open"],
        high=chart_df["high"],
        low=chart_df["low"],
        close=chart_df["close"],
        name="BTC/USDT"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=500,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Czas",
        yaxis_title="Cena (USDT)",
        xaxis_rangeslider_visible=False,
        showlegend=False
    )

    fig.update_xaxes(
        type="date",
        showgrid=True
    )

    fig.update_yaxes(
        autorange=True,
        fixedrange=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": True, "scrollZoom": True}
    )

    st.caption(
        f"Liczba świec: {len(chart_df)} | "
        f"Od: {chart_df['open_time'].iloc[0]} | "
        f"Do: {chart_df['open_time'].iloc[-1]}"
    )



st.subheader("Silnik ekstremów EVT / GPD")
left, right = st.columns(2)
with left:
    st.markdown("**Ogon wzrostowy**")
    st.write(f"Próg: {model['upper_threshold']*100:.4f}%")
    st.json(model["upper_gpd"])
with right:
    st.markdown("**Ogon spadkowy**")
    st.write(f"Próg: {-model['lower_loss_threshold']*100:.4f}%")
    st.json(model["lower_gpd"])

st.subheader("Diagnostyka")
st.write(f"Liczba obserwacji: {model['sample_size']}")
st.write(f"Ostatni zwrot {horizon} min: {returns.iloc[-1]*100:+.4f}%")
st.write(f"Próg kwantylowy: {quantile:.1%}")
st.warning(
    "To jest dashboard badawczy, nie gotowy system transakcyjny. "
    "Dopasowanie EVT nie oznacza samo w sobie przewagi ani prawdopodobieństwa zysku. "
    "Brak sygnałów LONG/SHORT i brak składania zleceń."
)
st.caption("Ostatnia aktualizacja: " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
# =====================================
# PAPER TRADING ENGINE
# =====================================

if "paper_position" not in st.session_state:
    st.session_state.paper_position = None
if "paper_history" not in st.session_state:
    st.session_state.paper_history = []


paper_signal = generate_hybrid_signal(df, model)
paper_price = float(df["close"].iloc[-1])

paper_atr = float(
    calculate_indicators(df)["atr"].iloc[-1]
)

leverage = 1.0
risk_amount = st.session_state.cash * (risk_pct / 100)

st.divider()
st.header("PAPER TRADING ENGINE")

st.metric("Ryzyko na transakcję", f"{risk_amount:.2f} €")
st.metric("Dźwignia", "1x")

position = st.session_state.paper_position

# AUTOMATYCZNE SPRAWDZANIE STOP LOSS / TAKE PROFIT

if position is not None:

    direction = position["direction"]

    hit_sl = (
        paper_price <= position["stop"]
        if direction == "LONG"
        else paper_price >= position["stop"]
    )

    hit_tp = (
        paper_price >= position["target"]
        if direction == "LONG"
        else paper_price <= position["target"]
    )

    if hit_sl or hit_tp:

        exit_price = paper_price

        sign = 1 if direction == "LONG" else -1

        pnl = (
            position["notional"]
            * sign
            * (exit_price - position["entry"])
            / position["entry"]
        )

        st.session_state.cash += pnl
        st.session_state.pnl += pnl

        st.session_state.paper_history.append({
            "Kierunek": direction,
            "Wejście": position["entry"],
            "Wyjście": exit_price,
            "Wynik EUR": round(pnl, 2),
            "Powód": "TAKE PROFIT" if hit_tp else "STOP LOSS"
        })

        st.session_state.paper_position = None

        st.warning("Pozycja zamknięta automatycznie.")
        st.rerun()

# OTWIERANIE POZYCJI

st.write("Sygnał modelu:", paper_signal["signal"])

if st.session_state.paper_position is None:

    if paper_signal["signal"] in ["LONG", "SHORT"]:

        if st.button("OTWÓRZ POZYCJĘ PAPER", type="primary"):

            if paper_atr > 0 and risk_amount > 0:

                stop_distance = max(
                    paper_atr,
                    paper_price * 0.001
                )

                stop_pct = stop_distance / paper_price

                notional = min(
                    st.session_state.cash * leverage,
                    risk_amount / stop_pct
                )

                direction = paper_signal["signal"]

                sign = 1 if direction == "LONG" else -1

                st.session_state.paper_position = {
                    "direction": direction,
                    "entry": paper_price,
                    "stop": paper_price - sign * stop_distance,
                    "target": paper_price + sign * stop_distance * 2,
                    "notional": notional
                }

                st.rerun()

    else:
        st.info("WAIT — brak potwierdzonego wejścia.")

# AKTUALNA POZYCJA

position = st.session_state.paper_position

if position is not None:

    st.subheader("Aktywna pozycja")

    st.write("Kierunek:", position["direction"])
    st.write("Cena wejścia:", position["entry"])
    st.write("Stop Loss:", position["stop"])
    st.write("Take Profit:", position["target"])
    st.write("Wartość pozycji:", f"{position['notional']:.2f} €")

    sign = 1 if position["direction"] == "LONG" else -1

    unrealized = (
        position["notional"]
        * sign
        * (paper_price - position["entry"])
        / position["entry"]
    )

    st.metric("Wynik otwartej pozycji", f"{unrealized:+.2f} €")

    if st.button("ZAMKNIJ POZYCJĘ PAPER"):

        pnl = unrealized

        st.session_state.cash += pnl
        st.session_state.pnl += pnl

        st.session_state.paper_history.append({
            "Kierunek": position["direction"],
            "Wejście": position["entry"],
            "Wyjście": paper_price,
            "Wynik EUR": round(pnl, 2),
            "Powód": "MANUAL"
        })

        st.session_state.paper_position = None
        st.rerun()

# HISTORIA

st.subheader("Historia transakcji")

st.metric(
    "Kapitał wirtualny",
    f"{st.session_state.cash:.2f} €"
)

st.metric(
    "Łączny wynik",
    f"{st.session_state.pnl:+.2f} €"
)

if st.session_state.paper_history:
    st.dataframe(
        pd.DataFrame(st.session_state.paper_history),
        use_container_width=True
    ) 
else:
    st.info("Brak zakończonych transakcji.")
