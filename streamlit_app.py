"""
ECG Heartbeat Dashboard (Streamlit) - reads live data from the Flask API.

Set the Flask server address in Streamlit Cloud:
  App -> Settings -> Secrets:
      API_BASE = "https://your-flask-server.onrender.com"
For local testing it falls back to http://localhost:5000
"""
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="ECG Heartbeat Dashboard", page_icon="❤️", layout="wide")

API_BASE = st.secrets.get("API_BASE", "http://localhost:5000").rstrip("/")
LOW, HIGH = 60, 100  # same limits as the ESP32 sketch


@st.cache_data(ttl=2)
def fetch(limit: int, device_id: str | None):
    params = {"limit": limit}
    if device_id:
        params["device_id"] = device_id
    r = requests.get(f"{API_BASE}/api/ecg", params=params, timeout=8)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if not df.empty:
        df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("Asia/Kuala_Lumpur")
        df = df.sort_values("time")
    return df


st.title("❤️ ECG Heartbeat Dashboard")

with st.sidebar:
    st.header("Settings")
    device = st.text_input("Device ID (blank = all)", value="esp32-ecg-01").strip() or None
    limit = st.slider("Readings to show", 20, 1000, 200, step=20)
    refresh = st.slider("Auto-refresh (seconds)", 2, 30, 3)
    st.caption(f"API: {API_BASE}")


@st.fragment(run_every=refresh)
def live():
    try:
        df = fetch(limit, device)
    except Exception as e:
        st.error(f"Cannot reach the Flask server: {e}")
        return
    if df.empty:
        st.info("No data yet. Check that the ESP32 is powered, on WiFi and showing HTTP 201 in Serial Monitor.")
        return

    last = df.iloc[-1]
    valid = df[(df["leads_off"] == 0) & (df["bpm"] > 0)]

    c1, c2, c3, c4 = st.columns(4)
    if last["leads_off"]:
        c1.metric("Current BPM", "--")
        c2.metric("Status", "Leads OFF")
    else:
        c1.metric("Current BPM", int(last["bpm"]) if last["bpm"] > 0 else "--")
        c2.metric("Status", last["category"])
    c3.metric("Average BPM", f"{valid['bpm'].mean():.0f}" if not valid.empty else "--")
    c4.metric("Last update", last["time"].strftime("%H:%M:%S"))

    if last["category"] in ("LOW", "HIGH") and not last["leads_off"]:
        st.warning(f"⚠️ Heart rate is {last['category']} ({int(last['bpm'])} BPM)")

    if not valid.empty:
        st.subheader("BPM over time")
        chart = valid.set_index("time")[["bpm"]].assign(low=LOW, high=HIGH)
        st.line_chart(chart)

    with st.expander("Raw data"):
        st.dataframe(df.sort_values("time", ascending=False)[
            ["time", "device_id", "bpm", "category", "leads_off"]], use_container_width=True)


live()
