"""
ECG Heartbeat Dashboard (Streamlit) with role-based login.
  admin   : sees every patient + user list
  doctor  : sees every patient's data
  patient : sees only their own device

Secrets (Streamlit Cloud -> Settings -> Secrets): API_BASE and [users."email"] sections
(see streamlit_secrets_DO_NOT_COMMIT.toml). Passwords are stored only as salted hashes.
"""
import hashlib, hmac, time
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="ECG Heartbeat Dashboard", page_icon="❤️", layout="wide")

API_BASE = st.secrets.get("API_BASE", "http://localhost:5000").rstrip("/")
LOW, HIGH = 60, 100
ITER = 200_000
MAX_TRIES, LOCK_SEC = 5, 60


# ---------------- auth ----------------
def load_users() -> dict:
    return {k.lower(): dict(v) for k, v in st.secrets.get("users", {}).items()}


def verify(email: str, password: str):
    u = load_users().get(email.strip().lower())
    salt = bytes.fromhex(u["salt"]) if u else b"\x00" * 16      # same work even if user is unknown
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITER).hex()
    if u and hmac.compare_digest(h, u["hash"]):
        return {"email": email.strip().lower(), **{k: u[k] for k in ("name", "role", "device_id")}}
    return None


def login_screen():
    st.title("❤️ ECG Heartbeat Dashboard")
    st.caption("Please sign in")
    tries = st.session_state.get("tries", 0)
    locked = st.session_state.get("locked_until", 0)
    if time.time() < locked:
        st.error(f"Too many attempts. Try again in {int(locked - time.time())}s.")
        return
    with st.form("login"):
        email = st.text_input("Email")
        pw = st.text_input("Password", type="password")
        ok = st.form_submit_button("Sign in")
    if ok:
        user = verify(email, pw)
        if user:
            st.session_state.user = user
            st.session_state.tries = 0
            st.rerun()
        st.session_state.tries = tries + 1
        if st.session_state.tries >= MAX_TRIES:
            st.session_state.locked_until = time.time() + LOCK_SEC
            st.session_state.tries = 0
        st.error("Wrong email or password")


user = st.session_state.get("user")
if not user:
    login_screen()
    st.stop()

# ---------------- data ----------------
@st.cache_data(ttl=2)
def fetch(limit: int, device_id: str):
    r = requests.get(f"{API_BASE}/api/ecg", params={"limit": limit, "device_id": device_id}, timeout=8)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if not df.empty:
        df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("Asia/Kuala_Lumpur")
        df = df.sort_values("time")
    return df


# ---------------- sidebar ----------------
all_users = load_users()
patients = {e: u for e, u in all_users.items() if u["role"] == "patient"}

with st.sidebar:
    st.write(f"👤 **{user['name']}**  \n`{user['role']}`")
    if st.button("Sign out"):
        st.session_state.clear()
        st.rerun()
    st.divider()

    device = None
    if user["role"] == "patient":
        device = user["device_id"] or None
    else:  # doctor / admin choose a patient
        choice = st.selectbox("Patient", list(patients), format_func=lambda e: patients[e]["name"])
        device = patients[choice]["device_id"] or None
    limit = st.slider("Readings to show", 20, 1000, 200, step=20)
    refresh = st.slider("Auto-refresh (seconds)", 2, 30, 3)

st.title("❤️ ECG Heartbeat Dashboard")


@st.fragment(run_every=refresh)
def live(device_id):
    if not device_id:
        st.info("No ECG device is assigned to this patient yet.")
        return
    try:
        df = fetch(limit, device_id)
    except Exception as e:
        st.error(f"Cannot reach the Flask server: {e}")
        return
    if df.empty:
        st.info("No data yet. Check the ESP32 is powered, on WiFi and shows HTTP 201 in Serial Monitor.")
        return

    last = df.iloc[-1]
    valid = df[(df["leads_off"] == 0) & (df["bpm"] > 0)]
    c1, c2, c3, c4 = st.columns(4)
    if last["leads_off"]:
        c1.metric("Current BPM", "--"); c2.metric("Status", "Leads OFF")
    else:
        c1.metric("Current BPM", int(last["bpm"]) if last["bpm"] > 0 else "--")
        c2.metric("Status", last["category"])
    c3.metric("Average BPM", f"{valid['bpm'].mean():.0f}" if not valid.empty else "--")
    c4.metric("Last update", last["time"].strftime("%H:%M:%S"))

    if last["category"] in ("LOW", "HIGH") and not last["leads_off"]:
        st.warning(f"⚠️ Heart rate is {last['category']} ({int(last['bpm'])} BPM)")
    if not valid.empty:
        st.subheader("BPM over time")
        st.line_chart(valid.set_index("time")[["bpm"]].assign(low=LOW, high=HIGH))
    with st.expander("Raw data"):
        st.dataframe(df.sort_values("time", ascending=False)[
            ["time", "device_id", "bpm", "category", "leads_off"]], use_container_width=True)


if user["role"] == "admin":
    tab1, tab2 = st.tabs(["Live monitor", "Users (admin)"])
    with tab1:
        live(device)
    with tab2:
        st.dataframe(pd.DataFrame(
            [{"email": e, "name": u["name"], "role": u["role"], "device_id": u["device_id"]}
             for e, u in all_users.items()]), use_container_width=True, hide_index=True)
        st.caption("Add/remove users by editing the Secrets in Streamlit Cloud (use make_hash.py for passwords).")
else:
    live(device)
