"""
ECG backend (Flask + SQLite)
  POST /api/ecg          <- ESP32 sends JSON readings (needs x-api-key)
  GET  /api/ecg          -> latest readings   (?limit=100&device_id=esp32-ecg-01)
  GET  /api/ecg/latest   -> newest single reading
Run:  pip install -r requirements.txt && python app.py
"""
import os, sqlite3, time
from flask import Flask, request, jsonify, g

DB_PATH = os.environ.get("ECG_DB", "ecg.db")
API_KEY = os.environ.get("ECG_API_KEY", "change-me")   # must match API_KEY in the .ino

app = Flask(__name__)


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn:
        conn.close()


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ecg_readings (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT    NOT NULL,
                bpm       INTEGER NOT NULL,
                category  TEXT    NOT NULL,
                leads_off INTEGER NOT NULL,
                uptime_ms INTEGER,
                ts        REAL    NOT NULL
            )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON ecg_readings(ts)")


@app.post("/api/ecg")
def add_reading():
    if request.headers.get("x-api-key") != API_KEY:
        return jsonify(error="unauthorized"), 401
    d = request.get_json(silent=True) or {}
    try:
        row = (str(d["device_id"])[:50], int(d["bpm"]), str(d["category"])[:10],
               1 if d.get("leads_off") else 0, int(d.get("uptime_ms", 0)), time.time())
    except (KeyError, ValueError, TypeError):
        return jsonify(error="bad payload"), 400
    db().execute("INSERT INTO ecg_readings(device_id,bpm,category,leads_off,uptime_ms,ts) "
                 "VALUES (?,?,?,?,?,?)", row)
    db().commit()
    return jsonify(ok=True), 201


@app.get("/api/ecg")
def list_readings():
    limit = min(int(request.args.get("limit", 100)), 1000)
    dev = request.args.get("device_id")
    q, args = "SELECT * FROM ecg_readings", []
    if dev:
        q += " WHERE device_id=?"; args.append(dev)
    q += " ORDER BY ts DESC LIMIT ?"; args.append(limit)
    return jsonify([dict(r) for r in db().execute(q, args)])


@app.get("/api/ecg/latest")
def latest():
    r = db().execute("SELECT * FROM ecg_readings ORDER BY ts DESC LIMIT 1").fetchone()
    return jsonify(dict(r) if r else {})


init_db()
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
