"""Send synthetic ECG batches to the ECG FastAPI backend.

Usage (PowerShell):
  $env:API_URL="https://YOUR-API.onrender.com"
  $env:ECG_DEVICE_API_KEY="the-same-secret-configured-on-Render"
  $env:ECG_DEVICE_CODE="esp32-ecg-01"
  python esp32_simulator.py

This creates synthetic test data only; it is not real patient ECG data.
"""
import os
import time
from datetime import datetime, timezone

import numpy as np
import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DEVICE_KEY = os.getenv("ECG_DEVICE_API_KEY", "")
DEVICE_CODE = os.getenv("ECG_DEVICE_CODE", "esp32-ecg-01")
FS = int(os.getenv("ECG_SAMPLING_RATE", "360"))
BATCH_SECONDS = int(os.getenv("ECG_BATCH_SECONDS", "10"))
BATCH_SAMPLES = FS * BATCH_SECONDS


def synthetic_ecg(seconds: int, fs: int) -> np.ndarray:
    """Create a visually plausible ECG-like test trace using Gaussian waves."""
    t = np.arange(seconds * fs, dtype=np.float32) / fs
    signal = 0.025 * np.sin(2 * np.pi * 0.33 * t)
    rr = 60.0 / 72.0
    beat_times = np.arange(0.6, seconds, rr)
    for beat in beat_times:
        signal += 0.10 * np.exp(-0.5 * ((t - (beat - 0.18)) / 0.035) ** 2)  # P
        signal += -0.12 * np.exp(-0.5 * ((t - (beat - 0.025)) / 0.010) ** 2)  # Q
        signal += 1.00 * np.exp(-0.5 * ((t - beat) / 0.012) ** 2)  # R
        signal += -0.25 * np.exp(-0.5 * ((t - (beat + 0.025)) / 0.012) ** 2)  # S
        signal += 0.28 * np.exp(-0.5 * ((t - (beat + 0.25)) / 0.070) ** 2)  # T
    signal += np.random.default_rng().normal(0, 0.008, size=signal.shape)
    return signal.astype(np.float32)


def main() -> None:
    if not DEVICE_KEY:
        raise SystemExit("Set ECG_DEVICE_API_KEY before running the simulator.")
    if FS < 50 or FS > 1000 or BATCH_SAMPLES < 360 or BATCH_SAMPLES > 18000:
        raise SystemExit("Sampling rate or batch size is outside the backend limits.")

    url = f"{API_URL}/devices/ecg/ingest"
    print(f"Sending synthetic ECG to {url}")
    print(f"Device: {DEVICE_CODE} | Sampling: {FS} Hz | Batch: {BATCH_SECONDS}s")
    print("Press Ctrl+C to stop. These are simulated signals, not clinical measurements.")

    while True:
        signal = synthetic_ecg(BATCH_SECONDS, FS)
        payload = {
            "device_code": DEVICE_CODE,
            "sampling_rate": FS,
            "samples": signal.round(5).tolist(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "lead_name": "Synthetic AD8232 test",
        }
        try:
            response = requests.post(
                url,
                json=payload,
                headers={"X-Device-Key": DEVICE_KEY},
                timeout=45,
            )
            response.raise_for_status()
            print("Saved:", response.json())
        except requests.RequestException as exc:
            detail = getattr(getattr(exc, "response", None), "text", "") or str(exc)
            print("Upload failed:", detail)
            time.sleep(5)
        else:
            time.sleep(1)


if __name__ == "__main__":
    main()
