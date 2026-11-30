#!/usr/bin/env python3
"""Send synthetic ECG samples to the ECG dashboard device-ingestion API.

This is a software integration simulator, not a medical device or a source of
real patient measurements. It requires a device token provisioned by an admin.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np
import requests


def synthetic_ecg(duration: float, sampling_rate: int, heart_rate: float) -> np.ndarray:
    """Create a simple synthetic P-QRS-T waveform with baseline drift and noise."""
    count = int(duration * sampling_rate)
    t = np.arange(count, dtype=np.float32) / sampling_rate
    beat_period = 60.0 / heart_rate
    phase = np.mod(t, beat_period) / beat_period

    def pulse(center: float, width: float, amplitude: float) -> np.ndarray:
        distance = np.minimum(np.abs(phase - center), 1.0 - np.abs(phase - center))
        return amplitude * np.exp(-0.5 * (distance / width) ** 2)

    signal = (
        pulse(0.18, 0.035, 0.12)       # P wave
        - pulse(0.385, 0.012, 0.15)    # Q wave
        + pulse(0.405, 0.010, 1.00)    # R wave
        - pulse(0.425, 0.014, 0.25)    # S wave
        + pulse(0.68, 0.070, 0.30)     # T wave
    )
    signal += 0.025 * np.sin(2 * math.pi * 0.33 * t)
    signal += np.random.default_rng(42).normal(0.0, 0.008, count)
    return signal.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", required=True, help="FastAPI base URL, e.g. https://your-api.onrender.com")
    parser.add_argument("--device-token", required=True, help="One-time-provisioned device token")
    parser.add_argument("--duration", type=float, default=10.0, help="Synthetic recording duration in seconds")
    parser.add_argument("--sampling-rate", type=int, default=360, help="Samples per second (default: 360)")
    parser.add_argument("--heart-rate", type=float, default=72.0, help="Synthetic heart rate in BPM")
    parser.add_argument("--lead-name", default="Simulator Lead II")
    args = parser.parse_args()

    if not 1 <= args.duration <= 100 or not 50 <= args.sampling_rate <= 1000:
        parser.error("duration must be 1–100 seconds and sampling rate 50–1000 Hz")
    if not 30 <= args.heart_rate <= 220:
        parser.error("heart-rate must be between 30 and 220 BPM")

    samples = synthetic_ecg(args.duration, args.sampling_rate, args.heart_rate)
    payload = {
        "samples": samples.tolist(),
        "sampling_rate": args.sampling_rate,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "lead_name": args.lead_name,
    }
    url = args.api_url.rstrip("/") + "/device/recordings"
    try:
        response = requests.post(
            url,
            json=payload,
            headers={"X-Device-Token": args.device_token},
            timeout=60,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Upload failed: {exc}", file=sys.stderr)
        if getattr(exc, "response", None) is not None:
            print(exc.response.text, file=sys.stderr)
        return 1

    result = response.json()
    print("Synthetic ECG upload successful.")
    print(f"Recording ID: {result['recording_id']}")
    print(f"Samples: {result['sample_count']} at {result['sampling_rate']} Hz")
    print("Reminder: this is simulated data, not a real ECG measurement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
