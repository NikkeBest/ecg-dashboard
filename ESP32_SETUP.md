# ESP32 + AD8232 integration setup

This integration adds a device batch endpoint and a no-hardware simulator to the existing ECG application.

## 1. Configure the FastAPI service on Render

Add these environment variables to the **FastAPI backend** service:

- `ECG_DEVICE_API_KEY`: a long random secret. Keep it private and use the same value in the simulator/ESP32.
- `SUPABASE_URL`: your Supabase project URL, e.g. `https://YOUR_PROJECT.supabase.co`.
- `SUPABASE_SERVICE_ROLE_KEY`: Supabase service-role key. Store only in Render backend environment variables. Never put it in Streamlit secrets, firmware, or GitHub.
- `SUPABASE_ECG_BUCKET`: `ecg-waveforms` (or the exact bucket name you create).

Create a **private** Supabase Storage bucket named `ecg-waveforms`. The backend uses its service-role key to upload and download objects. Do not expose the service-role key to the browser or ESP32.

The backend's existing `Base.metadata.create_all` startup creates the existing `devices` table if it does not exist. The device records use the existing `Device` model.

## 2. Register a device

1. Deploy the updated FastAPI and Streamlit code.
2. Log in to Streamlit as an administrator.
3. Open **ESP32 ECG device registration**.
4. Select an approved patient and register a unique device code, for example `esp32-ecg-01`.
5. Use that exact code in the simulator or ESP32 firmware.

## 3. Test without hardware

Install the Python dependencies (the repository already includes `requests`):

```bash
pip install requests numpy
```

PowerShell example:

```powershell
$env:API_URL="https://YOUR-FASTAPI-SERVICE.onrender.com"
$env:ECG_DEVICE_API_KEY="YOUR_LONG_DEVICE_SECRET"
$env:ECG_DEVICE_CODE="esp32-ecg-01"
python esp32_simulator.py
```

The simulator sends 10-second synthetic ECG-shaped batches. It creates test recordings for the registered patient. These are synthetic values, not real ECG measurements and should not be used for medical interpretation.

## 4. View test batches

Log in as the patient who owns the device. Open **ESP32 live ECG monitoring**, choose a received batch, and select **Load ECG waveform**.

The dashboard shows the stored waveform. You can also run the optional experimental CNN classification on a selected batch. This uses the existing R-peak detector and 187-sample preprocessing, but AD8232 signal quality and CNN performance on hardware have not been validated. Simulator classifications are only a software smoke test, not meaningful ECG predictions.

## 5. ESP32 firmware

Firmware starter: `esp32/esp32_ecg.ino`.

- Install the ArduinoJson library.
- Set Wi-Fi SSID/password, backend URL, device code and device API key locally.
- Add the trusted root CA certificate for the HTTPS service in `ROOT_CA`. The firmware intentionally validates TLS; do not disable certificate verification for real patient data.
- Upload and verify the sampling and lead-off wiring when the hardware is available.

The current firmware sends 10-second batches at 360 Hz. It sends raw ADC readings. Hardware testing is still required to verify the actual sampling interval, signal quality, electrode placement, and the correct preprocessing before CNN inference.

## Important limitations

- Device authentication currently uses one shared device API key plus a registered device code. For a deployed multi-device product, use a unique key per device and add key rotation/revocation.
- The API stores each received batch as a separate recording. A later enhancement can combine batches into a continuous session.
- Supabase Storage is recommended for Render deployments because the local filesystem may be ephemeral. If Supabase Storage environment variables are not configured, the backend falls back to local development storage.
- The CNN was trained on MIT-BIH beat windows. Synthetic simulator signals and unvalidated AD8232 samples must not be treated as model-validated clinical inputs.
- This project is a research/student prototype, not a medical device or diagnostic service.
