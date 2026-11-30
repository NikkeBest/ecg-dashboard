# ESP32 ECG integration (hardware-free test)

This branch adds the first backend integration for an ESP32 ECG device and a
software simulator that can test it before the physical ESP32 and AD8232 module
are available.

## Data flow

1. An administrator provisions a device for an approved patient.
2. The API returns a device token once. The database stores only its SHA-256 hash
   in the existing `devices.device_code` column.
3. The device (or simulator) posts sample batches to `POST /device/recordings`
   using the `X-Device-Token` header.
4. The backend validates the device and patient, creates a row in the existing
   `recordings` table, and saves a compressed NPZ waveform using the existing
   waveform-file workflow.
5. The patient can access the recording through the existing recordings API and
   dashboard workflow.

No new database table or Supabase API key is required. The existing
`DATABASE_URL` connection is used.

## Provision a test device

1. Sign in as an administrator and obtain an access token.
2. Open the FastAPI Swagger page at `/docs`.
3. Authorize with the administrator bearer token.
4. Call `POST /admin/patients/{patient_id}/devices` with the approved patient's
   ID and a `device_name` query parameter (for example, `ECG Simulator`).
5. Copy the returned `device_token` immediately and keep it private. It cannot
   be retrieved again. Provision a new device if it is lost.

## Run the simulator

Install the project's Python requirements, then run:

```bash
python scripts/ecg_device_simulator.py \
  --api-url https://YOUR-FASTAPI-SERVICE \
  --device-token YOUR_DEVICE_TOKEN \
  --duration 10
```

For local backend testing, use `http://127.0.0.1:8000` as the API URL.

The simulator generates a synthetic P-QRS-T-like waveform at 360 Hz by default
and uploads it as one recording. It does not use or represent a real person's
ECG.

## API contract

`POST /device/recordings`

Header:

```
X-Device-Token: <provisioned device token>
```

JSON body:

```json
{
  "samples": [0.01, 0.02, 0.03],
  "sampling_rate": 360,
  "started_at": "2026-01-01T12:00:00+00:00",
  "lead_name": "Lead II"
}
```

The API accepts 2–36,000 finite samples per request and sampling rates from
50–1,000 Hz. At 360 Hz, one request can contain up to 100 seconds of samples.
For longer recordings, a future implementation should add a start/chunk/finalize
session protocol rather than creating a separate recording for every chunk.

## Important deployment note

The current waveform implementation writes NPZ files to the backend's local
`backend/ecg_waveforms/` directory. On hosting platforms with ephemeral
filesystems, recordings can disappear after a restart or redeploy unless a
persistent disk is configured. This integration intentionally reuses the
existing storage design; persistent waveform storage should be addressed before
relying on long-term production recordings.

This is a software prototype, not a medical device. Synthetic simulator output
must never be interpreted as a clinical measurement.
