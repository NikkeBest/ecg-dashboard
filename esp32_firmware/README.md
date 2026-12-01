# ESP32 ECG firmware

This folder contains the first hardware prototype for sending AD8232 ECG samples to the ECG Monitoring System.

## Hardware assumed

- ESP32 Dev Module
- AD8232 ECG sensor module
- ECG electrodes and leads

Example wiring (verify the pinout of your exact board/module before connecting):

| AD8232 | ESP32 |
|---|---|
| 3.3V | 3V3 |
| GND | GND |
| OUTPUT | GPIO 34 |
| LO+ | GPIO 32 |
| LO- | GPIO 33 |

Use a battery-powered, isolated prototype. Do not connect a person to a mains-powered or otherwise non-isolated setup. This is a student prototype, not a medical device.

## Arduino IDE setup

1. Install the ESP32 board support package.
2. Install the **ArduinoJson 6.x** library.
3. Open `esp32_ecg.ino`.
4. Copy `config.example.h` to `config.h`.
5. Enter Wi-Fi details, the backend URL, and the device token in `config.h`.
6. Select the correct ESP32 board and port, then upload.
7. Open Serial Monitor at 115200 baud.

Do not commit `config.h`. It contains credentials and a device token.

## Register and assign the device

An administrator must create a device for an approved patient using the backend Swagger page:

`POST /admin/patients/{patient_id}/devices?device_name=ESP32-ECG-01`

Use the admin bearer token in Swagger's Authorize control. Copy the returned `device_token` directly into the local `config.h`. The token is displayed only once. The ESP32 does not need a patient ID or database device ID: the backend maps its token to the registered device and patient.

## Data flow

ESP32 -> `POST /device/recordings` -> FastAPI validates the device token -> device is mapped to its patient -> waveform is stored -> the patient's dashboard can load the saved ECG and run the CNN prediction.

The firmware sends 10-second batches at 360 Hz (3,600 samples per request). Each batch is currently saved as a separate recording. The existing API accepts up to 36,000 samples per request. A future session/chunk protocol is needed if you want multiple batches grouped into one continuous recording.

## Important limitations

- The sketch currently sends raw ADC readings. Confirm the sensor output, signal polarity, electrode placement, and signal quality before interpreting the waveform.
- The prototype does not buffer failed uploads for later retry.
- Do not use this system for diagnosis or clinical decisions. Validate acquisition and model performance with properly labelled ECG data and qualified supervision.
