#pragma once

// Copy this file to config.h and fill in your own values.
// Do not commit config.h: it contains Wi-Fi credentials and the device token.

#define WIFI_SSID       "YOUR_WIFI_NAME"
#define WIFI_PASSWORD   "YOUR_WIFI_PASSWORD"

// FastAPI backend URL only; no trailing slash.
// Use the Render backend URL currently configured for your ECG dashboard.
#define API_BASE_URL    "https://ecg-dashboard-2lkd.onrender.com"
#define DEVICE_RECORDINGS_PATH "/device/recordings"

// One-time token returned by POST /admin/patients/{patient_id}/devices.
// The raw token is shown only once. Never put it in a public repository.
#define DEVICE_TOKEN    "PASTE_YOUR_DEVICE_TOKEN_HERE"

// Example ESP32 Dev Module pins. Confirm these against your exact board.
#define ECG_OUTPUT_PIN  34
#define ECG_LO_PLUS_PIN 32
#define ECG_LO_MINUS_PIN 33

#define SAMPLE_RATE_HZ  360
#define RECORD_SECONDS  10
#define ECG_LEAD_NAME   "Lead II"
