/*
  ESP32 + AD8232 ECG prototype
  Sends 10-second ECG batches to the existing FastAPI device-ingest endpoint.

  Arduino IDE libraries:
    - ArduinoJson (v6.x)
  Board: ESP32 Dev Module (adjust pin definitions in config.h for your board).
*/
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <time.h>
#include "config.h"

static const uint16_t SAMPLE_COUNT = SAMPLE_RATE_HZ * RECORD_SECONDS;
static float samples[SAMPLE_COUNT];
static uint32_t nextSampleUs = 0;

bool connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  const unsigned long started = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - started < 20000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("Wi-Fi connected. IP: ");
    Serial.println(WiFi.localIP());
    return true;
  }
  Serial.println("Wi-Fi connection failed.");
  return false;
}

void syncClock() {
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");
  struct tm timeInfo;
  for (int i = 0; i < 15; i++) {
    if (getLocalTime(&timeInfo, 500)) return;
  }
  Serial.println("NTP time not available; backend will use its receive time.");
}

String utcTimestamp() {
  struct tm timeInfo;
  if (!getLocalTime(&timeInfo, 10)) return "";
  char buffer[25];
  strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &timeInfo);
  return String(buffer);
}

bool uploadBatch(const float *values, size_t count) {
  if (WiFi.status() != WL_CONNECTED && !connectWiFi()) return false;

  // ArduinoJson v6 document sized for 3,600 samples plus metadata.
  DynamicJsonDocument doc(80000);
  JsonArray data = doc.createNestedArray("samples");
  for (size_t i = 0; i < count; i++) data.add(values[i]);
  doc["sampling_rate"] = SAMPLE_RATE_HZ;
  doc["lead_name"] = ECG_LEAD_NAME;
  const String timestamp = utcTimestamp();
  if (timestamp.length()) doc["started_at"] = timestamp;

  String body;
  serializeJson(doc, body);
  doc.clear();

  HTTPClient http;
  http.setTimeout(20000);
  if (!http.begin(API_BASE_URL DEVICE_RECORDINGS_PATH)) {
    Serial.println("Could not initialize HTTP connection.");
    return false;
  }
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Token", DEVICE_TOKEN);
  const int statusCode = http.POST(body);
  const String response = http.getString();
  http.end();

  Serial.printf("Upload HTTP status: %d\n", statusCode);
  if (response.length()) Serial.println(response);
  return statusCode >= 200 && statusCode < 300;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(ECG_OUTPUT_PIN, INPUT);
  if (ECG_LO_PLUS_PIN >= 0) pinMode(ECG_LO_PLUS_PIN, INPUT);
  if (ECG_LO_MINUS_PIN >= 0) pinMode(ECG_LO_MINUS_PIN, INPUT);

  if (connectWiFi()) syncClock();
  nextSampleUs = micros();
  Serial.println("ECG acquisition started.");
  Serial.printf("Sampling at %u Hz; sending %u-second batches.\n",
                SAMPLE_RATE_HZ, RECORD_SECONDS);
}

void loop() {
  // Acquire at a fixed interval. Do not use delay() for the sampling clock.
  const uint32_t intervalUs = 1000000UL / SAMPLE_RATE_HZ;
  for (uint16_t i = 0; i < SAMPLE_COUNT; i++) {
    while ((int32_t)(micros() - nextSampleUs) < 0) {
      delayMicroseconds(50);
    }
    nextSampleUs += intervalUs;

    const bool leadOff =
      (ECG_LO_PLUS_PIN >= 0 && digitalRead(ECG_LO_PLUS_PIN)) ||
      (ECG_LO_MINUS_PIN >= 0 && digitalRead(ECG_LO_MINUS_PIN));
    samples[i] = leadOff ? 0.0f : (float)analogRead(ECG_OUTPUT_PIN);
  }

  Serial.println("Batch captured. Uploading...");
  if (uploadBatch(samples, SAMPLE_COUNT)) {
    Serial.println("Batch saved to the ECG system.");
  } else {
    Serial.println("Batch upload failed. This prototype does not retain batches for retry.");
  }
}
