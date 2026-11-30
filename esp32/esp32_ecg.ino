/*
  ESP32 + AD8232 ECG uploader
  Libraries: ArduinoJson (install from Arduino Library Manager)
  Wiring example:
    AD8232 OUTPUT -> GPIO34
    AD8232 LO+    -> GPIO25
    AD8232 LO-    -> GPIO26
    AD8232 3.3V   -> ESP32 3V3
    AD8232 GND    -> ESP32 GND

  Configure Wi-Fi, API URL, device code and API key locally before uploading.
  Do not commit real Wi-Fi credentials or device keys to GitHub.
*/
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* API_URL = "https://YOUR-FASTAPI-SERVICE.onrender.com/devices/ecg/ingest";
const char* DEVICE_CODE = "esp32-ecg-01";
const char* DEVICE_API_KEY = "SET_THE_SAME_ECG_DEVICE_API_KEY_AS_RENDER";

// Paste the trusted root CA PEM for your Render service here.
// Obtain it from your deployment's TLS certificate chain. Do not leave empty.
static const char ROOT_CA[] PROGMEM = R"EOF(
-----BEGIN CERTIFICATE-----
PASTE_TRUSTED_ROOT_CA_CERTIFICATE_HERE
-----END CERTIFICATE-----
)EOF";

const int ECG_PIN = 34;
const int LO_PLUS_PIN = 25;
const int LO_MINUS_PIN = 26;
const int SAMPLE_RATE_HZ = 360;
const int BATCH_SECONDS = 2;
const int SAMPLE_COUNT = SAMPLE_RATE_HZ * BATCH_SECONDS;

float samples[SAMPLE_COUNT];
unsigned long nextSampleUs = 0;

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("Wi-Fi connected. IP: ");
  Serial.println(WiFi.localIP());
}

bool collectBatch() {
  nextSampleUs = micros();
  for (int i = 0; i < SAMPLE_COUNT; i++) {
    while ((long)(micros() - nextSampleUs) < 0) {
      delayMicroseconds(20);
    }
    nextSampleUs += 1000000UL / SAMPLE_RATE_HZ;

    bool leadsOff = digitalRead(LO_PLUS_PIN) || digitalRead(LO_MINUS_PIN);
    int raw = analogRead(ECG_PIN);
    // Preserve the raw ADC reading as a float. Lead-off batches are still
    // transmitted but are marked in Serial Monitor for the first prototype.
    samples[i] = (float)raw;
    if (leadsOff && i == 0) {
      Serial.println("Warning: ECG electrodes may be disconnected.");
    }
  }
  return true;
}

bool sendBatch() {
  if (WiFi.status() != WL_CONNECTED) connectWiFi();

  WiFiClientSecure client;
  client.setCACert(ROOT_CA);

  HTTPClient http;
  if (!http.begin(client, API_URL)) {
    Serial.println("Could not initialize HTTPS connection.");
    return false;
  }

  DynamicJsonDocument doc(50000);
  doc["device_code"] = DEVICE_CODE;
  doc["sampling_rate"] = SAMPLE_RATE_HZ;
  doc["lead_name"] = "AD8232 Lead I";
  doc["started_at"] = ""; // Backend assigns receive time when omitted.
  JsonArray values = doc.createNestedArray("samples");
  for (int i = 0; i < SAMPLE_COUNT; i++) values.add(samples[i]);

  String body;
  serializeJson(doc, body);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Key", DEVICE_API_KEY);

  int statusCode = http.POST(body);
  String response = http.getString();
  http.end();

  Serial.print("Upload HTTP status: ");
  Serial.println(statusCode);
  if (statusCode >= 200 && statusCode < 300) {
    Serial.println(response);
    return true;
  }
  Serial.println(response);
  return false;
}

void setup() {
  Serial.begin(115200);
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);
  connectWiFi();
  Serial.println("ECG device firmware ready.");
  Serial.println("Configure the trusted root CA, Wi-Fi and device key before uploading real data.");
}

void loop() {
  collectBatch();
  Serial.print("Collected ");
  Serial.print(SAMPLE_COUNT);
  Serial.println(" samples.");
  if (sendBatch()) Serial.println("ECG batch uploaded.");
  else Serial.println("ECG batch upload failed; check TLS certificate, API key and endpoint.");
  delay(1000);
}
