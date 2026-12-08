// VISOR - Quality Control TFT display
// ESP32 DevKit + 2.8" ILI9341 touch screen (320 x 240)
// Shows the live YOLO feed from the Raspberry Pi and two reset buttons.
//
// v3 changes
//  - "Lab instrument" look to match the web page: grey control bar,
//    raised grey buttons that press in when touched, black text in
//    TFT_eSPI's plain built-in Font 2 (FreeSans if Font 2 is off).
//  - A small blue / red square on each button shows which bin it is for.
//  - Status messages on a grey screen, like a dialog.
//
// v2 changes
//  - Bottom control bar: the buttons are drawn once and the video never
//    covers them, so they no longer flicker. JPEG decoding also stops at
//    the bar, which makes each frame a little faster.
//  - Clean outlined buttons ("Reset cans" / "Reset bottles") in a plain
//    font, same blue / red as the web app and the on-video overlay.
//  - A button fills with its colour while its reset is being sent.
//  - Clear on-screen messages when Wi-Fi or the Raspberry Pi is down.
//  - The JPEG buffer is allocated once instead of every frame.
//
// Needs: TFT_eSPI (LOAD_FONT2 or LOAD_GFXFF in User_Setup.h - both on
//        by default)
//        TJpg_Decoder
// Touch calibration, rotation and touch mapping are unchanged.

#include <WiFi.h>
#include <HTTPClient.h>
#include <TFT_eSPI.h>
#include <TJpg_Decoder.h>

TFT_eSPI tft = TFT_eSPI();

TFT_eSPI_Button resetCanButton;
TFT_eSPI_Button resetBottleButton;

// Wi-Fi name and password live in secrets.h (not uploaded to GitHub).
// Copy secrets.example.h to secrets.h and fill in your network.
#include "secrets.h"
const char* ssid = WIFI_SSID;
const char* password = WIFI_PASSWORD;

// Raspberry Pi Flask server
const char* imageURL =
    "http://10.51.238.40:5000/frame.jpg";

const char* resetCanURL =
    "http://10.51.238.40:5000/reset_can";

const char* resetBottleURL =
    "http://10.51.238.40:5000/reset_bottle";

// ---------------------------------------------------------------
// Screen layout (rotation 3 -> 320 x 240)
// Video uses rows 0..199, the control bar uses rows 200..239.
// Matches TFT_BUTTON_TOP = 199 in yolo_server_picam.py, so the
// "empty the container" banner always sits just above the buttons.
// ---------------------------------------------------------------
const int SCREEN_W = 320;
const int SCREEN_H = 240;
const int BAR_TOP  = 200;

const int BTN_W   = 150;
const int BTN_H   = 30;
const int BTN_Y   = BAR_TOP + 5;
const int BTN1_X  = 6;                       // Reset Cans
const int BTN2_X  = BTN1_X + BTN_W + 8;      // Reset Bottles

// Colours (same as the web app), set in setup()
uint16_t COLOR_CAN;
uint16_t COLOR_BOTTLE;
uint16_t COLOR_WINDOW;   // #ECECEC grey panel
uint16_t COLOR_FACE;     // #E1E1E1 button face
uint16_t COLOR_SHADOW;   // #808080 dark edge
uint16_t COLOR_TEXT2;    // #404040 second line of messages

char canLabel[]    = "Reset cans";
char bottleLabel[] = "Reset bottles";

// JPEG buffer reused for every frame
uint8_t* jpgBuffer = nullptr;
size_t jpgCapacity = 0;

// What message (if any) is covering the video
enum ScreenStatus { STATUS_NONE, STATUS_BOOT, STATUS_WIFI, STATUS_PI };
ScreenStatus statusOnScreen = STATUS_NONE;
int failedFrames = 0;


// JPEG drawing callback
// Blocks arrive top to bottom. Once they reach the control bar we stop
// decoding: it saves time and never draws over the buttons.
bool tft_output(
    int16_t x,
    int16_t y,
    uint16_t w,
    uint16_t h,
    uint16_t *bitmap
) {
    if (y >= BAR_TOP) {
        return false;
    }

    if (y + h > BAR_TOP) {
        h = BAR_TOP - y;    // only the rows above the bar
    }

    tft.pushImage(x, y, w, h, bitmap);
    return true;
}


// Plain interface font: built-in Font 2, or FreeSans if Font 2 is off
void setUiFont() {
#ifdef LOAD_FONT2
    tft.setTextFont(2);
#else
    tft.setFreeFont(&FreeSans9pt7b);
#endif
}


// Grey button with a raised edge; "pressed" draws it pushed in
void drawBevelButton(int x, int y, int w, int h,
                     const char* label, uint16_t keyColor, bool pressed) {

    uint16_t topLeft  = pressed ? COLOR_SHADOW : TFT_WHITE;
    uint16_t botRight = pressed ? TFT_WHITE : COLOR_SHADOW;

    tft.fillRect(x, y, w, h, COLOR_FACE);

    // 2-pixel edges
    tft.drawFastHLine(x, y, w, topLeft);
    tft.drawFastHLine(x, y + 1, w - 1, topLeft);
    tft.drawFastVLine(x, y, h, topLeft);
    tft.drawFastVLine(x + 1, y, h - 1, topLeft);

    tft.drawFastHLine(x, y + h - 1, w, botRight);
    tft.drawFastHLine(x + 1, y + h - 2, w - 1, botRight);
    tft.drawFastVLine(x + w - 1, y, h, botRight);
    tft.drawFastVLine(x + w - 2, y + 1, h - 1, botRight);

    // Colour key + label, centred; shifted 1 px when pressed in
    setUiFont();
    int shift  = pressed ? 1 : 0;
    int textW  = tft.textWidth(label);
    int groupW = 9 + 6 + textW;
    int gx     = x + (w - groupW) / 2 + shift;
    int cy     = y + h / 2 + shift;

    tft.fillRect(gx, cy - 4, 9, 9, keyColor);
    tft.drawRect(gx, cy - 4, 9, 9, COLOR_SHADOW);

    tft.setTextColor(TFT_BLACK, COLOR_FACE);
    tft.setTextDatum(ML_DATUM);
    tft.drawString(label, gx + 15, cy);
    tft.setTextDatum(TL_DATUM);
}


// Bottom bar with the two reset buttons
void drawControlBar() {

    tft.fillRect(0, BAR_TOP, SCREEN_W, SCREEN_H - BAR_TOP, COLOR_WINDOW);
    tft.drawFastHLine(0, BAR_TOP, SCREEN_W, COLOR_SHADOW);

    drawBevelButton(BTN1_X, BTN_Y, BTN_W, BTN_H, canLabel, COLOR_CAN, false);
    drawBevelButton(BTN2_X, BTN_Y, BTN_W, BTN_H, bottleLabel, COLOR_BOTTLE, false);
}


// Message in the video area (start-up, Wi-Fi lost, Pi not running)
void showStatus(const char* line1, const char* line2) {

    tft.fillRect(0, 0, SCREEN_W, BAR_TOP, COLOR_WINDOW);

    setUiFont();
    tft.setTextDatum(MC_DATUM);

    tft.setTextColor(TFT_BLACK, COLOR_WINDOW);
    tft.drawString(line1, SCREEN_W / 2, BAR_TOP / 2 - 11);

    tft.setTextColor(COLOR_TEXT2, COLOR_WINDOW);
    tft.drawString(line2, SCREEN_W / 2, BAR_TOP / 2 + 11);

    tft.setTextDatum(TL_DATUM);
}


// Send reset request to Raspberry Pi. Returns true if it worked.
bool resetCounter(const char* url) {

    if (WiFi.status() != WL_CONNECTED) {
        return false;
    }

    HTTPClient http;

    http.setConnectTimeout(1500);
    http.setTimeout(3000);

    http.begin(url);

    int code = http.POST("");

    Serial.printf("Reset HTTP: %d\n", code);

    http.end();

    return code == HTTP_CODE_OK;
}


// Button is drawn pushed in while the reset is sent, then pops back out
void pressButton(int x, const char* label, uint16_t keyColor, const char* url) {

    drawBevelButton(x, BTN_Y, BTN_W, BTN_H, label, keyColor, true);

    bool ok = resetCounter(url);

    if (!ok) {
        Serial.println("Reset failed - is the Raspberry Pi running?");
    }

    drawBevelButton(x, BTN_Y, BTN_W, BTN_H, label, keyColor, false);
}


// Check touchscreen
void checkTouch() {

    uint16_t x = 0;
    uint16_t y = 0;

    if (tft.getTouch(&x, &y)) {

        // Rotate touch coordinates by 180 degrees
        x = 319 - x;
        y = 239 - y;

        Serial.printf("Touch X: %d, Y: %d\n", x, y);

        if (resetCanButton.contains(x, y)) {

            Serial.println("RESET CAN pressed!");
            pressButton(BTN1_X, canLabel, COLOR_CAN, resetCanURL);
        }

        else if (resetBottleButton.contains(x, y)) {

            Serial.println("RESET BOTTLE pressed!");
            pressButton(BTN2_X, bottleLabel, COLOR_BOTTLE, resetBottleURL);
        }

        // Wait briefly for finger release
        // Avoid repeating the same reset
        unsigned long start = millis();

        while (tft.getTouch(&x, &y) &&
               millis() - start < 1000) {
            delay(20);
        }
    }
}


// Make sure the JPEG buffer is big enough (allocated once, grown if needed)
bool ensureBuffer(size_t size) {

    if (size <= jpgCapacity) {
        return true;
    }

    free(jpgBuffer);
    jpgCapacity = 0;

    jpgBuffer = (uint8_t*)malloc(size + 2048);

    if (jpgBuffer == nullptr) {
        Serial.println("Memory allocation failed!");
        return false;
    }

    jpgCapacity = size + 2048;
    return true;
}


// Download one processed frame from the Pi and draw it.
// Returns true if a frame was drawn.
bool fetchAndDrawFrame() {

    HTTPClient http;

    http.setConnectTimeout(3000);
    http.setTimeout(5000);

    http.begin(imageURL);

    int httpCode = http.GET();
    bool drawn = false;

    if (httpCode == HTTP_CODE_OK) {

        int imageSize = http.getSize();

        if (imageSize > 0 && ensureBuffer(imageSize)) {

            WiFiClient* stream = http.getStreamPtr();

            int bytesRead = stream->readBytes(jpgBuffer, imageSize);

            if (bytesRead == imageSize) {

                // Display processed JPEG (stops at the control bar)
                TJpgDec.drawJpg(0, 0, jpgBuffer, imageSize);
                drawn = true;
            }
        }
    }
    else {
        Serial.printf("HTTP code: %d\n", httpCode);
    }

    http.end();
    return drawn;
}


// Setup
void setup() {

    Serial.begin(115200);

    tft.begin();

    // Previously working orientation
    tft.setRotation(3);

    // Previously working calibration
    uint16_t calData[5] = {
        311, 3371, 414, 3251, 1
    };

    tft.setTouch(calData);

    // Same colours as the web app
    COLOR_CAN    = tft.color565(10, 132, 255);
    COLOR_BOTTLE = tft.color565(255, 59, 48);
    COLOR_WINDOW = tft.color565(236, 236, 236);
    COLOR_FACE   = tft.color565(225, 225, 225);
    COLOR_SHADOW = tft.color565(128, 128, 128);
    COLOR_TEXT2  = tft.color565(64, 64, 64);

    // Touch areas of the reset buttons (drawn by drawBevelButton)
    resetCanButton.initButtonUL(&tft, BTN1_X, BTN_Y, BTN_W, BTN_H,
                                TFT_BLACK, COLOR_FACE, TFT_BLACK, canLabel, 1);
    resetBottleButton.initButtonUL(&tft, BTN2_X, BTN_Y, BTN_W, BTN_H,
                                   TFT_BLACK, COLOR_FACE, TFT_BLACK, bottleLabel, 1);

    tft.fillScreen(COLOR_WINDOW);
    drawControlBar();
    showStatus("VISOR Quality Control", "Connecting to Wi-Fi...");

    WiFi.setAutoReconnect(true);
    WiFi.begin(ssid, password);

    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }

    Serial.println();
    Serial.println("WiFi connected!");
    Serial.println(WiFi.localIP());

    showStatus("Wi-Fi connected", "Waiting for camera...");
    statusOnScreen = STATUS_BOOT;

    // JPEG decoder
    TJpgDec.setJpgScale(1);
    TJpgDec.setSwapBytes(true);
    TJpgDec.setCallback(tft_output);
}


// Main loop
void loop() {

    // Check touch before downloading
    checkTouch();

    // Wi-Fi lost: say so and let the ESP32 reconnect by itself
    if (WiFi.status() != WL_CONNECTED) {

        if (statusOnScreen != STATUS_WIFI) {
            showStatus("Wi-Fi disconnected", "Reconnecting...");
            statusOnScreen = STATUS_WIFI;
        }

        delay(500);
        return;
    }

    if (fetchAndDrawFrame()) {

        failedFrames = 0;
        statusOnScreen = STATUS_NONE;   // the video has replaced any message
    }
    else {

        failedFrames++;

        // Several failed frames in a row: the Pi server is probably not running
        if (failedFrames >= 5 && statusOnScreen != STATUS_PI) {
            showStatus("Waiting for Raspberry Pi...",
                       "Start yolo_server_picam.py");
            statusOnScreen = STATUS_PI;
        }
    }

    // Check touch again after image download
    checkTouch();

    delay(30);
}
