// ============================================================
// rig_firmware.ino — Shelving-rig sensor/actuator bridge
// Board: any 16 MHz+ Arduino (Uno, Nano, Mega). 115200 baud.
//
// WHAT THIS FILE DOES (plain English)
// -----------------------------------
// This program runs ON THE ARDUINO, not on the computer. Its job is
// deliberately tiny and dumb: read the sensors, move the servo, and
// obey short text commands sent over the USB cable. Every clever
// decision (when to move, how far, when to stop) is made on the
// computer in Python (serial_bridge.py). Keeping the firmware simple
// means fewer things can go wrong on the hardware side, and you can
// change the experiment logic without ever re-flashing the board.
//
// Reads:  FSR (force sensor in a voltage divider) on pin A0
//         optional servo position feedback on pin A1
//         optional HX711 load cell on D4 (DT) / D5 (SCK)  [enable below]
// Drives: Axon servo (standard PWM) on pin D9
//
// HOW THE TWO SIDES TALK (the "line protocol")
// --------------------------------------------
// Each message is one line of plain text ending in a newline. The
// computer sends a one-letter command; the Arduino answers. Replies
// starting with "K" mean OK, replies starting with "E" mean error.
//
//   I            -> "RIG,1,<caps>"           identify: "who are you?"
//   P            -> "A,<millis>"             ping (used for clock sync)
//   G            -> start streaming samples  ("go")
//   X            -> stop streaming
//   R,<hz>       -> set sample rate (10..500 samples per second)
//   M,<us>       -> move servo: pulse width in microseconds
//                   (the servo attaches/powers up on the first M)
//   D            -> detach servo (goes limp / free to move by hand)
//   E            -> "K,E" and immediate servo detach (soft e-stop)
//
// While streaming, the Arduino also sends sensor sample lines:
//   S,<millis>,<fsr_raw>,<feedback_raw>,<pulse_us>
// and with HX711 enabled, one extra field is appended: ,<hx711_raw>
//
// HOW TO TWEAK THIS FILE
// ----------------------
// * Wire up the load cell?  Set ENABLE_HX711 to 1 below and install
//   the "HX711" library (by bogde) via the Arduino Library Manager.
// * Different pins?  Change the PIN_... constants below.
// * New command?  Add a `case 'letter':` block inside handleLine().
// After any change: re-flash the board with the Arduino IDE.
// ============================================================

#include <Servo.h>

// ------------- configuration -------------
// #define makes ENABLE_HX711 a compile-time switch: with 0, the HX711
// code below is completely left out of the compiled program.
#define ENABLE_HX711 0        // set to 1 when the load cell is wired
const uint8_t PIN_FSR      = A0;   // force sensor (voltage divider junction)
const uint8_t PIN_FEEDBACK = A1;   // Axon analog position feedback (if wired)
const uint8_t PIN_SERVO    = 9;    // servo signal wire
#if ENABLE_HX711
  #include "HX711.h"               // bogde/HX711 library
  const uint8_t PIN_HX_DT  = 4;    // HX711 data pin
  const uint8_t PIN_HX_SCK = 5;    // HX711 clock pin
  HX711 scale;
#endif

// ------------- state variables -------------
// These "remember" things between loop() runs.
Servo spreader;                       // the servo object (from Servo.h)
bool servoAttached = false;           // is the servo powered/attached yet?
bool streaming = false;               // are we currently sending samples?
unsigned long sampleIntervalMs = 5;   // ms between samples; 5 ms = 200 Hz
unsigned long lastSampleMs = 0;       // when we last sent a sample
int currentPulseUs = 1500;            // last commanded pulse width (1500 = center)

// Buffer for assembling one incoming command line, byte by byte.
char lineBuf[32];
uint8_t lineLen = 0;

// setup() runs exactly once when the board powers on or resets.
void setup() {
  Serial.begin(115200);          // open USB serial at 115200 baud
  pinMode(PIN_FSR, INPUT);
  pinMode(PIN_FEEDBACK, INPUT);
#if ENABLE_HX711
  scale.begin(PIN_HX_DT, PIN_HX_SCK);
#endif
}

// Runs once for each complete command line received from the computer.
// s[0] is the command letter; for commands like "M,1500" the number
// starts at s+2 (skipping the letter and the comma).
// The F("...") wrapper stores the text in flash memory instead of the
// Arduino's tiny RAM — a common trick, not something magical.
void handleLine(char *s) {
  switch (s[0]) {
    case 'I':   // identify: report name + which sensors are available
#if ENABLE_HX711
      Serial.println(F("RIG,1,FSR+FB+HX711"));
#else
      Serial.println(F("RIG,1,FSR+FB"));
#endif
      break;
    case 'P':   // ping: reply with our clock (ms since power-on)
      Serial.print(F("A,")); Serial.println(millis());
      break;
    case 'G': streaming = true;  Serial.println(F("K,G")); break;  // start stream
    case 'X': streaming = false; Serial.println(F("K,X")); break;  // stop stream
    case 'R': {  // set sample rate, e.g. "R,200" -> 200 samples/second
      long hz = atol(s + 2);     // atol = "ASCII to long": text -> number
      // Only accept sane rates; otherwise answer with an error line.
      if (hz >= 10 && hz <= 500) { sampleIntervalMs = 1000UL / hz; Serial.println(F("K,R")); }
      else Serial.println(F("E,R"));
      break;
    }
    case 'M': {  // move servo, e.g. "M,1500" -> 1500 µs pulse width
      long us = atol(s + 2);
      // 500–2500 µs is the physical range hobby servos accept; values
      // outside it are rejected so a typo can't slam the mechanism.
      if (us >= 500 && us <= 2500) {
        // Attach (power up) the servo the first time a move arrives,
        // so the servo stays limp until it is actually needed.
        if (!servoAttached) { spreader.attach(PIN_SERVO); servoAttached = true; }
        currentPulseUs = (int)us;
        spreader.writeMicroseconds(currentPulseUs);
        Serial.println(F("K,M"));
      } else Serial.println(F("E,M"));
      break;
    }
    case 'D':   // detach: servo goes limp (can be moved by hand)
      if (servoAttached) { spreader.detach(); servoAttached = false; }
      Serial.println(F("K,D"));
      break;
    case 'E':   // soft e-stop: detach servo AND stop streaming
      if (servoAttached) { spreader.detach(); servoAttached = false; }
      streaming = false;
      Serial.println(F("K,E"));
      break;
    default:    // unknown command letter
      Serial.println(F("E,?"));
  }
}

// loop() runs over and over, thousands of times per second, forever.
// Each pass does two quick jobs and returns — nothing in here is
// allowed to block/wait, or samples would come out late.
void loop() {
  // ---- job 1: read incoming command bytes ----
  // Serial data arrives one character at a time. We collect characters
  // into lineBuf until a newline arrives, then hand the complete line
  // to handleLine(). Lines longer than the buffer are safely truncated.
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) { lineBuf[lineLen] = 0; handleLine(lineBuf); lineLen = 0; }
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }

  // ---- job 2: emit samples ----
  // If streaming is on and enough time has passed since the last
  // sample (sampleIntervalMs), read every sensor and print one "S,..."
  // line. This timing style ("has enough time passed?") is how Arduino
  // programs do things on a schedule without ever stopping the loop.
  if (streaming) {
    unsigned long now = millis();
    if (now - lastSampleMs >= sampleIntervalMs) {
      lastSampleMs = now;
      int fsr = analogRead(PIN_FSR);       // 0..1023 raw force reading
      int fb  = analogRead(PIN_FEEDBACK);  // 0..1023 raw position reading
      Serial.print(F("S,")); Serial.print(now);
      Serial.print(',');     Serial.print(fsr);
      Serial.print(',');     Serial.print(fb);
      Serial.print(',');     Serial.print(currentPulseUs);
#if ENABLE_HX711
      // The HX711 is slow (10 or 80 Hz); if it has no fresh reading
      // ready, send 0 rather than waiting for it.
      Serial.print(',');
      Serial.print(scale.is_ready() ? scale.read() : 0L);
#endif
      Serial.println();
    }
  }
}
