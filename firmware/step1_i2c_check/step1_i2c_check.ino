// Step 1: I2C check. Scans the bus and reads the MAX30102 part ID (expect 0x15 at address 0x57).
// Proves wiring and power before any sensor logic is written.
#include <Wire.h>

void checkBus() {
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf("device at 0x%02X\n", a); found++; }
  }
  if (!found) Serial.println("no I2C devices found: check wiring/power");
  Wire.beginTransmission(0x57);
  Wire.write(0xFF);                       // part ID register
  Wire.endTransmission(false);
  Wire.requestFrom(0x57, 1);
  if (Wire.available()) Serial.printf("part ID = 0x%02X (expect 0x15)\n", Wire.read());
  else Serial.println("no reply from 0x57");
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);                     // SDA, SCL
  Wire.setClock(400000);
}

void loop() {
  checkBus();
  Serial.println("---");
  delay(2000);                            // repeat, so the monitor never misses the output
}