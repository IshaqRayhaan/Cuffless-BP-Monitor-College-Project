// Step 2: configure MAX30102 (Red+IR, 100 Hz, 18-bit) and poll its FIFO every 100 ms.
// Prints CSV samples over USB serial plus "# measured rate" lines to verify the true sample rate.
#include <Wire.h>

const bool PLOT_MODE = false;          // true: print only IR for the IDE Serial Plotter
const uint8_t ADDR = 0x57;
const uint8_t REG_INT_EN1 = 0x02, REG_FIFO_WR = 0x04, REG_FIFO_OVF = 0x05, REG_FIFO_RD = 0x06,
              REG_FIFO_DATA = 0x07, REG_FIFO_CFG = 0x08, REG_MODE = 0x09, REG_SPO2 = 0x0A,
              REG_LED_RED = 0x0C, REG_LED_IR = 0x0D, REG_PART_ID = 0xFF;
const uint8_t LED_CURRENT = 0x24;      // ~7 mA (0.2 mA per step); tune so IR is ~50k-200k with a finger
const int CHUNK = 18;                  // samples per I2C read: 18*6 = 108 bytes, under the 128-byte Wire buffer

uint32_t sampleIdx = 0, lostTotal = 0, rateN = 0, rateT0 = 0, lastPoll = 0;
uint32_t red[32], ir[32];

void writeReg(uint8_t r, uint8_t v) {
  Wire.beginTransmission(ADDR); Wire.write(r); Wire.write(v); Wire.endTransmission();
}
uint8_t readReg(uint8_t r) {
  Wire.beginTransmission(ADDR); Wire.write(r); Wire.endTransmission(false);
  Wire.requestFrom((int)ADDR, 1);
  return Wire.available() ? Wire.read() : 0;
}
uint32_t read24() {                     // 3 bytes, MSB first; separate statements keep the byte order defined
  uint32_t a = Wire.read(), b = Wire.read(), c = Wire.read();
  return ((a << 16) | (b << 8) | c) & 0x3FFFF;   // 18-bit value
}

bool sensorInit() {
  writeReg(REG_MODE, 0x40);                              // soft reset
  uint32_t t0 = millis();
  while (readReg(REG_MODE) & 0x40) { if (millis() - t0 > 100) return false; delay(1); }
  // writeReg(REG_INT_EN1, 0x00);                           // no interrupts yet (step 3)
  writeReg(REG_FIFO_WR, 0); writeReg(REG_FIFO_OVF, 0); writeReg(REG_FIFO_RD, 0);   // empty FIFO
  writeReg(REG_FIFO_CFG, 0x0F);   // no averaging, rollover OFF (so lost samples are counted), almost-full level 15
  writeReg(REG_SPO2, 0x27);       // ADC range 4096 nA, 100 samples/s, 411 us pulse = 18-bit
  writeReg(REG_LED_RED, LED_CURRENT);
  writeReg(REG_LED_IR, LED_CURRENT);
  readReg(0x00); readReg(0x01); writeReg(REG_INT_EN1, 0x0);   // TEST: almost-full interrupt enabled, nothing attached
  writeReg(REG_MODE, 0x03);       // SpO2 mode: Red + IR
  return true;
}

// Reads all waiting samples (max 32). *lost = samples the sensor dropped because the FIFO was full.
int readFifo(uint8_t *lost) {
  readReg(0x00);                                         // read INT status each poll, as step 3 does
  *lost = readReg(REG_FIFO_OVF);                         // read BEFORE popping: reading samples resets it
  int wr = readReg(REG_FIFO_WR) & 0x1F, rd = readReg(REG_FIFO_RD) & 0x1F;
  int n = (wr - rd) & 0x1F;
  if (*lost > 0) n = 32;                                 // full FIFO has wr == rd, so the overflow count says "full"
  int got = 0;
  while (got < n) {
    int c = min(CHUNK, n - got);
    Wire.beginTransmission(ADDR); Wire.write(REG_FIFO_DATA); Wire.endTransmission(false);
    if (Wire.requestFrom((int)ADDR, c * 6) != c * 6) break;
    for (int i = 0; i < c; i++) { red[got] = read24(); ir[got] = read24(); got++; }   // Red first, then IR
  }
  return got;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  if (readReg(REG_PART_ID) != 0x15) { Serial.println("MAX30102 not found: check wiring"); while (true) delay(1000); }
  if (!sensorInit()) { Serial.println("sensor reset failed"); while (true) delay(1000); }
  if (!PLOT_MODE) Serial.println("# idx,t_batch_us,red,ir");
  rateT0 = lastPoll = millis();
}

void loop() {
  if (millis() - lastPoll < 100) return;                 // poll every 100 ms; the FIFO holds 320 ms
  lastPoll = millis();
  uint8_t lost = 0;
  int n = readFifo(&lost);
  uint32_t t = micros();                                 // time the batch was read (not each sample's exact time)
  for (int i = 0; i < n; i++) {
    if (PLOT_MODE) Serial.printf("IR:%lu\n", (unsigned long)ir[i]);
    else Serial.printf("%lu,%lu,%lu,%lu\n", (unsigned long)sampleIdx, (unsigned long)t,
                       (unsigned long)red[i], (unsigned long)ir[i]);
    sampleIdx++;
  }
  if (lost) {                                            // lost samples were the newest ones: gap goes AFTER this batch
    sampleIdx += lost; lostTotal += lost;
    if (!PLOT_MODE) Serial.printf("# LOST %u samples\n", lost);
  }
  rateN += n;
  if (rateN >= 200) {                                    // about every 2 s at 100 Hz
    if (!PLOT_MODE) Serial.printf("# measured rate %.1f Hz, lost so far %lu\n",
                                  rateN * 1000.0 / (millis() - rateT0), (unsigned long)lostTotal);
    rateN = 0; rateT0 = millis();
  }
}