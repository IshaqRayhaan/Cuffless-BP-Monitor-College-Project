// Diagnostic: do extra register reads or the I2C clock cause junk (all-ones) FIFO data?
// Cycles variants A plain, B +INT-status read, C +part-ID read, D plain at 100 kHz; 20 s each, twice. No INT pin, no tasks.
#include <Wire.h>

const uint8_t ADDR = 0x57;
const uint8_t REG_INT_STATUS1 = 0x00, REG_INT_EN1 = 0x02, REG_FIFO_WR = 0x04, REG_FIFO_OVF = 0x05,
              REG_FIFO_RD = 0x06, REG_FIFO_DATA = 0x07, REG_FIFO_CFG = 0x08, REG_MODE = 0x09,
              REG_SPO2 = 0x0A, REG_LED_RED = 0x0C, REG_LED_IR = 0x0D, REG_PART_ID = 0xFF;
const uint8_t LED_CURRENT = 0x24;
const int CHUNK = 18;
const uint32_t BLOCK_MS = 20000;
const char *LABEL[4] = {"A plain", "B +status read", "C +part-ID read", "D plain, 100 kHz"};
uint32_t red[32], ir[32];

void writeReg(uint8_t r, uint8_t v) {
  Wire.beginTransmission(ADDR); Wire.write(r); Wire.write(v); Wire.endTransmission();
}
uint8_t readReg(uint8_t r) {
  Wire.beginTransmission(ADDR); Wire.write(r); Wire.endTransmission(false);
  Wire.requestFrom((int)ADDR, 1);
  return Wire.available() ? Wire.read() : 0;
}
uint32_t read24() {
  uint32_t a = Wire.read(), b = Wire.read(), c = Wire.read();
  return ((a << 16) | (b << 8) | c) & 0x3FFFF;
}

bool sensorInit() {                                      // identical to step 2 (interrupt disabled)
  writeReg(REG_MODE, 0x40);
  uint32_t t0 = millis();
  while (readReg(REG_MODE) & 0x40) { if (millis() - t0 > 100) return false; delay(1); }
  writeReg(REG_INT_EN1, 0x00);
  writeReg(REG_FIFO_WR, 0); writeReg(REG_FIFO_OVF, 0); writeReg(REG_FIFO_RD, 0);
  writeReg(REG_FIFO_CFG, 0x0F);
  writeReg(REG_SPO2, 0x27);
  writeReg(REG_LED_RED, LED_CURRENT);
  writeReg(REG_LED_IR, LED_CURRENT);
  writeReg(REG_MODE, 0x03);
  return true;
}

int readFifo(uint8_t *lost, int extra) {                 // extra: 0 none, 1 INT status read, 2 part-ID read
  if (extra == 1) readReg(REG_INT_STATUS1);
  if (extra == 2) readReg(REG_PART_ID);
  *lost = readReg(REG_FIFO_OVF);
  int wr = readReg(REG_FIFO_WR) & 0x1F, rd = readReg(REG_FIFO_RD) & 0x1F;
  int n = (wr - rd) & 0x1F;
  if (*lost > 0) n = 32;
  int got = 0;
  while (got < n) {
    int c = min(CHUNK, n - got);
    Wire.beginTransmission(ADDR); Wire.write(REG_FIFO_DATA); Wire.endTransmission(false);
    if (Wire.requestFrom((int)ADDR, c * 6) != c * 6) break;
    for (int i = 0; i < c; i++) { red[got] = read24(); ir[got] = read24(); got++; }
  }
  return got;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  if (readReg(REG_PART_ID) != 0x15) { Serial.println("MAX30102 not found"); return; }
  Serial.println("# starting in 10 s: finger on the sensor, keep still for about 3 min");
  delay(10000);
  for (int b = 0; b < 8; b++) {
    int v = b % 4;
    Wire.setClock(v == 3 ? 100000 : 400000);
    if (!sensorInit()) { Serial.println("# init failed"); return; }
    Serial.printf("# block %d/8: %s\n", b + 1, LABEL[v]);
    uint32_t n = 0, junk = 0, lostSum = 0, t0 = millis(), last = 0;
    while (millis() - t0 < BLOCK_MS) {
      if (millis() - last < 100) { delay(1); continue; }
      last = millis();
      uint8_t lost = 0;
      int got = readFifo(&lost, v == 1 ? 1 : (v == 2 ? 2 : 0));
      lostSum += lost;
      for (int i = 0; i < got; i++) { n++; if (ir[i] == 0x3FFFF || red[i] == 0x3FFFF) junk++; }
    }
    Serial.printf("# result %s: samples %lu, junk %lu (%.1f%%), sensor_lost %lu\n", LABEL[v],
                  (unsigned long)n, (unsigned long)junk, junk * 100.0 / (n ? n : 1), (unsigned long)lostSum);
  }
  Serial.println("# done");
}

void loop() { delay(1000); }