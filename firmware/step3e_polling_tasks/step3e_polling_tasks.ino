// Step 3e: two FreeRTOS tasks; reader POLLS every 100 ms (no INT pin, no status reads), sender prints CSV.
// Sensor reads are identical to diag_variants A (verified clean). Junk (all-ones) samples are counted in firmware.
#include <Wire.h>

const uint8_t ADDR = 0x57;
const uint8_t REG_INT_EN1 = 0x02, REG_FIFO_WR = 0x04, REG_FIFO_OVF = 0x05, REG_FIFO_RD = 0x06,
              REG_FIFO_DATA = 0x07, REG_FIFO_CFG = 0x08, REG_MODE = 0x09, REG_SPO2 = 0x0A,
              REG_LED_RED = 0x0C, REG_LED_IR = 0x0D, REG_PART_ID = 0xFF;
const uint8_t LED_CURRENT = 0x24;
const int CHUNK = 18, QUEUE_LEN = 400;
const uint32_t POLL_MS = 100;
const uint32_t STALL_TEST_MS = 0;                // test: sender freezes this long every 5 s (fake slow SD write)

struct Sample { uint32_t idx, t_us, red, ir; };
QueueHandle_t q;
volatile uint32_t sensorLost = 0, qDrops = 0, junk = 0, qMax = 0;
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

bool sensorInit() {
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

int readFifo(uint8_t *lost) {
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

void readerTask(void *) {                                // the ONLY code that touches I2C
  TickType_t next = xTaskGetTickCount();
  uint32_t idx = 0;
  for (;;) {
    vTaskDelayUntil(&next, pdMS_TO_TICKS(POLL_MS));      // fixed 100 ms cadence, 3x margin on the 320 ms overflow
    uint8_t lost = 0;
    int n = readFifo(&lost);
    uint32_t t = micros();
    for (int i = 0; i < n; i++) {
      if (red[i] == 0x3FFFF || ir[i] == 0x3FFFF) junk++;
      Sample s = {idx++, t, red[i], ir[i]};
      if (xQueueSend(q, &s, 0) != pdTRUE) qDrops++;
    }
    if (lost) { idx += lost; sensorLost += lost; }
    uint32_t depth = uxQueueMessagesWaiting(q);
    if (depth > qMax) qMax = depth;
  }
}

void senderTask(void *) {                                // the ONLY code that touches Serial
  static char buf[1536];
  uint32_t nOut = 0, t0 = millis(), lastStall = millis();
  Sample s;
  for (;;) {
    if (xQueueReceive(q, &s, pdMS_TO_TICKS(100)) == pdTRUE) {
      int len = 0;
      do {
        len += snprintf(buf + len, sizeof(buf) - len, "%lu,%lu,%lu,%lu\n", (unsigned long)s.idx,
                        (unsigned long)s.t_us, (unsigned long)s.red, (unsigned long)s.ir);
        nOut++;
      } while (len < (int)sizeof(buf) - 48 && xQueueReceive(q, &s, 0) == pdTRUE);
      Serial.write((uint8_t *)buf, len);
    }
    if (millis() - t0 >= 2000) {
      Serial.printf("# stats rate=%.1f Hz junk=%lu sensor_lost=%lu q_drops=%lu q_max=%lu\n",
                    nOut * 1000.0 / (millis() - t0), (unsigned long)junk, (unsigned long)sensorLost,
                    (unsigned long)qDrops, (unsigned long)qMax);
      nOut = 0; t0 = millis();
    }
    if (STALL_TEST_MS && millis() - lastStall > 5000) {
      lastStall = millis(); vTaskDelay(pdMS_TO_TICKS(STALL_TEST_MS));
    }
  }
}

void setup() {
  Serial.setTxBufferSize(4096);
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  if (readReg(REG_PART_ID) != 0x15) { Serial.println("MAX30102 not found: check wiring"); while (true) delay(1000); }
  if (!sensorInit()) { Serial.println("sensor reset failed"); while (true) delay(1000); }
  Serial.println("# idx,t_batch_us,red,ir");
  q = xQueueCreate(QUEUE_LEN, sizeof(Sample));
  xTaskCreatePinnedToCore(readerTask, "reader", 4096, NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(senderTask, "sender", 4096, NULL, 1, NULL, 0);
}

void loop() { vTaskDelay(pdMS_TO_TICKS(1000)); }