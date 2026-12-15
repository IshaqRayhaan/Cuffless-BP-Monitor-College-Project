// Step 3: interrupt-driven FIFO reading with two FreeRTOS tasks on separate cores.
// Reader (core 1) drains the MAX30102 FIFO on the INT pin into a RAM queue; sender (core 0) prints CSV.
#include <Wire.h>

const uint8_t ADDR = 0x57, INT_PIN = 19;
const uint8_t REG_INT_STATUS1 = 0x00, REG_INT_EN1 = 0x02, REG_FIFO_WR = 0x04, REG_FIFO_OVF = 0x05,
              REG_FIFO_RD = 0x06, REG_FIFO_DATA = 0x07, REG_FIFO_CFG = 0x08, REG_MODE = 0x09,
              REG_SPO2 = 0x0A, REG_LED_RED = 0x0C, REG_LED_IR = 0x0D, REG_PART_ID = 0xFF;
const uint8_t LED_CURRENT = 0x24;
const int CHUNK = 18, QUEUE_LEN = 400;           // 400 samples = 4 s of buffer
const uint32_t STALL_TEST_MS = 0;                // test: sender freezes this long every 5 s (fake slow SD write)
const bool USE_INT = false;                      // false = poll every 100 ms (like step 2) inside the two-task design

struct Sample { uint32_t idx, t_us, red, ir; };
QueueHandle_t q;
TaskHandle_t readerHandle;
volatile uint32_t sensorLost = 0, qDrops = 0, wakes = 0, edges = 0, falseWakes = 0, timeouts = 0, qMax = 0;
const uint32_t BLACKOUT_MS = 60, WAIT_MS = 200;   // 60 + 200 < 320 ms FIFO overflow time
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
  writeReg(REG_MODE, 0x40);                              // soft reset
  uint32_t t0 = millis();
  while (readReg(REG_MODE) & 0x40) { if (millis() - t0 > 100) return false; delay(1); }
  writeReg(REG_FIFO_WR, 0); writeReg(REG_FIFO_OVF, 0); writeReg(REG_FIFO_RD, 0);
  writeReg(REG_FIFO_CFG, 0x0F);   // no averaging, rollover OFF, almost-full when 15 slots are empty (17 samples waiting)
  writeReg(REG_SPO2, 0x27);       // 100 sps, 18-bit
  writeReg(REG_LED_RED, LED_CURRENT);
  writeReg(REG_LED_IR, LED_CURRENT);
  readReg(REG_INT_STATUS1); readReg(0x01);               // clear any pending interrupt flags
  writeReg(REG_INT_EN1, 0x80);                           // almost-full interrupt only
  writeReg(REG_MODE, 0x03);                              // Red + IR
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

void IRAM_ATTR onSensorInt() {                           // runs on the INT edge: only wakes the reader
  BaseType_t woken = pdFALSE;
  vTaskNotifyGiveFromISR(readerHandle, &woken);
  if (woken) portYIELD_FROM_ISR();
}

void readerTask(void *) {                                // the ONLY code that touches I2C
  pinMode(INT_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(INT_PIN), onSensorInt, FALLING);
  uint32_t idx = 0;
  for (;;) {
    uint32_t got = USE_INT ? ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(WAIT_MS)) : (vTaskDelay(pdMS_TO_TICKS(100)), 0);
    detachInterrupt(digitalPinToInterrupt(INT_PIN));     // deaf while I2C is busy (breaks the noise feedback loop)
    if (got) { wakes++; edges += got; } else timeouts++;
    uint8_t st = readReg(REG_INT_STATUS1);               // reading releases the INT line
    if (got && !(st & 0x80)) falseWakes++;               // woken, but the sensor had no almost-full flag
    uint8_t lost = 0;
    int n = readFifo(&lost);
    uint32_t t = micros();
    for (int i = 0; i < n; i++) {
      Sample s = {idx++, t, red[i], ir[i]};
      if (xQueueSend(q, &s, 0) != pdTRUE) qDrops++;
    }
    if (lost) { idx += lost; sensorLost += lost; }
    uint32_t depth = uxQueueMessagesWaiting(q);
    if (depth > qMax) qMax = depth;
    vTaskDelay(pdMS_TO_TICKS(BLACKOUT_MS));              // next real interrupt is about 170 ms away
    ulTaskNotifyTake(pdTRUE, 0);                         // discard edges counted meanwhile
    attachInterrupt(digitalPinToInterrupt(INT_PIN), onSensorInt, FALLING);
    if (digitalRead(INT_PIN) == LOW) xTaskNotifyGive(xTaskGetCurrentTaskHandle());   // line already low: no edge will come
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
      Serial.printf("# stats rate=%.1f Hz sensor_lost=%lu q_drops=%lu wakes=%lu edges=%lu false=%lu timeouts=%lu q_max=%lu\n",
              nOut * 1000.0 / (millis() - t0), (unsigned long)sensorLost, (unsigned long)qDrops,
              (unsigned long)wakes, (unsigned long)edges, (unsigned long)falseWakes,
              (unsigned long)timeouts, (unsigned long)qMax);
      nOut = 0; t0 = millis();
    }
    if (STALL_TEST_MS && millis() - lastStall > 5000) {
      lastStall = millis(); vTaskDelay(pdMS_TO_TICKS(STALL_TEST_MS));
    }
  }
}

void setup() {
  Serial.setTxBufferSize(4096);                          // must come before begin()
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  if (readReg(REG_PART_ID) != 0x15) { Serial.println("MAX30102 not found: check wiring"); while (true) delay(1000); }
  if (!sensorInit()) { Serial.println("sensor reset failed"); while (true) delay(1000); }
  Serial.println("# idx,t_batch_us,red,ir");
  q = xQueueCreate(QUEUE_LEN, sizeof(Sample));
  xTaskCreatePinnedToCore(readerTask, "reader", 4096, NULL, 3, &readerHandle, 1);   // core 1, high priority
  xTaskCreatePinnedToCore(senderTask, "sender", 4096, NULL, 1, NULL, 0);            // core 0, low priority
}

void loop() { vTaskDelay(pdMS_TO_TICKS(1000)); }         // Arduino's own task has nothing to do