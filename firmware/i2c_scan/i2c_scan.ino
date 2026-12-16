// Upload to the Pico W to check the PCA9685 board is wired up.
// Open Serial Monitor at 115200. You should see:
//   I2C (GP4/GP5): found device at 0x40
// If it finds nothing: check the board's SDA, SCL, VCC (3V3) and GND.
#include <Wire.h>

void scan(TwoWire &bus, const char *name) {
  int found = 0;
  for (byte addr = 1; addr < 127; addr++) {
    bus.beginTransmission(addr);
    if (bus.endTransmission() == 0) {
      Serial.print(name);
      Serial.print(": found device at 0x");
      Serial.println(addr, HEX);
      found++;
    }
  }
  if (found == 0) {
    Serial.print(name);
    Serial.println(": no I2C devices found. Check SDA, SCL, VCC=3V3, GND.");
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 5000) {}
  Wire.setSDA(4);
  Wire.setSCL(5);
  Wire.begin();
}

void loop() {
  Serial.println("Scanning I2C...");
  scan(Wire, "I2C (GP4/GP5)");
  Serial.println();
  delay(3000);
}
