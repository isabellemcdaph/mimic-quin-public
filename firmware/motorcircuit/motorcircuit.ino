// Pico W + one PCA9685 board at the factory address 0x40:
//   SDA -> GP4, SCL -> GP5, VCC -> 3V3, GND -> GND
//   motors 0-15 = channels 0-15: arm 0-5, head 6-8, leg 9-14, 15 free
//
// Serial at 115200, one command per line:
//   "<motor> <angle>"   motor 0-15, angle 0-180
//   "boards"            says whether the board answers
//   "pulse <motor> <us>"  raw pulse width, 500-2500 microseconds (board test)
//   "off <motor>"       stop the pulse so the servo goes limp (board test)
//   "release"           stop the pulse on every channel (limp)
//   "watchdog <ms>"     go limp by itself if no line arrives for <ms>
//                       (the kiosk turns this on and sends "hb" to keep it
//                       happy; "watchdog 0" turns it off). Off at power-up,
//                       so typing in the Serial Monitor works as before.
//   "hb"                heartbeat, does nothing else
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

const int NUM_BOARDS = 1;
const uint8_t PCA_ADDR = 0x40;
TwoWire *BUS[NUM_BOARDS] = {&Wire};
const int SDA_PIN[NUM_BOARDS] = {4};
const int SCL_PIN[NUM_BOARDS] = {5};
Adafruit_PWMServoDriver pwm[NUM_BOARDS] = {
  Adafruit_PWMServoDriver(PCA_ADDR, Wire),
};
bool boardFound[NUM_BOARDS];

const int CHANNELS_PER_BOARD = 16;
const int NUM_SERVOS = NUM_BOARDS * CHANNELS_PER_BOARD;

// Servo pulse widths in microseconds for a typed "motor angle" line.
// Most hobby servos (MG996R, MG90S, DS3218...) need about 500-2500 us for their
// full travel (1000-2000 only reaches about half of it). The kiosk sends each motor's own range from
// config.yaml with "pulse", so tune a single motor there, not here.
const int SERVO_MIN_US = 500;
const int SERVO_MAX_US = 2500;

bool probe(int b) {
  BUS[b]->beginTransmission(PCA_ADDR);
  return BUS[b]->endTransmission() == 0;
}

void startBoard(int b) {
  pwm[b].begin();
  pwm[b].setOscillatorFrequency(27000000);
  pwm[b].setPWMFreq(50);
  delay(10);
}

void printBoardName(int b) {
  Serial.print("Board ");
  Serial.print(b + 1);
  Serial.print(" (GP");
  Serial.print(SDA_PIN[b]);
  Serial.print("/GP");
  Serial.print(SCL_PIN[b]);
  Serial.print(", motors ");
  Serial.print(b * CHANNELS_PER_BOARD);
  Serial.print("-");
  Serial.print(b * CHANNELS_PER_BOARD + CHANNELS_PER_BOARD - 1);
  Serial.print(")");
}

void printBoards() {
  for (int b = 0; b < NUM_BOARDS; b++) {
    printBoardName(b);
    Serial.println(boardFound[b] ? ": OK" : ": NOT FOUND");
  }
}

// Checks the motor number and that its board answers. Returns the board, or -1.
int boardFor(int motor) {
  if (motor < 0 || motor >= NUM_SERVOS) {
    Serial.println("Invalid motor! Use 0-15.");
    return -1;
  }
  int board = motor / CHANNELS_PER_BOARD;
  if (!boardFound[board]) {
    boardFound[board] = probe(board);  // maybe plugged in since boot
    if (boardFound[board]) {
      startBoard(board);
    } else {
      printBoardName(board);
      Serial.println(" not found! Check its SDA/SCL/VCC/GND wires.");
      return -1;
    }
  }
  return board;
}

void pulseServo(int motor, int us) {
  if (us < 500 || us > 2500) {
    Serial.println("Invalid pulse! Use 500-2500.");
    return;
  }
  int board = boardFor(motor);
  if (board < 0) return;
  pwm[board].writeMicroseconds(motor % CHANNELS_PER_BOARD, us);
  Serial.print("Motor ");
  Serial.print(motor);
  Serial.print(" pulse ");
  Serial.print(us);
  Serial.println(" us");
}

void servoOff(int motor) {
  int board = boardFor(motor);
  if (board < 0) return;
  pwm[board].setPWM(motor % CHANNELS_PER_BOARD, 0, 0);
  Serial.print("Motor ");
  Serial.print(motor);
  Serial.println(" off");
}

void releaseAll() {
  for (int b = 0; b < NUM_BOARDS; b++) {
    if (!boardFound[b]) continue;
    for (int c = 0; c < CHANNELS_PER_BOARD; c++) pwm[b].setPWM(c, 0, 0);
  }
}

unsigned long watchdogMs = 0;    // 0 = off
unsigned long lastLineMs = 0;
bool released = false;

void moveServo(int motor, int angle) {
  if (motor < 0 || motor >= NUM_SERVOS) {
    Serial.println("Invalid motor! Use 0-15.");
    return;
  }

  if (angle < 0 || angle > 180) {
    Serial.println("Invalid angle! Use 0-180.");
    return;
  }

  int board = boardFor(motor);
  if (board < 0) return;
  int channel = motor % CHANNELS_PER_BOARD;

  int pulse = map(angle, 0, 180,
                  SERVO_MIN_US, SERVO_MAX_US);

  pwm[board].writeMicroseconds(channel, pulse);

  Serial.print("Motor ");
  Serial.print(motor);
  Serial.print(" moved to ");
  Serial.print(angle);
  Serial.println(" degrees");
}

void setup() {
  Serial.begin(115200);

  for (int b = 0; b < NUM_BOARDS; b++) {
    BUS[b]->setSDA(SDA_PIN[b]);
    BUS[b]->setSCL(SCL_PIN[b]);
    BUS[b]->begin();
  }
  for (int b = 0; b < NUM_BOARDS; b++) {
    boardFound[b] = probe(b);
    if (boardFound[b]) startBoard(b);
  }

  delay(1000);

  Serial.println("PCA9685 Servo Controller Ready! (1 board)");
  printBoards();
  Serial.println("Enter: motor angle   (motor 0-15)");
  Serial.println("Example: 0 90");
}

void loop() {
  // Link lost (kiosk quit or crashed, USB unplugged): let go of every motor
  // so nothing keeps straining.
  if (watchdogMs > 0 && !released && millis() - lastLineMs > watchdogMs) {
    releaseAll();
    released = true;
    watchdogMs = 0;
    Serial.println("Watchdog: no commands, released all motors");
  }

  if (Serial.available()) {
    String input = Serial.readStringUntil('\n');
    input.trim();
    lastLineMs = millis();

    if (input == "hb") return;

    if (input == "release") {
      releaseAll();
      released = true;
      Serial.println("Released all motors");
      return;
    }

    if (input.startsWith("watchdog ")) {
      watchdogMs = input.substring(9).toInt();
      Serial.print("Watchdog ");
      Serial.println(watchdogMs);
      return;
    }

    released = false;  // any other command drives a motor again

    if (input == "boards") {
      printBoards();
      return;
    }

    if (input.startsWith("off ")) {
      servoOff(input.substring(4).toInt());
      return;
    }

    if (input.startsWith("pulse ")) {
      String rest = input.substring(6);
      rest.trim();
      int sp = rest.indexOf(' ');
      if (sp == -1) {
        Serial.println("Format: pulse motor microseconds");
        return;
      }
      pulseServo(rest.substring(0, sp).toInt(), rest.substring(sp + 1).toInt());
      return;
    }

    int spaceIndex = input.indexOf(' ');

    if (spaceIndex == -1) {
      Serial.println("Format: motor angle");
      return;
    }

    int motor = input.substring(0, spaceIndex).toInt();
    int angle = input.substring(spaceIndex + 1).toInt();

    moveServo(motor, angle);
  }
}
