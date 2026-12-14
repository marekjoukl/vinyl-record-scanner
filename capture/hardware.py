"""Stepper motor and camera of the rig. Runs on the Raspberry Pi 5. The wiring is in the README."""
import time

DRIVER = "A4988"            # or "DRV8825"
MOTOR_STEPS = 200           # full steps per turn of a NEMA17 (1.8 degrees)
MICROSTEPS = 16
STEP_DELAY_S = 0.001        # half a step pulse: 500 steps/s, one turn in 6.4 s
SETTLE_S = 0.5              # wait after turning, so the record is still

# GPIO numbers (BCM), not header pin numbers
PIN_STEP = 20
PIN_DIR = 21
PIN_ENABLE = 16             # low = motor on
PIN_MODE = (5, 6, 13)       # MS1, MS2, MS3 on the A4988; M0, M1, M2 on the DRV8825

COLOUR_GAINS = (1.42, 3.15)  # red, blue: fixed white balance

# Mode pins (high/low) for each driver and microstep setting, from the datasheets
MODE_PINS = {
    "A4988": {1: (0, 0, 0), 2: (1, 0, 0), 4: (0, 1, 0), 8: (1, 1, 0), 16: (1, 1, 1)},
    "DRV8825": {1: (0, 0, 0), 2: (1, 0, 0), 4: (0, 1, 0), 8: (1, 1, 0), 16: (0, 0, 1),
                32: (1, 0, 1)},
}


class Stepper:
    """A4988 or DRV8825 driver on the Pi's GPIO pins."""

    def __init__(self):
        from gpiozero import DigitalOutputDevice
        self.step = DigitalOutputDevice(PIN_STEP)
        self.dir = DigitalOutputDevice(PIN_DIR)
        self.enable = DigitalOutputDevice(PIN_ENABLE, active_high=False)
        # kept as attributes: a released pin would lose its level
        self.mode = [DigitalOutputDevice(pin, initial_value=bool(level))
                     for pin, level in zip(PIN_MODE, MODE_PINS[DRIVER][MICROSTEPS])]
        self.position = 0

    def on(self):
        self.enable.on()
        time.sleep(0.05)

    def off(self):
        self.enable.off()

    def move_to(self, target):
        self.dir.on()                            # always the same way: no gear play
        for _ in range(target - self.position):
            self.step.on()
            time.sleep(STEP_DELAY_S)
            self.step.off()
            time.sleep(STEP_DELAY_S)
        self.position = target


class Camera:
    """Pi camera with every automatic setting switched off."""

    def __init__(self, exposure_us, gain, lens_position, colour_gains=COLOUR_GAINS):
        from libcamera import controls
        from picamera2 import Picamera2
        self.cam = Picamera2()
        fixed = {"AeEnable": False, "ExposureTime": exposure_us, "AnalogueGain": gain,
                 "AwbEnable": False, "ColourGains": tuple(colour_gains),
                 "AfMode": controls.AfModeEnum.Manual, "LensPosition": lens_position}
        # queue=False: every photo is exposed after the request, not before
        config = self.cam.create_still_configuration(queue=False, controls=fixed)
        self.cam.configure(config)
        self.cam.start()
        time.sleep(1.0)
        self.settings = {"exposure_us": exposure_us, "gain": gain,
                         "colour_gains": tuple(colour_gains), "lens_position": lens_position}

    def capture(self, path):
        request = self.cam.capture_request()
        try:
            request.save("main", str(path))
        finally:
            request.release()

    def close(self):
        self.cam.close()
