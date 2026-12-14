"""Does the record slip on the platter when the motor stops? Runs on the Raspberry Pi.

    python3 slip_test.py fast|slow|ramp TURNS EXPOSURE_US LENS_POSITION
                                        turn TURNS full turns in stops of 30°, one photo at every stop
    python3 slip_test.py hold SECONDS   motor on and still: twist the platter by hand; if it turns, it
                                        slips on the shaft

Always forward, 0.5 s still before each photo. Speeds:
  fast  - the speed of capture.py (500 steps/s), no ramp
  slow  - 100 steps/s, no ramp
  ramp  - from 100 up to 500 steps/s and down again over 100 steps at each end of a move
The angles of the record and of the platter are then measured in the photos.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import hardware as hw

HOME = Path.home() / "slip_tests"
SPEEDS = {"fast": dict(delay_fast=hw.STEP_DELAY_S),
          "slow": dict(delay_fast=0.005),
          "ramp": dict(delay_fast=hw.STEP_DELAY_S, delay_slow=0.005, ramp=100)}


def move(motor, n, delay_fast, delay_slow=None, ramp=0):
    """n microsteps forward; with ramp > 0 the half-period goes from delay_slow to delay_fast and back."""
    motor.dir.on()
    for i in range(n):
        d = delay_fast
        if ramp:
            edge = min(i, n - 1 - i)
            if edge < ramp:
                d = delay_slow + (delay_fast - delay_slow) * edge / ramp
        motor.step.on(); time.sleep(d)
        motor.step.off(); time.sleep(d)


def run(speed, turns, exposure_us, lens_position):
    folder = HOME / f"slip_{datetime.now():%Y-%m-%d_%H%M%S}_{speed}"
    folder.mkdir(parents=True)
    per_turn = hw.MOTOR_STEPS * hw.MICROSTEPS
    targets = [round(k * per_turn / 12) for k in range(12)]
    moves = [b - a for a, b in zip(targets, targets[1:] + [per_turn])]   # 12 moves, sum = one turn
    motor, camera = hw.Stepper(), hw.Camera(exposure_us, 1.0, lens_position)
    motor.on()
    try:
        with open(folder / "steps.csv", "w") as f:
            f.write("photo,motor_step,time\n")
            pos, k = 0, 0
            for t in range(turns):
                for n in [0] * (t == 0) + moves:     # a photo at the start, then one after every move
                    move(motor, n, **SPEEDS[speed])
                    pos += n
                    time.sleep(hw.SETTLE_S)
                    camera.capture(folder / f"{k:03d}.jpg")
                    f.write(f"{k},{pos},{time.time():.2f}\n")
                    k += 1
                print(f"{speed}: turn {t + 1}/{turns} done", flush=True)
    finally:
        motor.off()
        camera.close()
    print("photos in", folder)


if __name__ == "__main__":
    if sys.argv[1] == "hold":
        motor = hw.Stepper()
        print("hold starts in 10 s", flush=True)
        time.sleep(10)
        motor.on()
        try:
            print(f"HOLDING for {sys.argv[2]} s: twist the platter gently now", flush=True)
            time.sleep(float(sys.argv[2]))
        finally:
            motor.off()
        print("hold over: motor off", flush=True)
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
