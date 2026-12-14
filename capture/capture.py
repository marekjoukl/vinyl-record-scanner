"""Scan a record: turn it in equal stops and take one photo per stop. Runs on the Raspberry Pi.

    python3 capture.py NAME STOPS EXPOSURE_US GAIN LENS_POSITION [EXTRA]
    python3 capture.py NAME like EARLIER_SCAN [EXTRA]     the same settings as ~/scans/EARLIER_SCAN/

STOPS stops per turn, then EXTRA more (default 8) past the full turn: the motor falls behind its commanded
angle, so without extra stops the last photos might not reach the first ones. steps.csv holds only the
commanded motor step; the merge measures the real angles from the photos.

Writes the photos, settings.json and steps.csv into ~/scans/<date>_<NAME>/. "like" repeats an earlier scan
(for a before/after comparison): its camera settings and its stops.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import hardware as hw

SCANS = Path.home() / "scans"
MOTOR_KEYS = ("driver", "motor_steps", "microsteps", "step_delay_s", "settle_s")


def motor_settings():
    return {"driver": hw.DRIVER, "motor_steps": hw.MOTOR_STEPS, "microsteps": hw.MICROSTEPS,
            "step_delay_s": hw.STEP_DELAY_S, "settle_s": hw.SETTLE_S}


def main():
    name = sys.argv[1]
    if sys.argv[2] == "like":
        like = sys.argv[3]
        old = json.loads((SCANS / like / "settings.json").read_text())
        changed = [k for k in MOTOR_KEYS if k in old and old[k] != motor_settings()[k]]
        if changed:
            sys.exit(f"motor settings changed since {like}: "
                     + ", ".join(f"{k} {old[k]} -> {motor_settings()[k]}" for k in changed))
        stops = old["stops"]
        extra = int(sys.argv[4]) if len(sys.argv) > 4 else old.get("extra", 8)
        camera_settings = (old["exposure_us"], old["gain"], old["lens_position"], old["colour_gains"])
    else:
        like = None
        stops = int(sys.argv[2])
        extra = int(sys.argv[6]) if len(sys.argv) > 6 else 8
        camera_settings = (int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), hw.COLOUR_GAINS)
    folder = SCANS / f"{datetime.now():%Y-%m-%d_%H%M%S}_{name}"
    folder.mkdir(parents=True)
    per_turn = hw.MOTOR_STEPS * hw.MICROSTEPS
    targets = [round(k * per_turn / stops) for k in range(stops + extra + 1)]
    motor, camera = hw.Stepper(), hw.Camera(*camera_settings)
    (folder / "settings.json").write_text(json.dumps({**camera.settings, "stops": stops, "extra": extra,
                                                      "steps_per_turn": per_turn, **motor_settings(), "like": like},
                                                     indent=1))
    motor.on()
    try:
        with open(folder / "steps.csv", "w") as f:
            f.write("photo,motor_step,time\n")
            for k, target in enumerate(targets):
                motor.move_to(target)
                time.sleep(hw.SETTLE_S)
                camera.capture(folder / f"{k:03d}.jpg")
                f.write(f"{k},{target},{time.time():.2f}\n")
                if k % 12 == 0:
                    print(f"photo {k}/{len(targets) - 1}", flush=True)
    finally:
        motor.off()
        camera.close()
    print("photos in", folder)


if __name__ == "__main__":
    main()
