"""Find the focus for capture.py: sharpness of a part of the view at a range of lens positions.
Runs on the Raspberry Pi; camera only, the motor does not move.

    python3 focus_sweep.py FROM TO STEP [X0 Y0 X1 Y1]     e.g. 4 10 0.25, then finer around the best value

X0 Y0 X1 Y1: the region to measure, as fractions of the picture width and height (default: the middle,
0.3 0.35 0.7 0.65). Measure where the grooves are lit, not on the label. The region's mean brightness is
printed too, to set the exposure. Use the lens position with the highest sharpness.
"""
import sys
import time
import numpy as np
from libcamera import controls
from picamera2 import Picamera2

cam = Picamera2()
cam.configure(cam.create_still_configuration(main={"size": (2304, 1296)}))
cam.start()
time.sleep(1.0)
cam.set_controls({"AfMode": controls.AfModeEnum.Manual})
lo, hi, step = map(float, sys.argv[1:4])
x0, y0, x1, y1 = map(float, sys.argv[4:8]) if len(sys.argv) > 7 else (0.3, 0.35, 0.7, 0.65)
for lp in np.arange(lo, hi + 1e-6, step):
    cam.set_controls({"LensPosition": float(lp)})
    time.sleep(0.6)                              # the lens needs a moment to move
    cam.capture_array("main")                    # drop a frame taken while it moved
    g = cam.capture_array("main")[..., :3].astype(np.float32).mean(axis=2)
    h, w = g.shape
    c = g[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
    lap = c[1:-1, 1:-1] * 4 - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]
    print(f"lens {lp:5.2f}  sharpness {lap.var():8.1f}  brightness {c.mean():5.1f}", flush=True)
cam.close()
