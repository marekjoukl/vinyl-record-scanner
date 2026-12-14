"""Merge one scan: copy it from the Pi, match, calibrate, merge, write the pictures.

    python merge_scan.py SCAN A|B

SCAN is the folder name of the scan (copied to data/SCAN/). The case decides which part of each photo is used:
  A  lamp reflection as a stripe: the band 2-12 mm beside the stripe, each photo divided by its local mean
  B  grazing lamp: the best-lit sector of the view
In both cases the brightest photo is left out at each point.
Writes into the scan folder: _merged_case{A,B}.npy (+ _meta), merged_case{A,B}_disc.png and scan_summary.json.
Matches and calibration are cached there, so a second run only merges again."""
import json
import sys
import time
import cv2
import numpy as np
import turntable_scan as ts


def disc_png(merged, path):
    d = merged.disc(fill=np.nan)
    half = d.shape[0] // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    r = np.hypot(xx, yy) * merged.mm_per_px
    grooves = np.isfinite(d) & (r > 50) & (r < 86)             # stretch on the grooves, not the bright label edge
    lo, hi = np.percentile(d[grooves], [1, 99.7])
    img = (np.clip((np.nan_to_num(d, nan=lo) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(path), img)
    return img


def main():
    name, case = sys.argv[1], sys.argv[2].upper()
    t0 = time.time()
    folder = ts.pull(name)
    scan = ts.load(folder)
    mask = ts.record_mask(scan)
    pairs, pts = ts.match(scan, mask)
    cal = ts.calibrate(scan, pairs, pts, mask)
    print(f"{name}: {scan.n} photos, fit {cal.residual_px[0]:.2f} / {cal.residual_px[1]:.2f} px (median / 90 %), "
          f"real turn {cal.turn_deg:.1f}° (motor {scan.motor_deg[-1]:.0f}°)", flush=True)
    if case == "A":
        w, _ = ts.stripe_weight(scan, cal, mask, band_mm=(2.0, 12.0))
        m = ts.merge(scan, cal, mask, photo_weight=w, flatten_px=30, drop_brightest=True)
    elif case == "B":
        m = ts.merge(scan, cal, mask, drop_brightest=True)
    else:
        sys.exit("case must be A or B")
    np.save(folder / f"_merged_case{case}.npy", m.unrolled.astype(np.float32))
    np.save(folder / f"_merged_case{case}_meta.npy", np.array([m.r0_mm, m.mm_per_px, m.rim_mm]))
    disc_png(m, folder / f"merged_case{case}_disc.png")
    summary = ts.summary(scan, cal, m)
    summary["case"] = case
    (folder / "scan_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{name}: merged in {time.time() - t0:.0f} s, covered {np.isfinite(m.unrolled).mean() * 100:.1f} % of the grid",
          flush=True)


if __name__ == "__main__":
    main()
