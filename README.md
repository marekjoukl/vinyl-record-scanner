# Vinyl record scanner

Code and printed parts for the research project *Towards Automated Condition Grading of Used Vinyl Records*
(IT University of Copenhagen, autumn 2026) by Marek Joukl and Rafael Rohal.

A stepper motor turns a 7-inch record in small stops under a fixed camera. The photos are merged into one picture
of the whole record, and a line detector looks for scratches in it. The record was scanned clean and again after
it was scratched on purpose, in two lighting cases:

- **Case A:** the lamp's reflection is a bright stripe on the record; scratches light up beside the stripe.
- **Case B:** grazing light from a low lamp; scratches show as dark lines.

## Folders

| Folder | Content |
|---|---|
| `rig/` | The printed parts: `turntable.py` and `holder.py` make the STL files in `rig/stl/`. |
| `capture/` | Runs on the Raspberry Pi: turns the record and takes the photos. |
| `analysis/` | Runs on a laptop: merges the photos, compares two scans, detects scratches. |
| `scans/` | Records of the four scans in the report: settings, merged pictures, detections. |
| `report/` | LaTeX source of the report. |

## Rig

Parts: Raspberry Pi 5, Camera Module 3 Wide, NEMA17 stepper motor (5 mm D-shaft), A4988 driver, 12 V supply,
M3 screws and an M3 threaded rod (about 300 mm).

Print the files in `rig/stl/` without supports. To change a size, edit the values at the top of `turntable.py`
or `holder.py` and run the file again (`pip install "manifold3d<4" numpy`).

| Part | Note |
|---|---|
| `platter.stl` | Sits on the motor shaft. Matte black filament. |
| `stand.stl` | Holds the motor. Print with the plate on the bed, then turn it over. |
| `cap.stl` | Holds the record down and covers the label. The numbered marks on top help the merge. |
| `adapter.stl` | Only for singles with the big 38 mm hole, in place of the cap. |
| `holder_*.stl` | Camera holder: base, column blocks, arm and camera plate. Lens to record = column height − 105 mm. |
| `fit_test.stl` | Small test print to find the clearances of your printer. |

For the scans in the report the camera was 9 cm above the record and 32.5 mm from the centre pin, so it saw the
cap and about half of the record.

Wiring of the A4988 driver (GPIO numbers are set in `capture/hardware.py`):

| Driver pin | Connect to |
|---|---|
| VMOT, GND (motor side) | 12 V supply, with a 100 µF capacitor across them |
| 1A, 1B / 2A, 2B | the two coils of the motor |
| STEP | GPIO 20 |
| DIR | GPIO 21 |
| ENABLE | GPIO 16 |
| MS1, MS2, MS3 | GPIO 5, 6, 13 |
| RESET and SLEEP | Pi 3.3 V |
| VDD | Pi 3.3 V |
| GND (logic side) | Pi GND |

Set the driver's current limit before you connect the motor.

## Scan

On the Pi (Raspberry Pi OS; Picamera2, gpiozero and NumPy come with it), in `capture/`:

```
python3 focus_sweep.py 4 10 0.25                    # find the lens position
python3 capture.py NAME 72 EXPOSURE_US 1.0 LENS 20  # 72 stops of 5°, 20 more past the full turn
python3 capture.py NAME like EARLIER_SCAN           # repeat an earlier scan with the same settings
```

The report used 45 ms (case A) and 90 ms (case B) exposure, gain 1.0 and lens position 6.25. Each scan goes to
`~/scans/<date>_<NAME>/` with its photos, `settings.json` and `steps.csv`.

## Merge and detect

On a laptop (`pip install -r requirements.txt`), in `analysis/`:

```
python merge_scan.py CLEAN_SCAN A
python merge_scan.py SCRATCHED_SCAN A
python compare_scans.py CLEAN_SCAN SCRATCHED_SCAN A
jupyter notebook detect_scratches.ipynb
```

`merge_scan.py` copies the scan from the Pi (SSH host `vinyl-pi`, set in `turntable_scan.py`) into `data/`, or
uses the copy that is already there. Use `B` in place of `A` for case B. The names of the scans to compare are at
the top of the notebook.

| File | What it does |
|---|---|
| `turntable_scan.py` | Finds the real angle of every photo from SIFT matches and merges the photos. |
| `merge_scan.py` | Merges one scan from the command line. |
| `compare_scans.py` | Turns the scratched merge onto the clean merge and shows the difference. |
| `vinyl_scratch.py` | The scratch detector (oriented line filter). |
| `detect_scratches.ipynb` | Runs the detector on all four merges and counts the new detections. |
| `make_record.py` | Copies the small files of a scan into `scans/`. |

## Results

Each folder in `scans/` holds the settings of the scan (`settings.json`, `steps.csv`), the measured motion and
the fit of the merge (`scan_summary.json`), the first raw photo, the merge (`merged.jpg`) and the detections
(`detections.jpg`, `candidates.csv`). The two scratched scans also hold the comparison with the clean scan
(`compare.jpg`, `compare.json`) and the new detections (`new_scratches.jpg`, `new_scratches.csv`).

The raw photos (about 0.5 GB) are not in this repository.

The counts in the report come from the run recorded in `scans/`. A second run of the whole pipeline on another
machine (OpenCV 4.14, NumPy 2.5, SciPy 1.18, scikit-image 0.26) found every detection that lies on a scratch
again; the number of other detections differed by one or two per case.

Parts of the code were written with the help of an AI coding assistant (Claude Code); the report describes how.
