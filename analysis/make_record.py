"""Copy the small files of one scan from data/SCAN/ into scans/SCAN/, the part of a scan that is kept in git.

    python make_record.py SCAN [DEST]

Settings, motor steps, summary, detections, the first raw photo, and the merge and result pictures as JPEG."""
import shutil
import sys
from pathlib import Path
import cv2
import turntable_scan as ts


def main():
    name = sys.argv[1]
    src = ts.DATA / name
    dst = (Path(sys.argv[2]) if len(sys.argv) > 2 else ts.ROOT / "scans") / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("settings.json", "steps.csv", "scan_summary.json", "candidates.csv", "new_scratches.csv"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    for f in src.glob("compare_case?.json"):
        shutil.copy(f, dst / "compare.json")
    shutil.copy(src / "000.jpg", dst / "photo_000.jpg")
    merged = next((src / f for f in ("merged_caseA_disc.png", "merged_caseB_disc.png", "merged_disc.png") if (src / f).exists()), None)
    if merged:
        m = cv2.imread(str(merged), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(dst / "merged.jpg"), cv2.resize(m, (2048, 2048), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for f in ("detections", "new_scratches"):
        if (src / f"{f}.png").exists():
            cv2.imwrite(str(dst / f"{f}.jpg"), cv2.imread(str(src / f"{f}.png")), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for comp in src.glob("compare_case?.png"):
        c = cv2.imread(str(comp))
        cv2.imwrite(str(dst / "compare.jpg"), cv2.resize(c, (6000, int(6000 * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(dst, sorted((p.name, round(p.stat().st_size / 1e6, 2)) for p in dst.iterdir()))


if __name__ == "__main__":
    main()
