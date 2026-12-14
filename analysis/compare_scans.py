"""Compare a before and an after scan of the same record and case: align the two merges and show what is new.

    python compare_scans.py BEFORE AFTER A|B [--match-radius]

Both scans must have been merged with merge_scan.py (same case). The record goes back onto the platter at another
angle, so the after merge is turned onto the before merge. The turn is found on the cap and label, which look the
same in both scans (turn_from_cap). The radius is mapped through the two calibrations: the same camera saw both
scans, so a photo pixel is the same point of the record in both.

The difference: both merges divided by their local mean, then after minus before, with the sign set so that new
damage is positive in both cases. Writes into the AFTER scan folder:
  compare_case{X}.png       before | after, aligned | difference (new damage red, things gone blue)
  compare_case{X}_new.png   the difference at full resolution
  compare_case{X}.json      the turn and the radial mapping"""
import json
import sys
import cv2
import numpy as np
import turntable_scan as ts


def load(name, case):
    f = ts.DATA / name
    r0, mpp, rim = np.load(f / f"_merged_case{case}_meta.npy")
    return f, ts.Merge(np.load(f / f"_merged_case{case}.npy"), float(r0), float(mpp), float(rim))


def common_rows(mb, ma):
    """Both merges cut to the radius range they share (rows by mm). Returns (Ub, Ua, r0_mm)."""
    mpp = mb.mm_per_px
    r0 = max(mb.r0_mm, ma.r0_mm)
    n = min(int((mb.r0_mm + mb.unrolled.shape[0] * mpp - r0) / mpp), int((ma.r0_mm + ma.unrolled.shape[0] * mpp - r0) / mpp))
    return (mb.unrolled[int(round((r0 - mb.r0_mm) / mpp)):][:n], ma.unrolled[int(round((r0 - ma.r0_mm) / mpp)):][:n], r0)


def align(mb, ma, turn_deg, a_r, b_r):
    """The after merge on the before merge's grid: turned back by turn_deg (a shift of the columns) and its radius
    mapped by r_after = a_r * r_before + b_r. Returns (Ub, Ua, r0_mm) on the shared rows."""
    Ub, Ua, r0 = common_rows(mb, ma)
    Ua = np.roll(Ua, -int(round(turn_deg / 360 * ma.n_angles)), axis=1)
    return Ub, rows_at(Ua, (a_r * (r0 + np.arange(len(Ub)) * mb.mm_per_px) + b_r - r0) / mb.mm_per_px), r0


def aligned(before, after, case):
    """For a pair compared already: both merges on the before merge's grid, with the turn and radius mapping from
    compare_case{X}.json. Returns (Ub, Ua, r0_mm, mm per px, rim_mm, groove band (mm, both scans))."""
    _, mb = load(before, case)
    fa, ma = load(after, case)
    c = json.loads((fa / f"compare_case{case}.json").read_text())
    Ub, Ua, r0 = align(mb, ma, c["turn_deg"], *c["radius_after_vs_before"])
    return Ub, Ua, r0, mb.mm_per_px, mb.rim_mm, tuple(c["groove_band_mm"])


def detail(U, sigma=20):
    ok = np.isfinite(U)
    f = np.where(ok, U, 0).astype(np.float32)
    num = cv2.GaussianBlur(f, (0, 0), sigma); den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
    return np.where(ok, f - num / np.maximum(den, 1e-3), 0).astype(np.float32)


def turn_from_cap(before, after, step=6):
    """The turn between the two merges, from the cap and label. Photo 0 of the before scan is matched (SIFT, inside
    0.45 × the rim radius) against every step-th photo of the after scan and the best photo's neighbours; the
    remaining rotation is measured in the before scan's plane. Returns (turn in degrees, matches, ...)."""
    scans, cals = [], []
    for name in (before, after):
        sc = ts.load(ts.DATA / name); mk = ts.record_mask(sc)
        scans.append(sc); cals.append(ts.calibrate(sc, *ts.match(sc, mk), mk))
    (sb, sa), (cb, ca) = scans, cals
    h, w = sb.gray(0).shape
    yy, xx = np.mgrid[0:h:4, 0:w:4]
    Xp = cb.camera_plane(np.c_[xx.ravel().astype(float), yy.ravel().astype(float)])
    centre = (np.hypot(Xp[:, 0], Xp[:, 1]) < 0.45 * cb.rim_units).reshape(xx.shape)
    mask = cv2.resize(centre.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    sift = cv2.SIFT_create(8000); bf = cv2.BFMatcher()
    kb, db = sift.detectAndCompute(sb.gray(0), mask); pb = np.float32([k.pt for k in kb])

    def try_photo(k):
        ka, da = sift.detectAndCompute(sa.gray(k), mask)
        if da is None or len(ka) < 10:
            return 0, None
        pa = np.float32([q.pt for q in ka])
        m = [x for x, y in bf.knnMatch(db, da, k=2) if x.distance < 0.75 * y.distance]
        if len(m) < 20:
            return len(m), None
        ub, ua = pb[[x.queryIdx for x in m]], pa[[x.trainIdx for x in m]]
        _, inl = cv2.estimateAffinePartial2D(ub, ua, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        inl = inl.ravel().astype(bool)
        Xb, Xk = cb.camera_plane(ub[inl].astype(float)), cb.camera_plane(ua[inl].astype(float))
        rho = np.arctan2((Xb[:, 0] * Xk[:, 1] - Xb[:, 1] * Xk[:, 0]).sum(), (Xb * Xk).sum())
        return int(inl.sum()), rho
    coarse = {k: try_photo(k) for k in range(0, sa.n, step)}
    k0 = max(coarse, key=lambda k: coarse[k][0])
    fine = {k: try_photo(k) for k in range(max(k0 - step + 1, 0), min(k0 + step, sa.n))}
    k = max(fine, key=lambda k: fine[k][0])
    n_match, rho = fine[k]
    u = np.c_[xx.ravel(), yy.ravel()].astype(float)[::50]
    Xa, Xb = ca.camera_plane(u), cb.camera_plane(u)
    psi = np.arctan2((Xb[:, 0] * Xa[:, 1] - Xb[:, 1] * Xa[:, 0]).sum(), (Xb * Xa).sum())
    turn = np.degrees(rho - ca.theta[k] + psi)
    return float((turn + 180) % 360 - 180), n_match, k, cb, ca, (h, w)


def rows_at(U, rows):
    """U at fractional rows (linear between two rows, NaN outside), all columns."""
    i0 = np.floor(rows).astype(int)
    w = (rows - i0)[:, None].astype(np.float32)
    inside = (i0 >= 0) & (i0 + 1 < U.shape[0])
    i0 = np.clip(i0, 0, U.shape[0] - 2)
    out = U[i0] * (1 - w) + U[i0 + 1] * w
    out[~inside] = np.nan
    return out.astype(np.float32)


def main():
    before, after, case = sys.argv[1], sys.argv[2], sys.argv[3].upper()
    fb, mb = load(before, case)
    fa, ma = load(after, case)
    assert abs(mb.mm_per_px - ma.mm_per_px) < 1e-9 and mb.n_angles == ma.n_angles, "the merges use different grids"
    mpp = mb.mm_per_px
    Ub, Ua, r0 = common_rows(mb, ma)
    n = len(Ub)
    rows = slice(int((55 - r0) / mpp), int((85 - r0) / mpp))          # the groove band
    # turn: the column shift of the phase correlation, as a check only (the turn from the cap is used)
    (dx, _), response = cv2.phaseCorrelate(detail(Ub[rows]), detail(Ua[rows]))
    corr_deg = (dx / ma.n_angles * 360 + 180) % 360 - 180
    cap_deg, n_cap, k_cap, cb, ca, (h, w) = turn_from_cap(before, after)
    print(f"turn from the cap: {cap_deg:+.2f}° ({n_cap} matches, after photo {k_cap}); from the groove band: "
          f"{corr_deg:+.2f}° (correlation peak {response:.3f})", flush=True)
    turn_deg = cap_deg                     # the cap is the same in both scans; the groove band changes (dust, scratches)
    # --match-radius: the ring structure (label edge, smooth bands, rim) as a profile over the radius, matched
    # within ±2 mm, once in the inner and once in the outer half
    def offset(lo_mm, hi_mm, max_mm=2.0):
        a = slice(int((lo_mm - r0) / mpp), int((hi_mm - r0) / mpp))
        pb, pa = (np.gradient(np.nan_to_num(np.nanmedian(U[a], axis=1))) for U in (Ub, Ua))
        m = int(max_mm / mpp)
        scores = [np.dot(pb[m:-m], np.roll(pa, -k)[m:-m]) for k in range(-m, m + 1)]
        return (int(np.argmax(scores)) - m), ((lo_mm + hi_mm) / 2 - r0) / mpp
    # radius: the same camera saw both scans, so the same photo pixel is the same point of the record in both.
    # Each merge has its own mm scale, so the after merge's radius is mapped onto the before merge's:
    # r_after = a * r_before + b, fitted where the grooves are (40-86 mm)
    yy, xx = np.mgrid[0:h:16, 0:w:16]
    u = np.c_[xx.ravel(), yy.ravel()].astype(float)
    rb_mm = np.hypot(*cb.camera_plane(u).T) * cb.mm_per_unit
    ra_mm = np.hypot(*ca.camera_plane(u).T) * ca.mm_per_unit
    use = (rb_mm > 40) & (rb_mm < 86)
    a_r, b_r = np.polyfit(rb_mm[use], ra_mm[use], 1)
    _, Ua, _ = align(mb, ma, turn_deg, a_r, b_r)
    print(f"radius: after = {a_r:.4f} × before {b_r:+.2f} mm (from the two calibrations, same camera)", flush=True)
    if "--match-radius" in sys.argv:
        (k_in, row_in), (k_out, row_out) = offset(40, 62), offset(66, 88)
    else:
        # default: the mapping from the calibrations only
        k_in = k_out = 0; row_in, row_out = 0.0, 1.0
    scale = 1 + (k_out - k_in) / (row_out - row_in)                    # after row = scale * before row + shift
    shift = k_in - (scale - 1) * row_in
    Ua = rows_at(Ua, scale * np.arange(n) + shift)
    if "--match-radius" in sys.argv:
        print(f"profile match: radial offset {k_in * mpp * 1000:+.0f} µm inside, {k_out * mpp * 1000:+.0f} µm outside "
              f"(scale {scale:.4f})", flush=True)
    nb, na = ts.flat(Ub, 40), ts.flat(Ua, 40)
    diff = (na - nb) * (1 if case == "A" else -1)                     # new damage positive in both cases
    out = {"before": before, "after": after, "case": case, "turn_deg": turn_deg, "cap_matches": n_cap,
           "radius_after_vs_before": [float(a_r), float(b_r)],
           "turn_groove_band_deg": corr_deg, "groove_band_peak": float(response),
           "radial_offset_um": {"inner": k_in * mpp * 1000, "outer": k_out * mpp * 1000}, "radial_scale": scale}
    # groove band where both merges have grooves, in the before merge's mm (the after band mapped back through r_a)
    band_b, band_a = ts.groove_band(mb), ts.groove_band(ma)
    band = (max(band_b[0], (band_a[0] - b_r) / a_r), min(band_b[1], (band_a[1] - b_r) / a_r))
    out["groove_band_mm"] = [round(band[0], 2), round(band[1], 2)]
    (fa / f"compare_case{case}.json").write_text(json.dumps(out, indent=1))

    def disc(U):
        return ts.Merge(U, r0, mpp, mb.rim_mm).disc(fill=np.nan)

    def stretch(d, q=(1, 99.7)):
        lo, hi = np.nanpercentile(d, q)
        return (np.clip((np.nan_to_num(d, nan=lo) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    db, da, dd = disc(nb), disc(na), disc(diff)
    s = np.nanpercentile(np.abs(dd), 99.5)
    new = (np.clip(np.nan_to_num(dd) / s, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(fa / f"compare_case{case}_new.png"), new)
    col = np.zeros(dd.shape + (3,), np.uint8)
    col[..., 2] = new                                                  # red: new
    col[..., 0] = (np.clip(-np.nan_to_num(dd) / s, 0, 1) * 255).astype(np.uint8)   # blue: gone (dust, moved)
    small = lambda im: cv2.resize(im, (2000, 2000), interpolation=cv2.INTER_AREA)
    panel = np.hstack([cv2.cvtColor(small(stretch(db)), cv2.COLOR_GRAY2BGR), cv2.cvtColor(small(stretch(da)), cv2.COLOR_GRAY2BGR), small(col)])
    for i, t in enumerate(("before", "after (aligned)", "new: red, gone: blue")):
        cv2.putText(panel, t, (40 + 2000 * i, 90), 0, 2.5, (0, 255, 255), 5)
    cv2.imwrite(str(fa / f"compare_case{case}.png"), panel)
    print("wrote", fa / f"compare_case{case}.png", flush=True)


if __name__ == "__main__":
    main()
