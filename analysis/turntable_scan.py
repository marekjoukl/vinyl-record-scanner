"""Merge a turntable scan (capture/capture.py) into one picture of the record.

The camera is fixed and the record turns in stops. The motor angle is used only as a first guess. Neighbouring
photos are matched with SIFT, and one model is fitted to all matches:

    observed pixel u --lens--> undistorted x = c + (u - c)(1 + k1 (r^2 - 0.36) + k2 (r^4 - 0.36^2)),  r = |u - c| / norm
    x = A · T_k · Rot(theta_k) · X          X: point of the record (photo 0's frame), origin = rotation centre

- A: the record plane seen from the camera (tilt, position of the rotation centre);
- T_k: a small wobble of the record per photo (height change and tilt);
- theta_k: the real angle of each photo. Photos one turn apart tie the angles together and close the loop.
Gauge: theta_0 = 0, T_0 = I, A[0,0] = 1, A[1,0] = 0. The lens term is pinned at r = 0.6.

The scale in mm comes from the record's rim (outermost radius of the record mask) and the nominal 7-inch radius."""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PI = "vinyl-pi"                               # ssh host (see ~/.ssh/config)
PI_SCANS = "scans"
RECORD_RADIUS_MM = 87.5                       # 7-inch single
STEPS_PER_TURN = 3200                         # NEMA17, 1/16 microsteps


# --- scan folder -----------------------------------------------------------------------------------------------

@dataclass
class Scan:
    folder: Path
    motor_deg: np.ndarray                     # commanded angle per photo (first guess only)

    @property
    def n(self):
        return len(self.motor_deg)

    def gray(self, k):
        return cv2.imread(str(self.folder / f"{k:03d}.jpg"), cv2.IMREAD_GRAYSCALE)

    def colour(self, k):
        return cv2.imread(str(self.folder / f"{k:03d}.jpg"))


def pull(name, dest=DATA):
    """Copy a scan folder from the Pi (only new files); returns the local folder. If the Pi cannot be reached,
    the copy already on the laptop is used."""
    out = Path(dest) / name
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(["rsync", "-a", "--timeout=20", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
                           f"{PI}:{PI_SCANS}/{name}/", f"{out}/"]).returncode == 0
    if not done:
        if not (out / "steps.csv").exists():
            raise RuntimeError(f"could not copy {name} from the Pi, and there is no copy in {out}")
        print(f"Pi not reachable: using the copy in {out}")
    return out


def load(folder):
    folder = Path(folder)
    rows = np.genfromtxt(folder / "steps.csv", delimiter=",", names=True)
    return Scan(folder, rows["motor_step"] * 360.0 / STEPS_PER_TURN)


def record_mask(scan):
    """Where the camera sees the record: pixels that change over 30° steps (the background stays still), minus the
    red label (with a margin) and its edge. Fixed for the whole scan, because the camera does not move."""
    ks = [int(np.argmin(np.abs(scan.motor_deg - a))) for a in (0, 30, 60, 90)]
    stack = np.stack([cv2.GaussianBlur(scan.gray(k), (0, 0), 4).astype(np.float32) for k in ks])
    moving = (cv2.GaussianBlur(stack.std(axis=0), (0, 0), 25) > 4).astype(np.uint8)
    hsv = cv2.cvtColor(scan.colour(0), cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 15) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 100)).astype(np.uint8)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)))
    label = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) if nl > 1 else red * 0
    return cv2.erode(moving * (1 - cv2.dilate(label, np.ones((61, 61), np.uint8))), np.ones((31, 31), np.uint8))


# --- matching ------------------------------------------------------------------------------------------------

def match(scan, mask, n_features=12000, verbose=True):
    """SIFT matches (RANSAC inliers) between photos 1-3 stops apart, one ~30° pair for the start values, and pairs
    about one turn apart (loop). Cached in the scan folder. Returns (pairs, points), points[i] = (m, 4) ua|ub."""
    cache = scan.folder / "_matches.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return [tuple(p) for p in z["pairs"]], [q.astype(np.float64) for q in z["pts"]]
    t0 = time.time()
    sift = cv2.SIFT_create(n_features)
    feats = []
    for k in range(scan.n):
        kp, d = sift.detectAndCompute(scan.gray(k), mask)
        feats.append((np.float32([p.pt for p in kp]), d))
    m = scan.motor_deg
    want = [(k, k + s) for s in (1, 2, 3) for k in range(scan.n - s)]
    want += [(0, int(np.argmin(np.abs(m - d)))) for d in (20, 30)]
    for a in range(scan.n):                       # one turn apart, motor guess ± 45°
        for b in range(a + 4, scan.n):
            if abs(m[b] - m[a] - 360) < 45 and m[a] < 60:
                want.append((a, b))
    bf = cv2.BFMatcher()
    pairs, pts = [], []
    for a, b in dict.fromkeys(want):
        (pa, da), (pb, db) = feats[a], feats[b]
        mm = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.8 * y.distance]
        if len(mm) < 30:
            continue
        ua = pa[[x.queryIdx for x in mm]]; ub = pb[[x.trainIdx for x in mm]]
        _, inl = cv2.findHomography(ua, ub, cv2.RANSAC, 3.0)
        inl = inl.ravel().astype(bool)
        if inl.sum() >= 30:
            pairs.append((a, b)); pts.append(np.hstack([ua[inl], ub[inl]]))
    np.savez(cache, pairs=np.array(pairs), pts=np.array(pts, dtype=object))
    if verbose:
        print(f"matched {len(pairs)} pairs, {sum(len(q) for q in pts)} points, {time.time() - t0:.0f} s")
    return pairs, [q.astype(np.float64) for q in pts]


# --- self-calibration ------------------------------------------------------------------------------------------

@dataclass
class Calibration:
    A: np.ndarray            # 3x3, record plane -> undistorted image
    k1: float
    k2: float
    lens_c: np.ndarray       # lens centre (px)
    norm: float              # radius normalisation of the lens model (px)
    theta: np.ndarray        # rad, per photo; theta_0 = 0
    wobble: np.ndarray       # (n, 3): height change s, tilt g, h per photo
    rim_units: float         # record radius in plane units
    residual_px: tuple       # (median, 90 %) on all matches

    @property
    def mm_per_unit(self):
        return RECORD_RADIUS_MM / self.rim_units

    @property
    def turn_deg(self):
        """Total turn from photo 0 to the last photo."""
        return float(np.degrees(abs(self.theta[-1])))

    def undistort(self, u):
        d = u - self.lens_c
        r2 = (d ** 2).sum(-1, keepdims=True) / self.norm ** 2
        return self.lens_c + d * (1 + self.k1 * (r2 - 0.36) + self.k2 * (r2 ** 2 - 0.1296))

    def distort(self, x):
        u = x.copy()
        for _ in range(8):                        # fixed point of u = c + (x - c) / f(r(u)); the lens term is small
            d = u - self.lens_c
            r2 = (d ** 2).sum(-1, keepdims=True) / self.norm ** 2
            u = self.lens_c + (x - self.lens_c) / (1 + self.k1 * (r2 - 0.36) + self.k2 * (r2 ** 2 - 0.1296))
        return u

    def camera_plane(self, u):
        """Observed pixels (m, 2) -> camera-plane coordinates (m, 2) of photo 0 (no wobble)."""
        X = np.c_[self.undistort(u), np.ones(len(u))] @ np.linalg.inv(self.A).T
        return X[:, :2] / X[:, 2:]

    def to_photo(self, k, X0, X1):
        """Camera-plane points (arrays X0, X1, any shape) of photo k -> observed pixel coordinates (..., 2)."""
        s, g, h = self.wobble[k]
        Y0, Y1, Y2 = (1 + s) * X0, (1 + s) * X1, g * X0 + h * X1 + 1
        A = self.A
        x = np.stack([A[0, 0] * Y0 + A[0, 1] * Y1 + A[0, 2] * Y2, A[1, 0] * Y0 + A[1, 1] * Y1 + A[1, 2] * Y2], -1)
        return self.distort(x / (A[2, 0] * Y0 + A[2, 1] * Y1 + A[2, 2] * Y2)[..., None])


def _rectification_from_rotation(H):
    """A homography of a turning plane seen by a fixed camera is a rotation in disguise, H = A·Rot·A⁻¹: the real
    eigenvector is the image of the centre, the complex pair the images of the circular points, which fix the
    correction to a top view."""
    w, V = np.linalg.eig(H / np.cbrt(np.linalg.det(H)))
    kr = int(np.argmin(np.abs(w.imag)))
    kc = [k for k in range(3) if k != kr][0]
    I = V[:, kc]
    C = np.real(np.outer(I, I.conj()) + np.outer(I.conj(), I))
    e, U = np.linalg.eigh(C)
    order = np.argsort(-np.abs(e))
    e, U = e[order], U[:, order]
    R = np.diag([1 / np.sqrt(abs(e[0])), 1 / np.sqrt(abs(e[1])), 1.0]) @ U.T
    c = V[:, kr].real
    return R, c / c[2]


def _start_A(pairs, pts, scan):
    """Plane -> image homography from the widest matched pair with photo 0 (aim: ~30°; a larger turn gives a better
    start, but far-apart photos may not match), in the gauge A[0,0] = 1, A[1,0] = 0."""
    ks = [b for a, b in pairs if a == 0 and scan.motor_deg[b] < 60]
    q = pts[pairs.index((0, max(ks, key=lambda b: scan.motor_deg[b])))]
    H, _ = cv2.findHomography(q[:, :2], q[:, 2:], cv2.RANSAC, 3.0)
    Rr, c_img = _rectification_from_rotation(H)
    cr = Rr @ c_img; cr = cr / cr[2]
    A = np.linalg.inv(Rr) @ np.array([[1, 0, cr[0]], [0, 1, cr[1]], [0, 0, 1.0]])
    A = A / A[2, 2]
    phi = np.arctan2(-A[1, 0], A[1, 1])
    A[:, :2] = A[:, :2] @ np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    A[:, :2] /= A[0, 0]
    return A


def _upright(cal):
    """The top view found from the rotation cannot tell the record from its mirror image. A photo taken from above
    is never mirrored, so if the plane -> image map turns the plane over, its y axis is flipped:
    A -> A·F, theta -> -theta, wobble tilt h -> -h (F = diag(1, -1, 1))."""
    X0 = np.array([0.0, 0.8 * cal.rim_units if cal.rim_units > 1 else 1000.0])
    e = 1e-3 * max(abs(X0[1]), 1.0)

    def f(X):
        v = cal.A @ np.array([X[0], X[1], 1.0])
        return v[:2] / v[2]
    J = np.c_[(f(X0 + [e, 0]) - f(X0 - [e, 0])) / (2 * e), (f(X0 + [0, e]) - f(X0 - [0, e])) / (2 * e)]
    if np.linalg.det(J) < 0:
        cal.A = cal.A @ np.diag([1.0, -1.0, 1.0])
        cal.theta = -cal.theta
        cal.wobble = cal.wobble * np.array([1.0, 1.0, -1.0])
    return cal


def calibrate(scan, pairs, pts, mask, per_pair=250, verbose=True, seed=0):
    """Fit the model (module header) to the matches. Cached in the scan folder."""
    cache = scan.folder / "_calibration.npz"
    if cache.exists():
        z = np.load(cache)
        return _upright(Calibration(z["A"], float(z["k1"]), float(z["k2"]), z["lens_c"], float(z["norm"]), z["theta"],
                                    z["wobble"], float(z["rim_units"]), tuple(z["residual_px"])))
    t0 = time.time()
    n = scan.n
    h, w = mask.shape
    lens_c0 = np.array([w / 2, h / 2]); norm = w / 2
    A0 = _start_A(pairs, pts, scan)

    def angle_between(A, ua, ub):              # Procrustes rotation of the plane points about the origin
        Ai = np.linalg.inv(A)
        Xa = np.c_[ua, np.ones(len(ua))] @ Ai.T; Xa = Xa[:, :2] / Xa[:, 2:]
        Xb = np.c_[ub, np.ones(len(ub))] @ Ai.T; Xb = Xb[:, :2] / Xb[:, 2:]
        return np.arctan2((Xa[:, 0] * Xb[:, 1] - Xa[:, 1] * Xb[:, 0]).sum(), (Xa * Xb).sum())

    th0 = np.zeros(n)
    # start angles chained over neighbours; if a neighbour pair has no matches, the step comes from the
    # pair two apart, or else from the motor
    index = {p: i for i, p in enumerate(pairs)}
    for k in range(n - 1):
        if (k, k + 1) in index:
            q = pts[index[(k, k + 1)]]
            th0[k + 1] = th0[k] + angle_between(A0, q[:, :2], q[:, 2:])
        elif k > 0 and (k - 1, k + 1) in index:
            q = pts[index[(k - 1, k + 1)]]
            th0[k + 1] = th0[k - 1] + angle_between(A0, q[:, :2], q[:, 2:])
        else:
            sense = np.sign(th0[k] - th0[0]) if k > 0 else 1.0
            th0[k + 1] = th0[k] + sense * np.radians(scan.motor_deg[k + 1] - scan.motor_deg[k])

    rng = np.random.default_rng(seed)
    sel = [q[rng.choice(len(q), min(len(q), per_pair), replace=False)] for q in pts]
    ia = np.concatenate([[a] * len(q) for (a, b), q in zip(pairs, sel)])
    ib = np.concatenate([[b] * len(q) for (a, b), q in zip(pairs, sel)])
    UA = np.concatenate([q[:, :2] for q in sel]); UB = np.concatenate([q[:, 2:] for q in sel])
    NG = 10                                    # A (6), k1, k2, lens centre (2)

    def unpack(p):
        A = np.array([[1.0, p[0], p[1]], [0.0, p[2], p[3]], [p[4], p[5], 1.0]])
        th = np.concatenate([[0.0], p[NG:NG + n - 1]])
        wb = np.vstack([[0, 0, 0], p[NG + n - 1:].reshape(n - 1, 3)])
        return A, p[6], p[7], p[8:10], th, wb

    def residuals(p, UA=UA, UB=UB, ia=ia, ib=ib):
        A, k1, k2, c, th, wb = unpack(p)
        cal = Calibration(A, k1, k2, c, norm, th, wb, 1.0, (0, 0))
        xa, xb = cal.undistort(UA), cal.undistort(UB)
        X = np.c_[xa, np.ones(len(xa))] @ np.linalg.inv(A).T
        s, g, hh = wb[ia, 0], wb[ia, 1], wb[ia, 2]                      # undo photo a's wobble
        x0, x1 = X[:, 0] / (1 + s), X[:, 1] / (1 + s)
        X = np.c_[x0, x1, X[:, 2] - g * x0 - hh * x1]
        d = th[ib] - th[ia]
        cs, sn = np.cos(d), np.sin(d)
        X = np.c_[cs * X[:, 0] - sn * X[:, 1], sn * X[:, 0] + cs * X[:, 1], X[:, 2]]
        s, g, hh = wb[ib, 0], wb[ib, 1], wb[ib, 2]                      # apply photo b's wobble
        X = np.c_[(1 + s) * X[:, 0], (1 + s) * X[:, 1], g * X[:, 0] + hh * X[:, 1] + X[:, 2]]
        y = X @ A.T
        return (y[:, :2] / y[:, 2:] - xb).ravel()

    S = lil_matrix((2 * len(UA), NG + 4 * (n - 1)), dtype=np.int8)
    S[:, :NG] = 1
    for r, (a, b) in enumerate(zip(ia, ib)):
        for k in (a, b):
            if k > 0:
                for col in (NG + k - 1, NG + n - 1 + 3 * (k - 1), NG + n + 3 * (k - 1), NG + n + 1 + 3 * (k - 1)):
                    S[2 * r, col] = 1; S[2 * r + 1, col] = 1
    S = S.tocsr()
    p0 = np.concatenate([[A0[0, 1], A0[0, 2], A0[1, 1], A0[1, 2], A0[2, 0], A0[2, 1], 0, 0, *lens_c0],
                         th0[1:], np.zeros(3 * (n - 1))])
    # stage 1: plane and angles only (lens and wobble held at their start values), stage 2: everything
    free = np.r_[np.ones(6, bool), np.zeros(4, bool), np.ones(n - 1, bool), np.zeros(3 * (n - 1), bool)]

    def res_free(q):
        p = p0.copy(); p[free] = q
        return residuals(p)

    s1 = least_squares(res_free, p0[free], jac_sparsity=S[:, free], loss="soft_l1", f_scale=2.0, x_scale="jac",
                       max_nfev=200)
    p1 = p0.copy(); p1[free] = s1.x
    s2 = least_squares(residuals, p1, jac_sparsity=S, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=400)
    A, k1, k2, c, th, wb = unpack(s2.x)

    # residuals on all matches
    e = np.concatenate([np.linalg.norm(residuals(s2.x, q[:, :2], q[:, 2:], np.full(len(q), a), np.full(len(q), b))
                                       .reshape(-1, 2), axis=1) for (a, b), q in zip(pairs, pts)])
    cal = Calibration(A, float(k1), float(k2), np.asarray(c), norm, th, wb, 1.0,
                      (float(np.median(e)), float(np.percentile(e, 90))))
    # rim: outermost radius of the record mask, in plane units
    ys, xs = np.nonzero(mask[::4, ::4])
    X = cal.camera_plane(np.c_[xs * 4.0, ys * 4.0])
    cal.rim_units = float(np.percentile(np.hypot(X[:, 0], X[:, 1]), 99.5))
    cal = _upright(cal)
    np.savez(cache, A=cal.A, k1=cal.k1, k2=cal.k2, lens_c=cal.lens_c, norm=cal.norm, theta=cal.theta,
             wobble=cal.wobble, rim_units=cal.rim_units, residual_px=np.array(cal.residual_px))
    if verbose:
        print(f"calibrated in {time.time() - t0:.0f} s: residual median {cal.residual_px[0]:.2f} px, "
              f"90 % {cal.residual_px[1]:.2f} px; turn {cal.turn_deg:.1f}° over {n - 1} stops; "
              f"{cal.mm_per_unit * 1000:.1f} µm per plane unit")
    return cal


# --- merge -----------------------------------------------------------------------------------------------------

@dataclass
class Merge:
    unrolled: np.ndarray     # (radius rows, angle columns), float32, NaN where no photo saw the record
    r0_mm: float             # radius of row 0
    mm_per_px: float         # row step; the column step is mm_per_px at the rim
    rim_mm: float

    @property
    def n_angles(self):
        return self.unrolled.shape[1]

    def disc(self, mm_per_px=None, fill=0.0):
        """The record as a disc (top view, centre in the middle), at mm_per_px (default: the merge's own). Bilinear:
        for a much smaller disc, make it at full size and shrink it with cv2.INTER_AREA, or fine lines alias."""
        mpp = mm_per_px or self.mm_per_px
        half = int(np.ceil(self.rim_mm * 1.02 / mpp))
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32) * mpp
        r = np.hypot(xx, yy); ph = np.mod(np.arctan2(yy, xx), 2 * np.pi)
        mr = ((r - self.r0_mm) / self.mm_per_px).astype(np.float32)
        mp = (ph / (2 * np.pi) * self.n_angles).astype(np.float32)
        src = np.nan_to_num(self.unrolled, nan=fill)
        src = np.hstack([src, src[:, :1]])                        # wrap at 360°
        return cv2.remap(src, mp, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def view_zone(scan, cal, mask, rel=0.75, min_half_deg=10.0, n_photos=8):
    """The part of the camera's view where the record is best lit (case B), as (centre, half width) in rad of
    camera-plane angle. Found from the mean of n_photos photos: brightness of the groove band per 2° of angle,
    and the run of angles around the brightest one that stays above rel × its brightness."""
    ys, xs = np.nonzero(mask[::8, ::8])
    ys, xs = ys * 8, xs * 8
    X = cal.camera_plane(np.c_[xs.astype(float), ys.astype(float)])
    rr, aa = np.hypot(X[:, 0], X[:, 1]), np.arctan2(X[:, 1], X[:, 0])
    band = (rr > 0.7 * cal.rim_units) & (rr < 0.97 * cal.rim_units)       # grooves, not the label or the rim
    ks = np.linspace(0, scan.n - 1, n_photos).astype(int)
    b = np.mean([scan.gray(k)[ys[band], xs[band]].astype(np.float32) for k in ks], axis=0)
    bins = np.arange(-np.pi, np.pi + 1e-9, np.radians(2))
    idx = np.clip(np.digitize(aa[band], bins) - 1, 0, len(bins) - 2)
    prof = np.array([b[idx == i].mean() if (idx == i).sum() > 20 else np.nan for i in range(len(bins) - 1)])
    seen = np.isfinite(prof)
    sm = np.convolve(np.r_[prof[-2:], np.nan_to_num(prof), prof[:2]], np.ones(5) / 5, mode="same")[2:-2]
    sm[~seen] = 0
    i0 = int(np.argmax(sm))
    lo = hi = i0
    n = len(sm)
    while sm[(lo - 1) % n] >= rel * sm[i0] and (i0 - lo) < n // 2:
        lo -= 1
    while sm[(hi + 1) % n] >= rel * sm[i0] and (hi - i0) < n // 2:
        hi += 1
    centre = bins[0] + (lo + hi + 1) / 2 * np.radians(2)
    half = max((hi - lo + 1) / 2 * np.radians(2), np.radians(min_half_deg))
    return float(np.angle(np.exp(1j * centre))), float(half)


def stripe_weight(scan, cal, mask, band_mm=(1.0, 12.0), peak_mm=3.0, stripe_share=0.7, n_photos=8, inner=0.52):
    """Case A (the lamp's reflection is a bright stripe on the record): weight per photo pixel by its distance from
    the stripe. The lamp and the camera stay still, so the stripe is in the same place in every photo: it is found
    once, as the part of the record brighter than stripe_share of the near-peak level in the mean of n_photos photos.
    The weight is 0 on the stripe and closer than band_mm[0], highest at peak_mm, 0 beyond band_mm[1], and squared.
    It covers the record's ring from `inner` × its radius to the rim. Returns (weight, stripe)."""
    from scipy import ndimage as ndi
    ks = np.linspace(0, scan.n - 1, n_photos).astype(int)
    mean = np.mean([scan.gray(k).astype(np.float32) for k in ks], axis=0)
    # The record's ring from the calibration, not the record mask: the middle of the stripe is white in every photo,
    # so it never changes and the mask (pixels that change) leaves it out, together with a margin beside it.
    h, w0 = mean.shape
    yy, xx = np.mgrid[0:h:4, 0:w0:4]
    Xp = cal.camera_plane(np.c_[xx.ravel().astype(float), yy.ravel().astype(float)])
    rr = (np.hypot(Xp[:, 0], Xp[:, 1]) / cal.rim_units).reshape(xx.shape)
    rec = cv2.resize(((rr > inner) & (rr < 0.99)).astype(np.uint8), (w0, h), interpolation=cv2.INTER_NEAREST) > 0
    smooth = ndi.gaussian_filter(mean, 2.0)
    peak = np.percentile(smooth[rec], 99.5)
    stripe = rec & (smooth > stripe_share * peak)
    lab, n = ndi.label(stripe)
    sizes = ndi.sum(stripe, lab, range(1, n + 1))
    stripe = np.isin(lab, 1 + np.nonzero(sizes >= 0.001 * rec.sum())[0])
    # mm per photo pixel at the stripe, from the calibration (the camera may be slanted: the scale is local)
    ys, xs = np.nonzero(stripe)
    u0 = np.array([[xs.mean(), ys.mean()]])
    X0 = cal.camera_plane(u0)[0]
    d = 0.01 * cal.rim_units
    u1 = cal.to_photo(0, np.array([X0[0] + d, X0[0]]), np.array([X0[1], X0[1] + d]))
    u00 = cal.to_photo(0, np.array([X0[0]]), np.array([X0[1]]))[0]
    mm_per_px = cal.mm_per_unit * d / np.mean(np.linalg.norm(u1 - u00, axis=1))
    dist = ndi.distance_transform_edt(~stripe) * mm_per_px
    low, high = band_mm
    w = np.clip(np.minimum((dist - low) / max(peak_mm - low, 1e-6), (high - dist) / max(high - peak_mm, 1e-6)), 0, 1) ** 2
    return (w * rec).astype(np.float32), stripe


def stripe_norm(scan, cal, stripe, weight, n_photos=16, bin_mm=0.25, n_radius=6):
    """Case A: the expected brightness of each photo pixel in the band beside the stripe, for photo_norm. Measured
    in the mean of n_photos photos as the median per distance bin (bin_mm), separately for each side of the stripe
    and for n_radius parts of the radius."""
    from scipy import ndimage as ndi
    ks = np.linspace(0, scan.n - 1, n_photos).astype(int)
    mean = np.mean([scan.gray(k).astype(np.float32) for k in ks], axis=0)
    band = weight > 0
    dist_px, (iy, ix) = ndi.distance_transform_edt(~stripe, return_indices=True)
    ys, xs = np.nonzero(band)
    # side: which side of the stripe the nearest stripe pixel is on, from the stripe's main direction
    sy, sx = np.nonzero(stripe)
    c = np.array([sx.mean(), sy.mean()]); _, _, v = np.linalg.svd(np.c_[sx - c[0], sy - c[1]], full_matrices=False)
    normal = np.array([-v[0, 1], v[0, 0]])
    side = ((np.c_[xs, ys] - np.c_[ix[ys, xs], iy[ys, xs]]) @ normal) > 0
    X = cal.camera_plane(np.c_[xs.astype(float), ys.astype(float)])
    rb = np.clip((np.hypot(X[:, 0], X[:, 1]) / cal.rim_units * n_radius).astype(int), 0, n_radius - 1)
    # mm per photo pixel at the stripe (as in stripe_weight; the camera may be slanted, so the scale is local)
    X0 = cal.camera_plane(c[None])[0]
    d = 0.01 * cal.rim_units
    u1 = cal.to_photo(0, np.array([X0[0] + d, X0[0]]), np.array([X0[1], X0[1] + d]))
    u00 = cal.to_photo(0, np.array([X0[0]]), np.array([X0[1]]))[0]
    mm_per_px = cal.mm_per_unit * d / np.mean(np.linalg.norm(u1 - u00, axis=1))
    db = (dist_px[ys, xs] * mm_per_px / bin_mm).astype(int)
    key = (side.astype(int) * n_radius + rb) * 100000 + db
    vals = mean[ys, xs]
    order = np.argsort(key); key, vals = key[order], vals[order]
    uk, start = np.unique(key, return_index=True)
    med = np.array([np.median(vals[a:b]) for a, b in zip(start, np.r_[start[1:], len(vals)])])
    norm = np.zeros(mean.shape, np.float32)
    norm[ys[order], xs[order]] = np.repeat(med, np.diff(np.r_[start, len(vals)]))
    return cv2.GaussianBlur(norm, (0, 0), 1.0)


def merge(scan, cal, mask, mm_per_px=0.035, view_sigma=0.22, feather_px=60, zone=None, saturated=250,
          photo_weight=None, photo_norm=None, ks=None, flatten_px=None, drop_brightest=False, colour=False,
          verbose=True):
    """Join all photos on one (radius × angle) grid of the record, in mm. Each record point is taken from every
    photo that sees it, weighted toward one part of the camera's view (gaussian, sigma = view_sigma × that part's
    angular width), so the lighting is the same for every point.
    - zone None: the best-lit sector of the view (view_zone) if the camera sees most of the ring, else the whole view.
    - zone (centre_deg, half_width_deg): a sector of camera-plane angle, set by hand.
    - photo_weight (an image the size of a photo, e.g. stripe_weight for case A): that weight per photo pixel
      instead of the view sector.
    - ks: merge only these photos; default all.
    - flatten_px: divide each photo by its local mean brightness (Gaussian, this sigma in photo px).
    - photo_norm (an image the size of a photo, e.g. from stripe_norm): divide every photo by it.
    - drop_brightest: leave out the brightest contribution at each point when at least 3 photos saw it.
    Pixels at or above `saturated` get no weight. The mask is feathered (feather_px)."""
    t0 = time.time()
    ys, xs = np.nonzero(mask[::8, ::8])
    X = cal.camera_plane(np.c_[xs * 8.0, ys * 8.0])
    rr, aa = np.hypot(X[:, 0], X[:, 1]), np.arctan2(X[:, 1], X[:, 0])
    a_mid = np.arctan2(np.median(np.sin(aa)), np.median(np.cos(aa)))
    da = np.angle(np.exp(1j * (aa - a_mid)))
    a_lo, a_hi = np.percentile(da, 1), np.percentile(da, 99)
    if photo_weight is not None:                          # case A: only where the band beside the stripe is
        ys, xs = np.nonzero(photo_weight[::8, ::8] > 0)
        Xw = cal.camera_plane(np.c_[xs * 8.0, ys * 8.0])
        aw = np.arctan2(Xw[:, 1], Xw[:, 0])
        a_mid = np.arctan2(np.median(np.sin(aw)), np.median(np.cos(aw)))
        dw = np.angle(np.exp(1j * (aw - a_mid)))
        a_lo, a_hi = np.percentile(dw, 0.1) - 0.02, np.percentile(dw, 99.9) + 0.02
    elif zone is not None:
        a_mid, half = np.radians(zone[0]), np.radians(zone[1])
        a_lo, a_hi = -half, half
    elif a_hi - a_lo > np.radians(180):                       # most of the ring in view (part may be outside the frame)
        a_mid, half = view_zone(scan, cal, mask)
        a_lo, a_hi = -half, half
    upm = 1 / cal.mm_per_unit                                     # plane units per mm
    r0, r1 = np.percentile(rr, 0.5) / upm, cal.rim_units / upm * 1.01
    n_r = int((r1 - r0) / mm_per_px)
    n_phi = int(2 * np.pi * r1 / mm_per_px)
    r_units = (r0 + (np.arange(n_r) + 0.5) * mm_per_px) * upm
    phi = np.arange(n_phi) * 2 * np.pi / n_phi
    weight_img = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / feather_px, 0, 1).astype(np.float32)
    if photo_weight is not None:      # its own extent: the record mask has a hole at a stripe that is white in every photo
        weight_img = photo_weight
    nch = 3 if colour else 1
    acc = np.zeros((n_r, n_phi, nch), np.float32); wsum = np.zeros((n_r, n_phi), np.float32)
    if drop_brightest:
        top_v = np.full((n_r, n_phi, nch), -np.inf, np.float32); top_w = np.zeros((n_r, n_phi), np.float32)
        count = np.zeros((n_r, n_phi), np.uint16)
    sigma = view_sigma * (a_hi - a_lo)
    used = (weight_img > 0).astype(np.float32)
    for k in (range(scan.n) if ks is None else ks):
        img = (scan.colour(k) if colour else scan.gray(k)[..., None]).astype(np.float32)
        clipped = (img.max(axis=2) >= saturated).astype(np.float32)
        if photo_norm is not None:
            img = img / np.maximum(photo_norm, 1.0)[..., None]
        if flatten_px:
            den = cv2.GaussianBlur(used, (0, 0), flatten_px)
            for ch in range(img.shape[2]):
                glow = cv2.GaussianBlur(img[..., ch] * used, (0, 0), flatten_px) / np.maximum(den, 1e-3)
                img[..., ch] = img[..., ch] / np.maximum(glow, 1.0)
        rel = np.angle(np.exp(1j * (phi + cal.theta[k] - a_mid)))   # view angle of each record column in photo k
        cols_all = np.nonzero((rel > a_lo) & (rel < a_hi))[0]
        for cols in np.array_split(cols_all, max(1, len(cols_all) // 2000)):   # chunks: the grids are large
            al = (a_mid + rel[cols]).astype(np.float32)
            R, AL = np.meshgrid(r_units.astype(np.float32), al, indexing="ij")
            uv = cal.to_photo(k, R * np.cos(AL), R * np.sin(AL)).astype(np.float32)
            wt = cv2.remap(weight_img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=0)
            if photo_weight is None:
                wt *= np.exp(-0.5 * (rel[cols] / sigma) ** 2).astype(np.float32)[None, :]
            wt *= cv2.remap(clipped, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=0) < 0.5
            vs = [cv2.remap(img[..., ch], uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=0) for ch in range(nch)]
            for ch in range(nch):
                acc[:, cols, ch] += vs[ch] * wt
            wsum[:, cols] += wt
            if drop_brightest:
                v0 = vs[0]
                brighter = (wt > 0) & (v0 > top_v[:, cols, 0])
                for ch in range(nch):
                    top_v[:, cols, ch] = np.where(brighter, vs[ch], top_v[:, cols, ch])
                top_w[:, cols] = np.where(brighter, wt, top_w[:, cols])
                count[:, cols] += (wt > 0)
    if drop_brightest:
        drop = (count >= 3)
        acc -= np.where(drop[..., None], np.nan_to_num(top_v, neginf=0.0) * top_w[..., None], 0.0)
        wsum -= np.where(drop, top_w, 0.0)
    out = np.where((wsum > 1e-3)[..., None], acc / np.maximum(wsum, 1e-6)[..., None], np.nan)
    if verbose:
        print(f"merged {scan.n} photos in {time.time() - t0:.0f} s: {n_r} × {n_phi} px at {mm_per_px * 1000:.0f} µm, "
              f"record radius {r0:.1f}–{r1 / 1.01:.1f} mm; view sector {np.degrees(a_mid):.0f}° "
              f"{np.degrees(a_lo):+.0f}…{np.degrees(a_hi):+.0f}°")
    return Merge(out if colour else out[..., 0], float(r0), mm_per_px, float(r1 / 1.01))


def flat(img, sigma_px=40):
    """Divide by the local mean (NaN-aware): removes the slow brightness change across the groove band."""
    ok = np.isfinite(img)
    f = np.where(ok, img, 0).astype(np.float32)
    num = cv2.GaussianBlur(f, (0, 0), sigma_px); den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma_px)
    return np.where(ok, f / np.maximum(num / np.maximum(den, 1e-6), 1e-3), np.nan)


def groove_band(merged, rel=0.5):
    """Inner and outer radius (mm) of the grooved band: rows whose radial texture (median |step| between rows) is
    at least rel × the band's typical texture. The smooth run-out and lead-in bands, where the merge shows soft
    blotches from the mask holes (label, camera reflection), fall outside."""
    U = merged.unrolled
    tex = np.nanmedian(np.abs(np.diff(U, axis=0)) / np.maximum(np.nanmedian(U, axis=1, keepdims=True)[1:], 1e-6), axis=1)
    tex = np.convolve(np.nan_to_num(tex), np.ones(15) / 15, mode="same")     # ~0.5 mm, a few grooves
    on = np.r_[0, (tex > rel * np.percentile(tex, 75)).astype(np.int8), 0]
    starts, ends = np.nonzero(np.diff(on) == 1)[0], np.nonzero(np.diff(on) == -1)[0]
    i = int(np.argmax(ends - starts))              # longest run: the rim's bright rings are a separate, short run
    return merged.r0_mm + starts[i] * merged.mm_per_px, merged.r0_mm + ends[i] * merged.mm_per_px


def detector_geometry(disc_shape, r_in_px, r_out_px, r_edge_px):
    """Geometry for vinyl_scratch.py on a disc picture made by Merge.disc (centre in the middle): it looks only
    between r_in_px and r_out_px (the groove band); r_edge_px (record radius) sets its length scale."""
    import vinyl_scratch as vsc
    c = ((disc_shape[1] - 1) / 2, (disc_shape[0] - 1) / 2)
    return vsc.Geometry(c, float(r_in_px), float(r_edge_px), int(r_in_px), int(r_out_px),
                        int(min(1.02 * r_edge_px, disc_shape[0] // 2)), disc_shape[:2])


def summary(scan, cal, merged=None, band=None):
    """The conditions and calibration of one scan as plain numbers (for scan_summary.json): what the camera
    settings were, how the motor and the record really moved, and how well the model fits."""
    import json
    sign = np.sign(cal.theta[-1])
    steps = np.degrees(np.diff(cal.theta)) * sign
    settings = json.loads((scan.folder / "settings.json").read_text()) if (scan.folder / "settings.json").exists() else {}
    out = {
        "scan": scan.folder.name,
        "camera": settings,
        "photos": scan.n,
        "motor_turn_deg": round(float(scan.motor_deg[-1]), 2),
        "real_turn_deg": round(cal.turn_deg, 2),
        "real_step_deg": {"median": round(float(np.median(steps)), 3), "min": round(float(steps.min()), 3),
                          "max": round(float(steps.max()), 3)},
        "fit_residual_px": {"median": round(cal.residual_px[0], 3), "p90": round(cal.residual_px[1], 3)},
        "record_wobble_height_pct": {"min": round(float(cal.wobble[:, 0].min() * 100), 2),
                                     "max": round(float(cal.wobble[:, 0].max() * 100), 2)},
        "lens_centre_px": [round(float(v), 1) for v in cal.lens_c],
        "lens_k1_k2": [round(cal.k1, 4), round(cal.k2, 4)],
        "um_per_plane_unit": round(cal.mm_per_unit * 1000, 2),
    }
    if merged is not None:
        out["merge"] = {"um_per_px": round(merged.mm_per_px * 1000, 1), "radius_mm": [round(merged.r0_mm, 1),
                        round(merged.rim_mm, 1)], "covered_pct": round(float(np.isfinite(merged.unrolled).mean() * 100), 1)}
    if band is not None:
        out["groove_band_mm"] = [round(float(band[0]), 1), round(float(band[1]), 1)]
    return out
