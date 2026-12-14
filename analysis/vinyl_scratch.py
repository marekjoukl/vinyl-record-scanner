"""Scratch detection in one picture of a record.

Pipeline: geometry (centre, label, record edge) → unroll to polar → reflection removal along the angle →
back to the normal view → dust → two-sided oriented line filter → threshold."""
from dataclasses import dataclass, field, replace
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold

N_ANGLES = 6144          # angle samples of the polar image: ~1 px per sample at the rim of a ~1000 px radius record
REF_EDGE = 966.0         # record radius (px) in the reference photo; all lengths in Params are tuned at this scale
# Without WARP_FILL_OUTLIERS, cv2.warpPolar leaves pixels that map outside the source uninitialised (random memory).
WARP = cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS


@dataclass
class Params:
    # lengths are px at the reference scale; they are multiplied by k = record radius / REF_EDGE
    bg_method: str = "gauss_arc"     # "gauss_arc" | "median_arc" | "gauss_samples"
    bg_size: float = 25.0            # background blur sigma (or median window) along the angle, arc-length px
    norm_sigma: float = 40.0         # window of the local contrast normalisation
    sat_level: float = 0.97          # gray level treated as saturated (no detail left); masked out
    dust_t: float = 2.5              # top-hat threshold for dust, in normalised units
    dust_disk: float = 9.0
    dust_max: float = 25.0
    clip: float = 2.5                # clip normalised values so one bright pixel cannot dominate a line
    blur: float = 1.0                # px, not scaled: scratches are ~1-2 px wide at any zoom
    lengths: tuple = (31, 61)        # line lengths of the filter
    n_orient: int = 24
    widths: tuple = (1.0, 2.0)       # total blur sigma per scratch-width channel (px, not scaled); 0 = no blur
    offsets: tuple = (2, 3)          # side-line offsets at width 1 (px); scaled by width
    combine: str = "geo"             # how line lengths are combined: geometric mean = both lengths must agree
    excl_deg: float = 15.0           # ignore orientations within this angle of the groove direction: the reflection
                                     # removal already deletes such scratches, but rim-bevel and ring residue remain
    polarity: str = "both"           # "bright" | "dark" | "both"; inside bright reflections scratches look dark
    norm_q: float = 0.95             # divide the final score by this quantile of itself (0 = keep median = 1)
    # hysteresis thresholds, in units of the score's norm_q quantile; hi = 0: no segmentation
    hi: float = 1.78
    lo: float = 1.21
    min_len: float = 30.0            # px at reference scale
    erode: float = 9.0               # px at reference scale, erosion at the label/rim limits and saturated areas
    frame_margin: float = 15.0       # px at reference scale from the photo border, where the frame cuts the disc and
                                     # the filter sees only one side of a line
    rim_margin: float = 0.03         # fraction of the record radius; skips the bright rim bevel
    label_margin: float = 0.012


# ---------------------------------------------------------------- geometry
@dataclass
class Geometry:
    center: tuple
    label_r: float
    r_edge: float
    r_in: int
    r_out: int
    rmax: int
    shape: tuple
    label_ratio: float = 1.0          # label ellipse minor/major axis; 1.0 = photo taken from straight above
    info: dict = field(default_factory=dict)

    @property
    def k(self):
        return self.r_edge / REF_EDGE


def to_gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255


def unroll(im, center, rmax, n_angles=N_ANGLES):
    """rows = radius, cols = angle (0 = +x axis, clockwise in image coordinates)."""
    return cv2.warpPolar(im, (rmax, n_angles), center, rmax, WARP).T


def roll(polar, center, rmax, shape):
    return cv2.warpPolar(np.ascontiguousarray(polar.T), (shape[1], shape[0]), center, rmax, WARP | cv2.WARP_INVERSE_MAP)


def vote_center(gray, max_dim=600, top=0.06, n_votes=30000, seed=0):
    """Rough centre. All circular edges of a record (rim, track gaps, label) have radial gradients, so lines
    along the gradient directions meet at the centre. Works for any label colour."""
    s = max_dim / max(gray.shape)
    g = cv2.GaussianBlur(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mag > np.quantile(mag, 1 - top))
    if len(xs) > n_votes:
        keep = np.random.default_rng(seed).choice(len(xs), n_votes, replace=False)
        xs, ys = xs[keep], ys[keep]
    nx, ny = gx[ys, xs] / mag[ys, xs], gy[ys, xs] / mag[ys, xs]
    H, W = g.shape
    acc = np.zeros((H, W), np.float32)
    t = np.arange(-max(H, W), max(H, W), 0.7, dtype=np.float32)
    for i in range(0, len(xs), 2000):
        px = (xs[i:i + 2000, None] + t * nx[i:i + 2000, None]).round().astype(int)
        py = (ys[i:i + 2000, None] + t * ny[i:i + 2000, None]).round().astype(int)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        np.add.at(acc, (py[ok], px[ok]), 1)
    acc = cv2.GaussianBlur(acc, (0, 0), 2)
    cy, cx = np.unravel_index(np.argmax(acc), acc.shape)
    return np.array([cx / s, cy / s]), acc


def color_profile(bgr, center, rmax, n_angles=2048):
    """Mean colour per radius over the angles inside the photo, and the fraction of angles inside the photo."""
    f = bgr.astype(np.float32) / 255
    m = unroll(np.ones(f.shape[:2], np.float32), center, rmax, n_angles) > 0.99
    prof = np.stack([(unroll(np.ascontiguousarray(f[..., c]), center, rmax, n_angles) * m).sum(1)
                     / np.maximum(m.sum(1), 1) for c in range(3)], 1)
    return prof, m.mean(1)


def step_strength(prof, d=4):
    out = np.zeros(len(prof))
    out[d:-d] = np.abs(prof[2 * d:] - prof[:-2 * d]).sum(1)
    return out


def ring_sharpness(small, c, r_in, r_out, n_angles=1024):
    """Sum of squared radial differences of the mean profile: high when the track-gap rings are aligned.
    Only angles inside the photo over the whole zone are used, so a frame edge that cuts the disc cannot
    create false steps."""
    rmax = int(r_out) + 2
    p = unroll(small, c, rmax, n_angles)[int(r_in):int(r_out)]
    m = unroll(np.ones_like(small), c, rmax, n_angles)[int(r_in):int(r_out)] > 0.99
    full = m.all(0)
    prof = p[:, full].mean(1) if full.mean() >= 0.15 else (p * m).sum(1) / np.maximum(m.sum(1), 1)
    return float(np.sum(np.diff(prof) ** 2))


def refine_center(gray, c0, r_in, r_out, passes=((4, 24), (1, 4)), scale=0.5):
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sharp = lambda c: ring_sharpness(small, (c[0] * scale, c[1] * scale), r_in * scale, r_out * scale)
    best = (sharp(c0), np.asarray(c0, float))
    for step, span in passes:
        base = best[1]
        for dx in np.arange(-span, span + 1, step):
            for dy in np.arange(-span, span + 1, step):
                c = base + (dx, dy)
                s = sharp(c)
                if s > best[0]:
                    best = (s, c)
    return tuple(float(v) for v in best[1]), best[0]


def find_geometry(bgr, p=Params()):
    gray = to_gray(bgr)
    H, W = gray.shape
    c0, _ = vote_center(gray)
    rmax = int(np.hypot(max(c0[0], W - c0[0]), max(c0[1], H - c0[1])))
    r = np.arange(rmax)
    prof, cover = color_profile(bgr, tuple(c0), rmax)
    st = step_strength(prof)
    # record edge: strongest step among radii still seen in >= 25% of directions, in the outer half
    seen = r[cover >= 0.25].max()
    outer = (r > 0.45 * seen) & (r <= seen)
    r_edge = int(r[outer][np.argmax(st[outer])])
    # label edge: strongest step where labels sit relative to the record edge (12" LP ≈ 0.33)
    inner = (r > 0.22 * r_edge) & (r < 0.5 * r_edge)
    r_label0 = int(r[inner][np.argmax(st[inner])])
    # per ray: strongest colour step near r_label0; then a robust ellipse fit
    f = cv2.GaussianBlur(bgr.astype(np.float32), (0, 0), 1.5)
    rs = np.arange(int(0.8 * r_label0), int(1.2 * r_label0))
    pts = []
    for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        xs = np.clip((c0[0] + rs * np.cos(a)).astype(int), 0, W - 1)
        ys = np.clip((c0[1] + rs * np.sin(a)).astype(int), 0, H - 1)
        v = f[ys, xs]
        k = np.argmax(np.abs(v[4:] - v[:-4]).sum(1)) + 2
        pts.append((xs[k], ys[k], rs[k]))
    pts = np.array(pts)
    keep = np.abs(pts[:, 2] - np.median(pts[:, 2])) < 0.03 * r_label0
    ell = cv2.fitEllipse(pts[keep, :2].astype(np.float32).reshape(-1, 1, 2))
    (lx, ly), (a1, a2), _ = ell
    label_r = (a1 + a2) / 4
    # the label can be off-centre; the grooves define the centre. Refine on grooves only, not the rim.
    center, sharp = refine_center(gray, (lx, ly), 1.1 * label_r, min(0.93 * r_edge, 2.8 * label_r))
    prof, cover = color_profile(bgr, center, rmax)
    st = step_strength(prof)
    zone = (r > 0.9 * r_edge) & (r < min(1.1 * r_edge, seen + 1))
    r_edge = int(r[zone][np.argmax(st[zone])])
    info = dict(vote_center=c0, label_ellipse=ell, label_points=pts, label_keep=keep, sharpness=sharp)
    return Geometry(center, float(label_r), float(r_edge), int(label_r + p.label_margin * r_edge),
                    int(r_edge - p.rim_margin * r_edge), int(min(1.05 * r_edge, rmax)), (H, W),
                    float(min(a1, a2) / max(a1, a2)), info)


def polar_valid(g, gray=None, sat_level=None):
    """1 inside the photo, between label and rim, and (optionally) not saturated."""
    v = (unroll(np.ones(g.shape, np.float32), g.center, g.rmax) > 0.99).astype(np.float32)
    v[:g.r_in] = 0
    v[g.r_out:] = 0
    if gray is not None and sat_level:
        sat = cv2.dilate((gray >= sat_level).astype(np.uint8), np.ones((9, 9), np.uint8))
        v *= unroll(1 - sat.astype(np.float32), g.center, g.rmax) > 0.99
    return v


def cart_valid(g, polar_v, erode_px, frame_px=0):
    """Valid area in the normal view: the polar valid area, eroded a little, and away from the photo border."""
    v = roll(polar_v, g.center, g.rmax, g.shape) > 0.99
    e = max(3, int(round(erode_px)) | 1)
    v = cv2.erode(v.astype(np.uint8), np.ones((e, e), np.uint8)) > 0
    f = int(round(frame_px))
    if f > 0:
        v[:f], v[-f:], v[:, :f], v[:, -f:] = False, False, False, False
    return v


# ---------------------------------------------------------------- reflection removal
def blur_angle(x, sigma):
    pad = int(4 * sigma) + 1
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="wrap")     # the angle axis wraps around
    return cv2.GaussianBlur(xp, (2 * pad + 1, 1), sigmaX=sigma, sigmaY=0.01)[:, pad:-pad]


def masked_blur_angle(x, m, sigma):
    """Blur only over valid pixels, so the frame edge does not leak into the background."""
    return blur_angle(x * m, sigma) / np.maximum(blur_angle(m, sigma), 1e-3)


def background(polar, valid, g, method, size_px, n_levels=6):
    """Reflection + rings: smooth along the angle at a fixed arc length (size_px), at every radius.
    A fixed size in angle samples would be 2.8× shorter in arc length at the label than at the rim.
    The per-radius size is interpolated between n_levels precomputed sizes."""
    if method == "gauss_samples":
        return masked_blur_angle(polar, valid, size_px)
    rows = slice(g.r_in, g.r_out)
    rr = np.arange(g.r_in, g.r_out, dtype=np.float64)
    need = size_px * N_ANGLES / (2 * np.pi * rr)          # samples per arc-length size, per row
    levels = np.geomspace(need.min(), need.max(), n_levels)
    pos = np.interp(np.log(need), np.log(levels), np.arange(n_levels))
    P, V = polar[rows], valid[rows]
    P = np.where(V > 0, P, masked_blur_angle(P, V, float(levels[-1])))
    outs = []
    for s in levels:
        if method == "gauss_arc":
            outs.append(masked_blur_angle(P, V, float(s)))
        elif method == "median_arc":                       # robust to bright scratches, no dark halos; slow
            outs.append(ndi.median_filter(P, size=(1, int(round(s)) | 1), mode="wrap"))
        else:
            raise ValueError(method)
    outs = np.stack(outs)
    i0 = np.clip(np.floor(pos).astype(int), 0, n_levels - 2)
    w1 = (pos - i0)[:, None].astype(np.float32)
    idx = np.arange(len(rr))
    bg = np.zeros_like(polar)
    bg[rows] = outs[i0, idx] * (1 - w1) + outs[i0 + 1, idx] * w1
    return bg


def normalise(hp, valid, sigma):
    """Divide by local std + global median std. The median term limits the gain in quiet dark areas,
    so their noise is not amplified to the level of real detail."""
    std = np.sqrt(cv2.GaussianBlur(hp ** 2, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(valid, (0, 0), sigma), 1e-3))
    return hp / (std + np.median(std[valid > 0])) * valid


def remove_reflection(gray, g, p, valid=None):
    """Returns polar image, its background, the normalised high-pass (polar) and the valid mask."""
    polar = unroll(gray, g.center, g.rmax)
    v = polar_valid(g, gray, p.sat_level) if valid is None else valid
    bg = background(polar, v, g, p.bg_method, p.bg_size * (g.k if p.bg_method != "gauss_samples" else 1))
    clean_polar = normalise((polar - bg) * v, v, p.norm_sigma * g.k)
    return polar, bg, clean_polar, v


# ---------------------------------------------------------------- dust
def find_dust(img, mask, thresh, disk=9, max_size=25):
    """Small, round, bright spots: white top-hat smaller than the disk, then keep blobs that are not elongated."""
    d = max(3, int(round(disk)) | 1)
    th = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(((th > thresh) & mask).astype(np.uint8))
    w, h, a = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
    ok = (a >= 3) & (np.maximum(w, h) <= 3 * np.minimum(w, h) + 2) & (np.maximum(w, h) < max_size)
    ok[0] = False
    return ok[lab]


def filter_input(clean, mask, g, p, sign=1.0):
    """Clip, remove dust (dust makes star patterns in line filters), blur. sign=-1 for dark scratches."""
    x = sign * clean
    src = np.clip(x, -p.clip, p.clip) if p.clip else x.copy()
    dust = np.zeros(mask.shape, bool)
    if p.dust_t:
        dust = cv2.dilate(find_dust(x, mask, p.dust_t, p.dust_disk * g.k, max(9, p.dust_max * g.k)).astype(np.uint8),
                          np.ones((5, 5))) > 0
        src = np.where(dust, 0, src)
    src = src.astype(np.float32)
    return (cv2.GaussianBlur(src, (0, 0), p.blur) if p.blur else src), dust


# ---------------------------------------------------------------- line filters
def _tangent(g):
    H, W = g.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return (np.arctan2(yy - g.center[1], xx - g.center[0]) + np.pi / 2) % np.pi


def side_kernels(L, n, offsets):
    """Per orientation: centre line, left side, right side. A side is the mean of lines at the given
    perpendicular offsets. Lines are anti-aliased with sub-pixel ends."""
    h = L // 2
    S = L + 2 * (max(offsets) + 1)
    out = []
    for t in np.linspace(0, np.pi, n, endpoint=False):
        dx, dy, nx, ny = np.cos(t), np.sin(t), -np.sin(t), np.cos(t)

        def line(off):
            k = np.zeros((S, S), np.float32)
            cx, cy = S // 2 + off * nx, S // 2 + off * ny
            p0 = (int(round((cx - h * dx) * 16)), int(round((cy - h * dy) * 16)))
            p1 = (int(round((cx + h * dx) * 16)), int(round((cy + h * dy) * 16)))
            cv2.line(k, p0, p1, 1, 1, cv2.LINE_AA, 4)      # shift=4: coordinates in 1/16 px
            return k / k.sum()
        out.append((line(0), sum(line(o) for o in offsets) / len(offsets), sum(line(-o) for o in offsets) / len(offsets)))
    return out


def two_sided(src, mask, L, n, offsets, excl_deg=0.0, g=None):
    """max over orientations of min(centre − left, centre − right). A bright line is brighter than both
    sides; a step edge or the bright side of a dark ring is brighter than one side only, so it scores ~0."""
    thetas = np.linspace(0, np.pi, n, endpoint=False)
    tang = _tangent(g) if excl_deg else None
    best = np.full(src.shape, -np.inf, np.float32)
    angle = np.zeros(src.shape, np.float32)
    for th, (kc, kl, kr) in zip(thetas, side_kernels(L, n, offsets)):
        c = cv2.filter2D(src, -1, kc)
        r = np.minimum(c - cv2.filter2D(src, -1, kl), c - cv2.filter2D(src, -1, kr))
        if excl_deg:
            d = np.abs((th - tang + np.pi / 2) % np.pi - np.pi / 2)
            r = np.where(d > np.deg2rad(excl_deg), r, -np.inf)
        upd = r > best
        best = np.where(upd, r, best)
        angle = np.where(upd, th, angle)
    a = np.maximum(best, 0) * mask
    return a / np.median(a[mask]), angle


def combine(outs, how):
    if len(outs) == 1:
        return outs[0]
    if how == "geo":
        return np.prod(outs, 0) ** (1 / len(outs))
    if how == "max":
        return np.max(outs, 0)
    if how == "mean":
        return np.mean(outs, 0)
    raise ValueError(how)


def line_score(src, mask, g, p):
    """Score in units of the typical background response (median = 1), and the best orientation (rad)."""
    best, best_angle = None, None
    for w in p.widths:
        s_w = src if w <= p.blur else cv2.GaussianBlur(src, (0, 0), float(np.sqrt(w ** 2 - p.blur ** 2)))
        offs = tuple(int(round(o * max(w, 1.0))) for o in p.offsets)
        per_len = [two_sided(s_w, mask, max(9, int(round(L * g.k)) | 1), p.n_orient, offs, p.excl_deg, g) for L in p.lengths]
        sc = combine([s for s, _ in per_len], p.combine)
        ang = per_len[-1][1]
        if best is None:
            best, best_angle = sc, ang
        else:
            upd = sc > best
            best, best_angle = np.where(upd, sc, best), np.where(upd, ang, best_angle)
    return best, best_angle


# ---------------------------------------------------------------- segmentation
def segment(score, mask, g, p):
    seg = apply_hysteresis_threshold(score * mask, p.lo, p.hi)
    n, lab, st, _ = cv2.connectedComponentsWithStats(seg.astype(np.uint8))
    keep = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= p.min_len * g.k
    keep[0] = False
    lab = np.where(keep[lab], lab, 0)
    return lab > 0, lab


def candidates(lab, score, angle, g):
    """One row per scratch candidate: position, length, orientation, angle to the grooves, strength."""
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(lab[sl] == i)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        pts = np.c_[xs, ys].astype(np.float64)
        c = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov(pts.T) + 1e-9 * np.eye(2))
        d = evec[:, 1]
        proj = (pts - c) @ d
        theta = np.arctan2(d[1], d[0]) % np.pi
        rad = np.arctan2(c[1] - g.center[1], c[0] - g.center[0])
        to_groove = np.degrees(abs((theta - (rad + np.pi / 2) + np.pi / 2) % np.pi - np.pi / 2))   # 0 = along the grooves, 90 = radial
        rows.append(dict(id=i, x=round(c[0], 1), y=round(c[1], 1),
                         r_mm=round(np.hypot(*(c - g.center)) / g.r_edge * 151.0, 1),
                         length_px=round(proj.max() - proj.min() + 1, 1), angle_deg=round(np.degrees(theta), 1),
                         to_groove_deg=round(to_groove, 1), score_max=round(float(score[ys, xs].max()), 2),
                         score_mean=round(float(score[ys, xs].mean()), 2), pixels=len(xs)))
    return sorted(rows, key=lambda r: -r["score_max"])


# ---------------------------------------------------------------- whole pipeline
@dataclass
class Result:
    geometry: Geometry
    polar: np.ndarray
    background: np.ndarray
    clean_polar: np.ndarray
    clean: np.ndarray
    valid: np.ndarray
    dust: np.ndarray
    score: np.ndarray
    angle: np.ndarray
    scratches: np.ndarray
    labels: np.ndarray
    table: list


def prepare(bgr, p, g):
    """Everything before the line filter: reflection removal, back to the normal view, valid area."""
    polar, bg, clean_polar, pv = remove_reflection(to_gray(bgr), g, p)
    clean = roll(clean_polar, g.center, g.rmax, g.shape)
    return polar, bg, clean_polar, clean, cart_valid(g, pv, p.erode * g.k, p.frame_margin * g.k)


def score_image(clean, valid, g, p):
    """Line score for the chosen polarity (max over polarities), the best orientation and the dust mask."""
    score = angle = None
    dust = np.zeros(valid.shape, bool)
    for sgn in {"bright": [1.0], "dark": [-1.0], "both": [1.0, -1.0]}[p.polarity]:
        src, d = filter_input(clean, valid, g, p, sgn)
        sc, an = line_score(src, valid, g, p)
        dust |= d
        if score is None:
            score, angle = sc, an
        else:
            upd = sc > score
            score, angle = np.where(upd, sc, score), np.where(upd, an, angle)
    if p.norm_q:
        # the noise tail, not the median, decides false alarms; its shape changes with photo scale
        score = score / np.quantile(score[valid], p.norm_q)
    return score, angle, dust


def run(bgr, p=Params(), geometry=None):
    g = geometry or find_geometry(bgr, p)
    polar, bg, clean_polar, clean, valid = prepare(bgr, p, g)
    score, angle, dust = score_image(clean, valid, g, p)
    scratches, lab = segment(score, valid, g, p) if p.hi > 0 else (np.zeros(valid.shape, bool), np.zeros(valid.shape, int))
    return Result(g, polar, bg, clean_polar, clean, valid, dust, score, angle, scratches, lab,
                  candidates(lab, score, angle, g) if p.hi > 0 else [])
