#!/usr/bin/env python3
"""
book_borders.py - find the borders between books on a shelf, and (with
ArUco markers on the shelf) turn them into real-world positions + angles
the robot can drive to.

Version 2 - changes after watching the first live test video:
  * Lean "field": neighbouring books lean the same way, so each border is
    searched with the lean of its neighbours. Stops lines that cut across
    spines or cross each other.
  * Every column of the shelf is scored, not only Hough lines, so fewer
    borders are missed.
  * A dark gap between two books counts as one border, not two.
  * Empty shelf / side wall is learnt from the wall above the books, so a
    border is never put on bare wood. A border with wood on one side is
    marked as the END of the row.
  * BorderTracker: smooths borders over time, follows camera motion, and
    keeps the red target from jumping between borders.

Pipeline
--------
1. (optional) ArUco markers on the shelf lip -> camera pose + px->mm map
2. Find the band of the image that contains the book spines.
3. Hough lines -> estimate how much the books lean at every x position.
4. For every x along the shelf, score a line with that lean:
     edge     - strong edge along the line, across its whole height
     contrast - spine on the left looks different from spine on the right
     valley   - a darker gap/shadow sits on the line
5. Pick peaks (at least MIN_BOOK_WIDTH_PX apart), fine-tune each one's
   position and lean, drop lines that cross and lines on bare wood.

Usage
-----
    python3 book_borders.py shelf.jpg                  # test on a photo
    python3 book_borders.py clip.mov --out result.mp4  # test on a video
    from book_borders import BorderDetector, BorderTracker   # in stream.py
"""

import argparse
import math
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

# ============================================================================
# SETTINGS YOU CAN TUNE
# ============================================================================
WORK_WIDTH = 640            # frames are resized to this width before processing
MAX_LEAN_DEG = 60           # books leaning more than this count as lying flat

# --- border scoring ---
MIN_SCORE = 0.30            # higher -> fewer, surer borders (try 0.25 - 0.40)
MIN_BOOK_WIDTH_PX = 9       # thinnest book you expect, in px at WORK_WIDTH.
                            # Raise to ~12 if you get two lines on one spine.
INSERT_MAX_LEAN_DEG = 30    # gaps leaning more than this are shown grey and never targeted
LEAN_SEARCH_DEG = 4         # how far a border may lean differently from its neighbours
W_EDGE, W_CONTRAST, W_VALLEY = 0.40, 0.40, 0.20   # how the score is made up
EDGE_PERCENTILE = 0.30      # a border's edge must exist along ~70% of its length

# --- empty shelf / wall rejection ---
WALL_COLOUR_TOL = 12.0      # how close (a,b colour) to the wall counts as "wall"
WALL_TEXTURE_TOL = 9.0      # wall has low texture; books have print on them
BARE_CHROMA = 10.0          # grey/white/beige surfaces with ...
BARE_TEXTURE = 4.0          # ... almost no texture also count as empty shelf
BARE_MIN_LIGHTNESS = 110    # ... and are fairly bright (0-255), unlike plain dark spines
MIN_PRINT_RATIO = 0.2       # books have print; panel edges are just one vertical line

# --- tracking (used by stream.py) ---
SCORE_MEMORY = 0.4          # how much of last frame's border scores to keep (0 = off)
LEAN_MEMORY = 0.5           # how much of last frame's lean estimate to keep (0-0.9)
TRACK_MATCH_PX = 10         # a border may move this far between frames (at 640 px)
TRACK_MATCH_DEG = 12        # ... and change its lean by at most this much
TRACK_MIN_HITS = 2          # frames a border must be seen before it is shown
TRACK_MAX_MISSES = 3        # frames a border may vanish before it is dropped
TRACK_SMOOTH = 0.5          # 0 = frozen, 1 = no smoothing
TARGET_STICKY_PX = 25       # another border must be this much closer to steal the target

# --- ArUco shelf markers (see make_markers.py) ---
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_SIZE_MM = 30.0       # printed black-square side length
# Where each marker's CENTRE sits on the shelf, in mm along the shelf from the
# left end. Measure with a tape and fill this in. The y=0 line is the top
# edge of the shelf lip (= the surface the books stand on).
MARKER_POSITIONS_MM = {
    0: 0.0,
    1: 200.0,
    2: 400.0,
    3: 600.0,
    4: 800.0,
}
MARKER_CENTER_BELOW_SHELF_MM = 25.0   # marker centre is this far below the book surface
# ============================================================================


@dataclass
class Border:
    x_bottom: float          # px, where the border meets the shelf surface
    x_top: float             # px, top of the spine band
    lean_deg: float          # +ve = top of the gap leans right
    score: float
    x_mm: float | None = None   # mm along shelf (needs markers)
    is_end: bool = False     # bare shelf on one side = end of the row
    id: int = -1             # track id (set by BorderTracker)
    y_top: float | None = None  # px, where the border stops (top of the books)
    y_bottom: float | None = None  # px, the shelf surface under this border

    def recompute_top(self):
        if self.y_top is not None and self.y_bottom is not None:
            self.x_top = self.x_bottom + math.tan(math.radians(self.lean_deg)) * (self.y_bottom - self.y_top)

    @property
    def insertable(self):
        return abs(self.lean_deg) <= INSERT_MAX_LEAN_DEG and not self.is_end

    @property
    def x_mid(self):
        return 0.5 * (self.x_bottom + self.x_top)


@dataclass
class ShelfPose:
    """Camera pose relative to the shelf, from the ArUco markers."""
    distance_mm: float       # perpendicular distance camera -> shelf face
    lateral_mm: float        # where along the shelf the camera is centred
    yaw_deg: float           # 0 = camera looks straight at the shelf
    image_to_shelf: np.ndarray = field(repr=False)  # 3x3 homography px -> mm


# ----------------------------------------------------------------------------
# Camera helpers
# ----------------------------------------------------------------------------
def approx_camera_matrix(width, height, hfov_deg=66.0):
    """Rough intrinsics from the lens field of view (Pi Camera Module 3 is
    ~66 deg horizontal; Module 2 ~62 deg). Good enough to start; calibrate
    with a chessboard later for accurate distance/angle."""
    f = (width / 2) / math.tan(math.radians(hfov_deg / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)


# ----------------------------------------------------------------------------
# 1. Shelf markers
# ----------------------------------------------------------------------------
class ShelfMarkers:
    def __init__(self, camera_matrix=None, dist_coeffs=None):
        dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.K = camera_matrix
        self.dist = dist_coeffs if dist_coeffs is not None else np.zeros(5)

    def _marker_corners_mm(self, marker_id):
        """3-D corners of a marker in shelf coordinates (x along shelf,
        y up, z out of shelf face). Order matches ArUco: TL, TR, BR, BL."""
        cx = MARKER_POSITIONS_MM[marker_id]
        cy = -MARKER_CENTER_BELOW_SHELF_MM
        h = MARKER_SIZE_MM / 2
        return np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0],
                         [cx + h, cy - h, 0], [cx - h, cy - h, 0]], np.float32)

    def detect(self, frame):
        """Returns (ShelfPose or None, list of (id, corners_px))."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        found = []
        if ids is None:
            return None, found
        img_pts, obj_pts = [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) not in MARKER_POSITIONS_MM:
                continue
            found.append((int(i), c.reshape(4, 2)))
            img_pts.append(c.reshape(4, 2))
            obj_pts.append(self._marker_corners_mm(int(i)))
        if not found:
            return None, found
        img_pts = np.concatenate(img_pts).astype(np.float32)
        obj_pts = np.concatenate(obj_pts).astype(np.float32)

        # Pixel -> shelf-plane homography (works even without calibration).
        H, _ = cv2.findHomography(img_pts, obj_pts[:, :2], 0)

        pose = None
        K = self.K if self.K is not None else approx_camera_matrix(frame.shape[1], frame.shape[0])
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, self.dist,
                                      flags=cv2.SOLVEPNP_IPPE if len(found) == 1
                                      else cv2.SOLVEPNP_ITERATIVE)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            cam_in_shelf = (-R.T @ tvec).flatten()     # camera position, mm
            optical_axis = R.T @ np.array([0, 0, 1.0])  # camera viewing dir
            # yaw = angle between viewing direction and the shelf normal
            # (-z), measured in the horizontal (x-z) plane
            yaw = math.degrees(math.atan2(optical_axis[0], -optical_axis[2]))
            pose = ShelfPose(distance_mm=float(cam_in_shelf[2]),
                             lateral_mm=float(cam_in_shelf[0]),
                             yaw_deg=float(yaw), image_to_shelf=H)
        if pose is None and H is not None:
            pose = ShelfPose(float("nan"), float("nan"), float("nan"), H)
        return pose, found


# ----------------------------------------------------------------------------
# 2-5. Border detection
# ----------------------------------------------------------------------------
class BorderDetector:
    N_SAMPLES = 48           # points sampled along each candidate line

    def __init__(self, markers: ShelfMarkers | None = None):
        self.markers = markers or ShelfMarkers()
        self._prev_gray = None
        self._prev_lean = None
        self._shift_small = 0.0
        self._prev_prof = None

    # --- find the vertical band that contains the spines -------------------
    @staticmethod
    def find_spine_band(bgr):
        """Rows where books are: lots of vertical edges + colour.
        Bare wood/wall above the books has little of either."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        row_edges = gx.mean(axis=1)
        row_sat = hsv[:, :, 1].astype(np.float32).mean(axis=1)
        sig = row_edges / (row_edges.max() + 1e-6) + row_sat / (row_sat.max() + 1e-6)
        sig = cv2.GaussianBlur(sig.reshape(-1, 1), (1, 21), 0).flatten()
        thr = sig.min() + 0.55 * (sig.max() - sig.min())
        rows = np.where(sig > thr)[0]
        if len(rows) < 20:
            return 0, bgr.shape[0]
        splits = np.where(np.diff(rows) > 5)[0]
        run = max(np.split(rows, splits + 1), key=len)    # longest run
        return int(run[0]), int(run[-1])

    # --- step 2b: which pixels are bare shelf / wall (not a book)? -----------
    def _empty_mask(self, small, top, bottom, lab):
        """Per-pixel mask of bare shelf. Bare wood and painted panels have low
        texture and either the colour of the wall above the books / shelf below
        them, or almost no colour at all (white/grey/beige)."""
        H = small.shape[0]
        refs = []
        for y0, y1 in ((int(top * 0.35), int(top) - 6), (int(bottom) + 6, int(bottom) + 40)):
            y0, y1 = max(y0, 0), min(y1, H)
            if y1 - y0 >= 4:
                reg = cv2.cvtColor(small[y0:y1], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                refs.append(np.median(reg[:, 1:], 0))
        L = lab[:, :, 0]
        mean = cv2.blur(L, (9, 9))
        tex = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - mean * mean, 0))
        ab = cv2.blur(lab[:, :, 1:], (9, 9))
        # plain grey/white/beige surfaces (painted panels, walls). Must be fairly
        # bright, so plain dark spines are not mistaken for empty shelf.
        empty = ((np.linalg.norm(ab - 128.0, axis=-1) < BARE_CHROMA) & (tex < BARE_TEXTURE)
                 & (mean > BARE_MIN_LIGHTNESS))
        for r in refs:
            empty |= (np.linalg.norm(ab - r, axis=-1) < WALL_COLOUR_TOL) & (tex < WALL_TEXTURE_TOL)
        k = np.ones((5, 5), np.uint8)
        empty = cv2.morphologyEx(empty.astype(np.uint8), cv2.MORPH_OPEN, k)
        empty = cv2.morphologyEx(empty, cv2.MORPH_CLOSE, k)
        return empty.astype(bool)

    # --- step 3: how much the books lean, measured at every x ---------------
    def _lean_field(self, gray, empty, band_h):
        """Local orientation of the image (structure tensor), averaged along
        each book. Works for any lean up to MAX_LEAN_DEG and for neighbouring
        groups that lean different ways. Also returns a per-column flag for
        books lying (nearly) flat, where no border can be inserted."""
        h, w = gray.shape
        g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 3)
        Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 3)
        Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 3)
        theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)          # = lean of the edges (rad)
        tr = Jxx + Jyy
        coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (tr + 1e-6)
        base = coh ** 2 * np.sqrt(tr) * (~empty)
        ang = np.abs(theta)
        lim = math.radians(MAX_LEAN_DEG)
        up_w = base * (ang < lim)
        flat_w = base * ((ang >= lim) & (ang < math.radians(84)))   # lying books (not stripes)
        c2, s2 = np.cos(2 * theta) * up_w, np.sin(2 * theta) * up_w

        r0 = int(h * 0.25)                                     # lower 3/4 of the band
        def smooth(v, sig):
            return cv2.GaussianBlur(v.reshape(1, -1).astype(np.float32), (0, 0), sig).ravel()

        # pass 1: straight up from each column
        C, Sn, Wt = c2[r0:].sum(0), s2[r0:].sum(0), up_w[r0:].sum(0)
        def to_lean(C, Sn, Wt):
            cs, ss, ws = smooth(C, 8), smooth(Sn, 8), smooth(Wt, 8)
            cb, sb, wb = smooth(C, 40), smooth(Sn, 40), smooth(Wt, 40)
            weak = ws < 0.15 * (np.median(ws) + 1e-6)
            cs, ss = np.where(weak, cb, cs), np.where(weak, sb, ss)
            return 0.5 * np.degrees(np.arctan2(ss, cs))
        lean = to_lean(C, Sn, Wt)

        # pass 2: re-measure along the leaning line through each bottom x
        ys = np.linspace(r0, h - 2, 40).astype(np.float32)
        t = np.tan(np.radians(lean)).astype(np.float32)
        mapx = np.arange(w, dtype=np.float32)[None, :] + t[None, :] * ((h - 1) - ys)[:, None]
        mapy = np.repeat(ys[:, None], w, 1)
        rm = lambda a: cv2.remap(a.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lean = to_lean(rm(c2).sum(0), rm(s2).sum(0), rm(up_w).sum(0))
        lean = np.clip(lean, -MAX_LEAN_DEG, MAX_LEAN_DEG).astype(np.float32)

        flat = smooth(rm(flat_w).sum(0), 6) > 1.5 * smooth(rm(up_w).sum(0), 6)

        if self._prev_lean is not None and len(self._prev_lean) == w:
            # last frame's estimate, moved along with the camera
            prev = np.interp(np.arange(w) - self._shift_small, np.arange(w), self._prev_lean)
            close = np.abs(prev - lean) < 8
            lean = np.where(close, (1 - LEAN_MEMORY) * lean + LEAN_MEMORY * prev, lean).astype(np.float32)
        return lean, flat

    # --- step 4: score every column of a "straightened" band ---------------
    ROWS = 64                # band is resampled to this many rows

    def _profile(self, lean_field, maps, band_h, offset_deg):
        """Shear the band so books leaning at lean_field+offset become
        vertical, then score every column at once. Points where BOTH sides are
        bare shelf are ignored, and a border must reach down to the shelf."""
        lab3, Lb, gscale, E = maps
        w = Lb.shape[1]
        ys = np.linspace(band_h * 0.06, band_h * 0.94, self.ROWS).astype(np.float32)
        t = np.tan(np.radians(lean_field + offset_deg)).astype(np.float32)
        mapx = np.arange(w, dtype=np.float32)[None, :] + t[None, :] * ((band_h - 1) - ys)[:, None]
        mapy = np.repeat(ys[:, None], w, 1)
        inside = (mapx >= 0) & (mapx <= w - 1)
        R = cv2.remap(lab3, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        L = cv2.remap(Lb, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Er = cv2.remap(E.astype(np.float32), mapx, mapy, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=1) > 0.5

        def sh(a, d):                          # a[:, x+d] with edge padding
            return np.roll(a, -d, axis=1)

        valid = (inside & ~(sh(Er, -4) & sh(Er, 4))).astype(np.float32)
        gx = np.abs(sh(L, 1) - sh(L, -1)) * 0.5
        edge = np.maximum(np.maximum(sh(gx, -1), gx), sh(gx, 1)) / gscale
        diff = np.linalg.norm(sh(R, -3) - sh(R, 3), axis=-1)
        lc = np.minimum(np.minimum(sh(L, -1), L), sh(L, 1))
        valley = np.clip((np.minimum(sh(L, -4), sh(L, 4)) - lc) / 25.0, 0, 1)

        n = valid.sum(0)
        cols = np.arange(w)

        def pct(a, q):
            """q-th percentile of each column over the valid rows only. A real
            border is there along (almost) the whole line; print on a spine
            is not, so low percentiles separate the two."""
            srt = np.sort(np.where(valid > 0, a, np.inf), axis=0)
            k = np.clip((n * q).astype(int), 0, self.ROWS - 1)
            return np.nan_to_num(srt[k, cols], posinf=0)

        e = np.minimum(pct(edge, EDGE_PERCENTILE), 1.0)
        v = (valley * valid).sum(0) / (n + 1e-6)
        con = np.minimum(pct(diff, 0.35) / 50.0, 1.0)
        score = W_EDGE * e + W_CONTRAST * con + W_VALLEY * v
        low = valid[int(self.ROWS * 0.75):].mean(0)            # bottom quarter
        score[(valid.mean(0) < 0.35) | (low < 0.5)] = 0
        score[:12] = 0
        score[-12:] = 0
        return score

    # --- where does a border stop going up (top of the books)? -------------
    @staticmethod
    def _tops(xbs, leans, E, band_h):
        """For many lines at once: walk up from the shelf and stop where both
        sides of the line have been bare wall for 3 steps in a row (or the line
        leaves the picture). Returns the y (band coords) of the top of each."""
        xbs = np.asarray(xbs, np.float32)
        if len(xbs) == 0:
            return np.zeros(0)
        h, w = E.shape
        ys = np.arange(band_h - 2, 0, -2)
        xs = xbs[:, None] + np.tan(np.radians(np.asarray(leans, np.float32)))[:, None] * ((band_h - 1) - ys)[None, :]
        xl, xr = np.round(xs - 4).astype(int), np.round(xs + 4).astype(int)
        oob = (xl < 0) | (xr >= w)
        both = E[ys[None, :], np.clip(xl, 0, w - 1)] & E[ys[None, :], np.clip(xr, 0, w - 1)]
        bad = both | oob
        stop = np.zeros_like(bad)
        stop[:, :-2] = bad[:, :-2] & bad[:, 1:-1] & bad[:, 2:]
        stop |= oob
        first = np.where(stop.any(1), stop.argmax(1), len(ys))
        good = ~bad & (np.arange(len(ys))[None, :] < first[:, None])
        last = np.where(good.any(1), len(ys) - 1 - np.argmax(good[:, ::-1], axis=1), 0)
        top = np.where(good.any(1), ys[last], band_h * 0.94)
        return np.minimum(top, band_h * 0.94).astype(np.float32)

    # --- fine fit: snap each border to the actual edge pixels ----------------
    @staticmethod
    def _refine(cand, lab3, band_h, win=5, n_rows=20):
        """For each border, find the strongest colour edge within +-win px
        on n_rows rows (below the top of the books), then fit a straight line
        through those points (ignoring outliers). Fixes small lean errors."""
        h, w = lab3.shape[:2]
        dmap = np.zeros((h, w), np.float32)
        dmap[:, 2:-2] = np.linalg.norm(lab3[:, 4:] - lab3[:, :-4], axis=-1)
        offs = np.arange(-win, win + 1)
        for c in cand:
            xb, lean, ytop = c[1], c[3], c[5]
            ys = np.linspace(max(band_h * 0.08, ytop), band_h * 0.92, n_rows).astype(int)
            hy = (band_h - 1) - ys
            pred = xb + math.tan(math.radians(lean)) * hy
            xi = np.round(pred).astype(int)[:, None] + offs[None, :]
            ok = (xi >= 2) & (xi < w - 2)
            vals = np.where(ok, dmap[ys[:, None], np.clip(xi, 0, w - 1)], -1)
            j = vals.argmax(1)
            px = xi[np.arange(len(ys)), j].astype(np.float32)
            wt = vals[np.arange(len(ys)), j]
            good = wt > 8
            if good.sum() < n_rows * 0.5:
                continue
            for _ in range(2):                                # fit, drop outliers, refit
                A = np.stack([np.ones(good.sum()), hy[good]], 1)
                sol, *_ = np.linalg.lstsq(A * wt[good, None], px[good] * wt[good], rcond=None)
                res = np.abs(sol[0] + sol[1] * hy - px)
                good = good & (res < 2.0)
                if good.sum() < n_rows * 0.4:
                    break
            if good.sum() < n_rows * 0.4:
                continue
            new_lean = math.degrees(math.atan(sol[1]))
            if abs(new_lean - lean) <= 5 and abs(sol[0] - xb) <= win:
                c[1], c[3] = float(sol[0]), new_lean
        return cand

    # --- main entry ----------------------------------------------------------
    def detect(self, frame):
        """Returns (borders, info). Borders are in ORIGINAL frame pixels."""
        scale = WORK_WIDTH / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        w = small.shape[1]
        inv = 1 / scale

        pose, markers = self.markers.detect(frame)

        # camera motion since last frame (used by the tracker)
        gray_full = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        shift = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray_full.shape:
            if getattr(self, "_win", None) is None or self._win.shape != gray_full.shape:
                self._win = cv2.createHanningWindow(gray_full.shape[::-1], cv2.CV_32F)
            (dx, _), resp = cv2.phaseCorrelate(self._prev_gray, gray_full, self._win)
            if resp > 0.1:
                shift = dx * inv
        self._prev_gray = gray_full
        self._shift_small = shift * scale

        top, bottom = self.find_spine_band(small)
        band = small[top:bottom]
        band_h = band.shape[0]
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(cv2.GaussianBlur(band, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab3 = cv2.blur(lab, (3, 1))
        blur = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gscale = float(np.percentile(np.abs(gx), 90)) / 8.0 + 1e-6   # Sobel ~8x a central diff
        E = self._empty_mask(small, top, bottom, lab)
        maps = (lab3, lab[:, :, 0].copy(), gscale, E)

        # step 3: lean field (+ where books lie flat)
        lean_field, flat = self._lean_field(gray, E, band_h)
        self._prev_lean = lean_field

        # step 4: score every column at a few lean offsets, keep the best
        offsets = np.arange(-LEAN_SEARCH_DEG, LEAN_SEARCH_DEG + 0.1, 2.0)
        S = np.stack([self._profile(lean_field, maps, band_h, o) for o in offsets])
        best_o = S.argmax(0)
        prof = S.max(0)
        prof[flat] = 0                                      # books lying flat: no gaps
        # blend with last frame's scores (moved with the camera) so borders
        # near the threshold don't blink on and off
        if self._prev_prof is not None and len(self._prev_prof) == w and SCORE_MEMORY > 0:
            prev = np.interp(np.arange(w) - self._shift_small, np.arange(w), self._prev_prof)
            prof = (1 - SCORE_MEMORY) * prof + SCORE_MEMORY * prev
            prof[:12] = 0
            prof[-12:] = 0
        self._prev_prof = prof.copy()

        # shelf occupancy at the bottom (books always stand on the shelf)
        occ = 1.0 - E[int(band_h * 0.7):].mean(0)
        col_empty = np.convolve(occ, np.ones(5) / 5, "same") < 0.4
        self._col_wall = col_empty

        # step 5: local maxima -> non-max suppression
        is_peak = (prof >= np.roll(prof, 1)) & (prof >= np.roll(prof, -1)) & (prof >= MIN_SCORE)
        peaks = []
        for x in sorted(np.where(is_peak)[0], key=lambda x: -prof[x]):
            if all(abs(x - p) >= MIN_BOOK_WIDTH_PX for p in peaks):
                peaks.append(int(x))

        cand = []          # [score, x_bottom, unused, lean, is_end, y_top]
        for x in peaks:
            if not 1 <= x <= w - 2:
                continue
            y0, y1, y2 = prof[x - 1], prof[x], prof[x + 1]     # sub-pixel position
            den = y0 - 2 * y1 + y2
            xbi = x + (0.5 * (y0 - y2) / den if abs(den) > 1e-6 else 0.0)
            lean = float(lean_field[x] + offsets[best_o[x]])
            cand.append([float(y1), float(xbi), 0.0, lean, False, 0.0])
        for c, t in zip(cand, self._tops([c[1] for c in cand], [c[3] for c in cand], E, band_h)):
            c[5] = float(t)

        cand = self._refine(cand, lab3, band_h)
        for c, t in zip(cand, self._tops([c[1] for c in cand], [c[3] for c in cand], E, band_h)):
            c[5] = float(t)

        def x_at(c, y):
            return c[1] + math.tan(math.radians(c[3])) * ((band_h - 1) - y)

        # drop lines that cross / touch a neighbour (keep the stronger one)
        cand.sort(key=lambda c: c[1])
        changed = True
        while changed and len(cand) > 1:
            changed = False
            for i in range(len(cand) - 1):
                a, b = cand[i], cand[i + 1]
                y_common = max(a[5], b[5])
                if (b[1] - a[1] < MIN_BOOK_WIDTH_PX * 0.8 or
                        x_at(b, y_common) - x_at(a, y_common) < 0.6 * MIN_BOOK_WIDTH_PX):
                    cand.pop(i if a[0] < b[0] else i + 1)
                    changed = True
                    break

        # --- rows of books along the shelf bottom -> drop borders on bare shelf,
        #     mark the two ends of every row ---------------------------------
        def runs(mask):
            """(start, stop) of True runs."""
            m = np.concatenate([[False], mask, [False]])
            d = np.diff(m.astype(int))
            return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))

        occupied = ~col_empty
        for a0, b0 in runs(~occupied):                 # tiny empty gaps inside a row
            if b0 - a0 < MIN_BOOK_WIDTH_PX and a0 > 0 and b0 < w:
                occupied[a0:b0] = True
        # a real row of books has print on it (edges in every direction); a
        # panel edge or shadow is one straight vertical edge with no detail
        Lb = lab[:, :, 0]
        col_gx = np.abs(cv2.Sobel(Lb, cv2.CV_32F, 1, 0)).sum(0)
        col_gy = np.abs(cv2.Sobel(Lb, cv2.CV_32F, 0, 1)).sum(0)
        rows = [(a0, b0) for a0, b0 in runs(occupied)
                if b0 - a0 >= 2 * MIN_BOOK_WIDTH_PX
                and col_gy[a0:b0].sum() > MIN_PRINT_RATIO * col_gx[a0:b0].sum()]
        self._book_rows = rows
        tol = MIN_BOOK_WIDTH_PX
        cand = [c for c in cand if any(a0 - tol <= c[1] <= b0 + tol for a0, b0 in rows)]
        for c in cand:
            c[4] = False
        for a0, b0 in rows:
            for e in (a0, b0):
                if e <= 3 or e >= w - 4:
                    continue                           # row continues out of view
                near = [c for c in cand if abs(c[1] - e) <= 1.5 * tol]
                if near:
                    min(near, key=lambda c: abs(c[1] - e))[4] = True
                else:
                    lean = float(lean_field[min(e, w - 1)])
                    cand.append([MIN_SCORE, float(e), 0.0, lean, True,
                                 float(self._tops([e], [lean], E, band_h)[0])])
        cand.sort(key=lambda c: c[1])

        borders = []
        for s, xbi, _, lean, end, ytop in cand:
            b = Border(x_bottom=xbi * inv, x_top=x_at([0, xbi, 0, lean], ytop) * inv,
                       lean_deg=lean, score=s, is_end=end, y_top=(top + ytop) * inv,
                       y_bottom=bottom * inv)
            if pose is not None:
                p = np.array([[[b.x_bottom, bottom * inv]]], np.float32)
                b.x_mm = float(cv2.perspectiveTransform(p, pose.image_to_shelf)[0, 0, 0])
            borders.append(b)

        info = dict(band=(top * inv, bottom * inv), pose=pose, markers=markers,
                    shift=shift, lean_field=lean_field, empty=E)
        return borders, info

    # --- picking a target (single frame; use BorderTracker for live video) ---
    @staticmethod
    def nearest_border(borders, target_x_px=None, target_x_mm=None):
        cands = [b for b in borders if b.insertable]
        if not cands:
            return None
        if target_x_mm is not None and cands[0].x_mm is not None:
            return min(cands, key=lambda b: abs(b.x_mm - target_x_mm))
        if target_x_px is not None:
            return min(cands, key=lambda b: abs(b.x_bottom - target_x_px))
        return max(cands, key=lambda b: b.score)


# ----------------------------------------------------------------------------
# Tracking over time (live video)
# ----------------------------------------------------------------------------
class BorderTracker:
    """Keeps borders steady between frames and stops the target jumping."""

    def __init__(self):
        self.tracks = []          # list of dicts
        self.next_id = 0
        self.target_id = None

    def update(self, borders, info, frame_width):
        px = frame_width / 640.0
        shift = info.get("shift", 0.0)
        for t in self.tracks:                       # follow camera motion
            t["b"].x_bottom += shift
            t["b"].x_top += shift

        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(borders):
                dlean = abs(t["b"].lean_deg - d.lean_deg)
                if dlean > TRACK_MATCH_DEG:
                    continue
                cost = abs(t["b"].x_bottom - d.x_bottom) + 0.3 * px * dlean
                if cost < 1.5 * TRACK_MATCH_PX * px:
                    pairs.append((cost, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        a = TRACK_SMOOTH
        for cost, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di)
            t, d = self.tracks[ti], borders[di]
            tb = t["b"]
            tb.x_bottom = (1 - a) * tb.x_bottom + a * d.x_bottom
            tb.lean_deg = (1 - a) * tb.lean_deg + a * d.lean_deg
            tb.y_bottom = d.y_bottom
            tb.score = (1 - a) * tb.score + a * d.score
            if d.y_top is not None:
                tb.y_top = d.y_top if tb.y_top is None else (1 - a) * tb.y_top + a * d.y_top
            tb.is_end, tb.x_mm = d.is_end, d.x_mm
            tb.recompute_top()
            t["hits"] += 1
            t["misses"] = 0
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t["misses"] += 1
        self.tracks = [t for t in self.tracks if t["misses"] <= TRACK_MAX_MISSES]
        for di, d in enumerate(borders):
            if di not in used_d:
                d.id = self.next_id
                self.next_id += 1
                self.tracks.append(dict(b=d, hits=1, misses=0))
        return self.confirmed()

    def confirmed(self):
        # new borders vanish after one missed frame; well-established ones
        # (seen 5+ times) are kept through short dropouts
        out = [t["b"] for t in self.tracks
               if t["hits"] >= TRACK_MIN_HITS and (t["misses"] <= 1 or t["hits"] >= 5)]
        return sorted(out, key=lambda b: b.x_bottom)

    def select_target(self, borders, target_x_px, frame_width):
        """Border nearest target_x_px, but only switch when another one is
        clearly closer (stops the target flickering)."""
        cands = [b for b in borders if b.insertable]
        if not cands:
            self.target_id = None
            return None
        best = min(cands, key=lambda b: abs(b.x_bottom - target_x_px))
        cur = next((b for b in cands if b.id == self.target_id), None)
        sticky = TARGET_STICKY_PX * frame_width / 640.0
        if cur is not None and abs(cur.x_bottom - target_x_px) < abs(best.x_bottom - target_x_px) + sticky:
            return cur
        self.target_id = best.id
        return best


# ----------------------------------------------------------------------------
# Driving helper
# ----------------------------------------------------------------------------
@dataclass
class ApproachPlan:
    turn_deg: float          # rotate robot by this first (+ve = turn left / CCW)
    drive_mm: float          # then drive straight this far
    final_turn_deg: float    # then rotate so the claw faces the shelf square-on
    claw_roll_deg: float     # tilt the claw to match the gap's lean


def plan_approach(pose: ShelfPose, border: Border, standoff_mm=150.0,
                  camera_offset_mm=0.0):
    """Drive from where the camera is now to a point `standoff_mm` straight
    in front of the border, ending square to the shelf.

    Shelf frame: x along shelf (right +), z out of shelf (towards robot +).
    camera_offset_mm: sideways distance from camera to claw centre, if the
    camera isn't mounted directly above the claw (claw to the right = +).
    """
    if pose is None or border is None or border.x_mm is None or math.isnan(pose.yaw_deg):
        return None
    cx, cz = pose.lateral_mm, pose.distance_mm
    tx, tz = border.x_mm - camera_offset_mm, standoff_mm
    vx, vz = tx - cx, tz - cz
    drive = math.hypot(vx, vz)
    heading = math.degrees(math.atan2(vx, -vz))     # same convention as yaw
    turn = -(heading - pose.yaw_deg)
    final_turn = heading
    return ApproachPlan(turn_deg=turn, drive_mm=drive, final_turn_deg=final_turn,
                        claw_roll_deg=border.lean_deg)


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def draw(frame, borders, info, target=None):
    out = frame.copy()
    top, bottom = info["band"]
    th = max(1, round(frame.shape[1] / 640))
    cv2.line(out, (0, int(top)), (out.shape[1], int(top)), (255, 200, 0), 1)
    cv2.line(out, (0, int(bottom)), (out.shape[1], int(bottom)), (255, 200, 0), 1)
    for mid, c in info["markers"]:
        cv2.polylines(out, [c.astype(int)], True, (255, 0, 255), 2 * th)
        cv2.putText(out, f"id{mid}", tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * th, (255, 0, 255), th)
    def ytop(b):
        return int(b.y_top if b.y_top is not None else top)
    for b in borders:
        if b is target:
            continue
        if b.is_end:
            col = (0, 165, 255)                               # orange = end of row
        elif not b.insertable:
            col = (160, 160, 160)                             # grey = leans too much
        else:
            col = (0, 255, 0)
        cv2.line(out, (int(b.x_bottom), int(bottom)), (int(b.x_top), ytop(b)), col, th)
    if target is not None:
        cv2.line(out, (int(target.x_bottom), int(bottom)), (int(target.x_top), ytop(target)),
                 (0, 0, 255), 3 * th)
        cv2.circle(out, (int(target.x_bottom), int(bottom)), 5 * th, (0, 0, 255), -1)
        txt = f"TARGET  lean {target.lean_deg:+.0f} deg"
        if target.x_mm is not None:
            txt += f"  at {target.x_mm:.0f} mm"
        _label(out, txt, (10 * th, int(top) - 10 * th), (0, 0, 255), th)
    pose = info["pose"]
    if pose is not None and not math.isnan(pose.yaw_deg):
        txt = f"dist {pose.distance_mm:.0f}mm  yaw {pose.yaw_deg:+.1f}deg  at {pose.lateral_mm:.0f}mm"
        _label(out, txt, (10 * th, 55 * th), (0, 255, 255), th)
    return out


def _label(img, text, org, colour, th=1):
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, th)
    x, y = org
    y = max(y, tht + 4)
    cv2.rectangle(img, (x - 3, y - tht - 4), (x + tw + 3, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, colour, th, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Command line: test on a photo or a video file
# ----------------------------------------------------------------------------
def _run_video(path, out_path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    det, trk, writer = BorderDetector(), BorderTracker(), None
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        borders, info = det.detect(frame)
        shown = trk.update(borders, info, frame.shape[1])
        target = trk.select_target(shown, frame.shape[1] / 2, frame.shape[1])
        vis = draw(frame, shown, info, target)
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        n += 1
    if writer:
        writer.release()
    print(f"{n} frames -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="photo or video file")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.input.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".h264")):
        _run_video(a.input, a.out or "borders_out.mp4")
    else:
        img = cv2.imread(a.input)
        det = BorderDetector()
        borders, info = det.detect(img)
        target = det.nearest_border(borders, target_x_px=img.shape[1] / 2)
        for i, b in enumerate(borders):
            mm = f"{b.x_mm:7.1f} mm" if b.x_mm is not None else ""
            end = "  END OF ROW" if b.is_end else ""
            print(f"{i:2d}  x={b.x_bottom:7.1f}px  lean={b.lean_deg:+5.1f}deg  score={b.score:.2f}  {mm}{end}")
        out = a.out or "borders_out.jpg"
        cv2.imwrite(out, draw(img, borders, info, target))
        print(f"{len(borders)} borders -> {out}")
