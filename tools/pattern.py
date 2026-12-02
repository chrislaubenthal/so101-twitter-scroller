"""A dot pattern on the phone, seen by the camera: where the page is in the photo, and how the photo moves
when the arm hangs a little differently.

The page (tools/phone_page.html, scene "grid") draws black dots at places it reports. Finding those dots in
a photo ties page points to photo pixels:

    PageMap       page point <-> photo pixel, for the place where the phone lies while it is measured
    Registration  the same scene photographed with the arm a fraction of a degree off its photo pose looks
                  shifted and slightly turned. Measured once per joint, that turns "the encoders say the arm
                  hangs 0.3 degrees low" into "this photo is shifted by 7 pixels", and back to the pixels of
                  the reference pose.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig  # noqa: E402

# Both belong to the phone (gestures/rig.json; without it: an iPhone 16 Pro, 402 x 874 points, with the page
# starting 60, 0, 30 or 95 points below the top of the screen: Safari, full screen, in between).
TOP_GUESSES = tuple(float(v) for v in rig.phone()["page_top_pt"])   # points the page may start below the top of the screen
SCREEN_PT = tuple(float(v) for v in rig.phone()["screen_pt"])       # the whole screen in points


def blobs(img, lo_area: float, hi_area: float):
    """Dark, round spots on the lit display: an array of (x, y, area)."""
    import cv2

    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    lit = cv2.morphologyEx((grey > 140).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((51, 51), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lit)
    if n < 2:
        return np.empty((0, 3))
    display = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    level = float(np.median(grey[display & (grey > 140)]))
    dark = ((grey < 0.62 * level) & display).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not lo_area <= area <= hi_area or not 0.6 <= w / h <= 1.65 or area < 0.55 * w * h:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        weight = (level - grey[y:y + h, x:x + w][ys, xs]).astype(float)   # darker pixels count more: sub-pixel centre
        out.append((x + float((xs * weight).sum() / weight.sum()), y + float((ys * weight).sum() / weight.sum()), float(area)))
    return np.array(out).reshape(-1, 3)


def match(img, page_dots, r_pt: float, display=None, guess=None, tolerance: float = 55.0, top: float | None = None):
    """Find the page's dots in the photo: (page points, photo pixels) of those found, and the homography page -> pixel.

    `display`: look.Display, for a first idea of where the page lies. `guess`: a homography from an earlier
    photo instead. Dots hidden by the stylus are simply missing from the result. `top`: how far below the top
    of the screen the page starts, in points; unknown (None), several guesses are tried and the one that
    finds most dots is taken (a browser page starts below the status bar, one opened from the home screen
    may fill the screen).
    """
    import cv2

    page_dots = np.asarray(page_dots, dtype=float)
    if guess is None and top is None:
        best = (np.empty((0, 2)), np.empty((0, 2)), None)
        for t in TOP_GUESSES:
            found = match(img, page_dots, r_pt, display=display, tolerance=tolerance, top=t)
            if len(found[0]) > len(best[0]):
                best = found
            if len(best[0]) >= 0.8 * len(page_dots):
                break
        return best
    if guess is None:
        if display is None:
            raise ValueError("Neither the outline of the display nor an earlier match.")
        px_per_pt = display.width / SCREEN_PT[0]
        first = np.array([display.at(x / SCREEN_PT[0], (y + top) / SCREEN_PT[1]) for x, y in page_dots])
    else:
        first = cv2.perspectiveTransform(page_dots.reshape(-1, 1, 2).astype(np.float64), guess).reshape(-1, 2)
        px_per_pt = float(np.sqrt(abs(np.linalg.det(guess[:2, :2] / guess[2, 2]))))
    area = np.pi * (r_pt * px_per_pt) ** 2
    found = blobs(img, 0.35 * area, 2.6 * area)
    if len(found) < 4:
        return np.empty((0, 2)), np.empty((0, 2)), None
    H = None
    for tol in (tolerance, 18.0, 10.0):   # generous: the lens bends the pattern by several pixels against any homography
        want = first if H is None else cv2.perspectiveTransform(page_dots.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        pairs = []
        for k, p in enumerate(want):
            d = np.hypot(*(found[:, :2] - p).T)
            j = int(np.argmin(d))
            if d[j] <= tol:
                pairs.append((k, j))
        # one blob for one dot: keep the nearest claim
        best = {}
        for k, j in pairs:
            d = float(np.hypot(*(found[j, :2] - want[k])))
            if j not in best or d < best[j][1]:
                best[j] = (k, d)
        ks = np.array([k for k, _ in best.values()], dtype=int)
        js = np.array(list(best.keys()), dtype=int)
        if len(ks) < 4:
            return np.empty((0, 2)), np.empty((0, 2)), None
        H, mask = cv2.findHomography(page_dots[ks], found[js, :2], cv2.RANSAC, 16.0 if tol > 18 else 10.0)
        if H is None:
            return np.empty((0, 2)), np.empty((0, 2)), None
        keep = mask.ravel().astype(bool)
        ks, js = ks[keep], js[keep]
    return page_dots[ks], found[js, :2], H


class PageMap:
    """Page point <-> photo pixel, fitted to the dots: a homography, bent by a cubic surface for what the lens adds."""

    def __init__(self, page, pixel):
        import cv2

        self.page, self.pixel = np.asarray(page, dtype=float), np.asarray(pixel, dtype=float)
        self.H, _ = cv2.findHomography(self.page, self.pixel, 0)
        self.Hinv = np.linalg.inv(self.H)
        self.bend = self._fit(self.page, self.pixel - self._h(self.H, self.page))          # page -> what the lens adds
        self.unbend = self._fit(self.pixel, self.page - self._h(self.Hinv, self.pixel))    # pixel -> what it takes away

    @staticmethod
    def _h(H, xy):
        xy = np.atleast_2d(xy)
        q = np.hstack([xy, np.ones((len(xy), 1))]) @ H.T
        return q[:, :2] / q[:, 2:3]

    @staticmethod
    def _terms(xy):
        x, y = (np.atleast_2d(xy) / 500.0).T
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], axis=1)

    def _fit(self, src, rest):
        terms = self._terms(src)
        if len(src) < 2 * terms.shape[1]:      # too few dots to bend anything: the homography alone
            return np.zeros((terms.shape[1], 2))
        coef, *_ = np.linalg.lstsq(terms, rest, rcond=None)
        return coef

    def to_pixel(self, page) -> np.ndarray:
        page = np.atleast_2d(np.asarray(page, dtype=float))
        return self._h(self.H, page) + self._terms(page) @ self.bend

    def to_page(self, pixel) -> np.ndarray:
        pixel = np.atleast_2d(np.asarray(pixel, dtype=float))
        return self._h(self.Hinv, pixel) + self._terms(pixel) @ self.unbend

    def error(self) -> float:
        """How far the dots lie from the fitted map, in pixels (rms)."""
        return float(np.sqrt(np.mean(np.sum((self.to_pixel(self.page) - self.pixel) ** 2, axis=1))))

    def dump(self) -> dict:
        return {"page": np.round(self.page, 2).tolist(), "pixel": np.round(self.pixel, 2).tolist()}

    @classmethod
    def load(cls, data: dict) -> "PageMap":
        return cls(data["page"], data["pixel"])


class Registration:
    """What a photo taken a little off the photo pose shows, in the pixels of a photo taken exactly at it.

    For every joint an affine map G says how a pixel moves per degree that joint is off:
    pixel_seen = pixel_ref + sum_j dq_j * G_j @ (x, y, 1). Fitted from photos of the dot pattern taken with
    one joint deliberately off.
    """

    def __init__(self, target, generators):
        self.target = np.asarray(target, dtype=float)[:5]           # the measured pose of the reference photo
        self.G = np.asarray(generators, dtype=float).reshape(5, 2, 3)

    @staticmethod
    def fit_joint(ref_pixels, seen_pixels, dq: float) -> np.ndarray:
        """The 2x3 generator from the same dots seen at the reference pose and with one joint off by dq degrees."""
        ref, seen = np.asarray(ref_pixels, dtype=float), np.asarray(seen_pixels, dtype=float)
        A = np.hstack([ref, np.ones((len(ref), 1))])
        G, *_ = np.linalg.lstsq(A, (seen - ref) / dq, rcond=None)
        return G.T

    def shift(self, pixel, measured) -> np.ndarray:
        """How far a pixel of the reference photo appears displaced when the arm's measured pose is `measured`."""
        pixel = np.atleast_2d(np.asarray(pixel, dtype=float))
        dq = np.asarray(measured, dtype=float)[:5] - self.target
        A = np.hstack([pixel, np.ones((len(pixel), 1))])
        return sum(dq[j] * (A @ self.G[j].T) for j in range(5))

    def to_reference(self, pixel, measured) -> np.ndarray:
        """A pixel of a photo taken at `measured`, as the reference photo would show it."""
        pixel = np.atleast_2d(np.asarray(pixel, dtype=float))
        out = pixel - self.shift(pixel, measured)
        return pixel - self.shift(out, measured)     # one more round: the shift is asked for where the pixel belongs

    def from_reference(self, pixel, measured) -> np.ndarray:
        pixel = np.atleast_2d(np.asarray(pixel, dtype=float))
        return pixel + self.shift(pixel, measured)

    def dump(self) -> dict:
        return {"target": np.round(self.target, 3).tolist(), "generators": np.round(self.G, 6).tolist()}

    @classmethod
    def load(cls, data: dict) -> "Registration":
        return cls(data["target"], data["generators"])
