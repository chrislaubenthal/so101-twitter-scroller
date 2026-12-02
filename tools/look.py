"""See what is on the phone's screen, on this computer and within a fraction of a second.

The arm needs to know where things are before it taps: the words "Show more", the heart under a
post, whether a post has been opened by accident. A vision model in the cloud answers that in six
seconds; this module answers in about 0.3 s, with Apple's text recognition (the Vision framework,
through the small Swift program look.swift) and a little image processing:

    read_text     every word in the photo, with its outline
    find_display  the outline of the phone's display
    show_more     the "Show more" links
    find_rows     the row of buttons under each post, with the place of its heart
    opened_post   is this an opened post (and not the feed)?
    back_arrow    where the Back arrow of an opened post is
    own_rows      which row belongs to which post that the cloud model has read

The text recognition gets about one letter in ten wrong on these photos. That is enough to find
a button and to tell which post is which, and not enough to read the posts: that stays with
read_feed.py.

Usage:
    python tools/look.py photo.jpg                 # print what it sees
    python tools/look.py photo.jpg --mark out.jpg  # and draw it into a copy of the photo
"""

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "look.swift"
BINARY = HERE / "build" / "look"   # built on first use; build/ is not part of the repository

# Where things sit on the display of the X app, as fractions of the display (0..1 from the left / from the top).
# They belong to the phone: gestures/rig.json holds them ("x_app"), and without that file they are the ones
# measured on photos of an iPhone 16 Pro at standard text size, given here in the comments.
X_APP = rig.phone()["x_app"]
ROW_FIRST = float(X_APP["row_first"])   # 0.156: left edge of the reply button under a post: the first of the row, at the left of the text column
ROW_PITCH = tuple(float(v) for v in X_APP["row_pitch"])  # (0.160, 0.179): distance from one button to the next (reply, repost, like, views); the lens stretches
#                             the middle of the picture, so the pitch is taken from each row itself, within these limits
HEART = int(X_APP["heart"])              # 2: the like button is the third of the row
HEART_AIM = float(X_APP["heart_aim"])    # 0.028: tap this far right of the heart's left edge: the right half of the icon, towards its count
ROW_TOL = float(X_APP["row_tol"])        # 0.020: the first button counts as found if it starts this close to ROW_FIRST
ROW_FIT = float(X_APP["row_fit"])        # 0.012: ... and every further one this close to its place, one pitch on
ROW_HALF = float(X_APP["row_half"])      # 0.017: half the height of the strip that is cut out around a row
BACK_ARROW = tuple(float(v) for v in X_APP["back_arrow"])   # (0.068, 0.087): the Back arrow of an opened post
STRIP_W = 804          # the row strip is cut out this wide: 2 pixels per point of the display
PINK_SHARE = 0.25      # share of pink among the heart's pixels from which the post counts as liked
# Not in the rig file: where further things sit, measured on photos of the same phone (an iPhone 16 Pro, standard text size).
COMPOSE_AT = ((0.80, 0.96), (0.83, 0.98))   # where the round "+" for writing a post floats: u and v of its centre
COMPOSE_WIDE = (0.105, 0.165)               # its diameter in display widths (measured: 0.122 to 0.145)
TEXT_COLUMN = (0.10, 0.22)   # where a line of a post's text begins in the feed, right of the picture of its author (measured: 0.14 to 0.15)
TEXT_MARGIN = 0.08           # a line that begins left of this stands at the rim: an opened post, a profile (measured: 0.00 to 0.02)
LONG_TEXT = 8                # so many lines in the column, and at most one at the rim: one post's text fills the screen
SIDE_CLOSE = (0.90, 0.50)    # with the menu from the left edge open: the strip of the feed that stays in view at the right


class LookError(RuntimeError):
    """The text recognition could not be built or did not answer."""


# ----------------------------------------------------------------------------- text
def binary() -> Path:
    """The compiled text recognition; built if it is missing or older than its source."""
    if not BINARY.exists() or BINARY.stat().st_mtime < SOURCE.stat().st_mtime:
        BINARY.parent.mkdir(exist_ok=True)
        print("Building the local text recognition (once, a few seconds) ...", flush=True)
        try:
            built = subprocess.run(["xcrun", "swiftc", "-O", str(SOURCE), "-o", str(BINARY)],
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise LookError(f"The Swift compiler cannot be started ({e}). Are the Xcode Command Line Tools missing? "
                            "Install them with: xcode-select --install") from None
        if built.returncode:
            raise LookError("look.swift cannot be built:\n" + built.stderr[-800:])
    return BINARY


@dataclass
class Word:
    text: str
    quad: np.ndarray   # 4 corners (top-left, top-right, bottom-right, bottom-left), in photo pixels

    @property
    def centre(self) -> np.ndarray:
        return self.quad.mean(axis=0)


@dataclass
class Line:
    text: str
    conf: float
    box: tuple          # x0, y0, x1, y1 in photo pixels
    words: list = field(default_factory=list)

    @property
    def centre(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])


def read_text(photo: Path) -> list[Line]:
    """Every line of text in the photo, top to bottom."""
    try:
        done = subprocess.run([str(binary()), str(photo)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        found = json.loads(done.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        raise LookError(f"The text recognition did not answer ({e}).") from None
    if "error" in found:
        raise LookError(f"The text recognition cannot read {Path(photo).name} ({found['error']}).")
    lines = [Line(l["text"], l["conf"], tuple(l["box"]),
                  [Word(w["text"], np.array(w["quad"], dtype=float)) for w in l["words"]]) for l in found["lines"]]
    return sorted(lines, key=lambda l: (l.centre[1], l.centre[0]))


def norm(text: str) -> str:
    """Letters and digits only, lower case, no spaces: what two readings of the same words have in common."""
    return re.sub(r"[^\w]|_", "", unicodedata.normalize("NFKC", text).lower())


def alike(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


# ----------------------------------------------------------------------------- the display
@dataclass
class Display:
    """The lit area of the phone's display in a photo: four corners, top-left first, clockwise."""
    corners: np.ndarray
    sure: bool = True   # all four sides were seen in the photo (False: a known outline was laid onto what was seen)

    def __post_init__(self):
        import cv2

        unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(unit, self.corners.astype(np.float32))  # display fractions -> pixels
        self.Hi = np.linalg.inv(self.H)

    def at(self, u: float, v: float) -> np.ndarray:
        """The pixel at display fractions (u from the left, v from the top)."""
        p = self.H @ np.array([u, v, 1.0])
        return p[:2] / p[2]

    def uv(self, x: float, y: float) -> np.ndarray:
        """The display fractions of a pixel."""
        p = self.Hi @ np.array([x, y, 1.0])
        return p[:2] / p[2]

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.at(1, 0.5) - self.at(0, 0.5)))

    @property
    def height(self) -> float:
        return float(np.linalg.norm(self.at(0.5, 1) - self.at(0.5, 0)))

    def strip(self, img, v: float, half: float = ROW_HALF):
        """The band of the display around height v, cut out straight: STRIP_W pixels for the display's width."""
        import cv2

        rows = max(8, round(2 * half * self.height * STRIP_W / self.width))
        src = np.array([[0, 0], [STRIP_W, 0], [STRIP_W, rows], [0, rows]], dtype=np.float32)
        dst = np.array([self.at(0, v - half), self.at(1, v - half), self.at(1, v + half), self.at(0, v + half)], dtype=np.float32)
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(dst, src), (STRIP_W, rows), flags=cv2.INTER_LINEAR)


def outline(img):
    """The edge of the display's lit area: (the points of the edge, a map of every pixel's distance to it, whether
    the lit area runs out of the picture).

    The lit area is the largest bright area. One that touches the edge of the picture is taken only if
    there is no other (the white gripper touches it, but is far smaller than a display); its edge then
    ends where the picture ends, and what lies on the picture's rim is no edge of the display. None if
    there is no such area: a dark screen, or no phone in view.
    Bright, not white: with Night Shift on, or under warm light, a white page is salmon in the photo.
    """
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 150) & ((hsv[..., 1] < 90) | ((hsv[..., 2] > 190) & (hsv[..., 1] < 175)))).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # the lines of a cutting mat go
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    h, w = white.shape
    whole, cut = None, None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.06 * h * w:
            continue
        out = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if out and (cut is None or area > stats[cut][4]):
            cut = i
        if not out and (whole is None or area > stats[whole][4]):
            whole = i
    best = whole if whole is not None else cut
    if best is None:
        return None
    contour = max(cv2.findContours((labels == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                  key=cv2.contourArea)
    points = contour[:, 0, :]
    inside = (points[:, 0] > 2) & (points[:, 0] < w - 3) & (points[:, 1] > 2) & (points[:, 1] < h - 3)
    points = points[inside]
    if len(points) < 50:
        return None
    edge = np.full((h, w), 255, np.uint8)
    edge[points[:, 1], points[:, 0]] = 0
    return points.astype(float), cv2.distanceTransform(edge, cv2.DIST_L2, 3), best != whole


def along_sides(corners, lo: float, hi: float, n: int = 40) -> np.ndarray:
    """n points along the stretch lo..hi of each of the four sides: shape (4, n, 2)."""
    t = np.linspace(lo, hi, n)[:, None]
    return np.array([corners[k] + t * (corners[(k + 1) % 4] - corners[k]) for k in range(4)])


def distance_at(dist, points) -> np.ndarray:
    h, w = dist.shape
    xs = np.clip(np.round(points[..., 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(points[..., 1]).astype(int), 0, h - 1)
    return dist[ys, xs]


def free_fit(points):
    """Four straight sides around the edge points, with no idea of the display's shape: its corners, or None.

    The sides are fitted to the convex hull of the lit area, through the middle half of each side. So
    neither the rounded corners count, nor anything that reaches into the lit area from its rim: the
    stylus, a block of text or a picture that touches the bottom of the screen.
    """
    import cv2

    hull = cv2.convexHull(points.astype(np.float32))[:, 0, :].astype(float)
    if len(hull) < 4:
        return None
    rim = []
    for i in range(len(hull)):  # the hull as a row of points, one every two pixels
        a, b = hull[i], hull[(i + 1) % len(hull)]
        rim.append(a + np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 2)), endpoint=False)[:, None] * (b - a))
    rim = np.vstack(rim)
    box = cv2.boxPoints(cv2.minAreaRect(hull.astype(np.float32)))
    # the rough corners in order: top-left, top-right, bottom-right, bottom-left (the phone's top is up in the photo)
    box = box[np.argsort(box[:, 1])]
    top, bottom = box[:2][np.argsort(box[:2, 0])], box[2:][np.argsort(box[2:, 0])]
    rough = np.array([top[0], top[1], bottom[1], bottom[0]], dtype=float)
    reach = 0.15 * min(np.linalg.norm(rough[1] - rough[0]), np.linalg.norm(rough[2] - rough[1])) + 6
    sides = []
    for k in range(4):
        a, b = rough[k], rough[(k + 1) % 4]
        along = (b - a) / np.linalg.norm(b - a)
        t = (rim - a) @ along / np.linalg.norm(b - a)
        off = np.abs((rim - a) @ np.array([-along[1], along[0]]))
        near = rim[(t > 0.25) & (t < 0.75) & (off < reach)]
        if len(near) < 10:
            return None
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        sides.append((np.array([x0, y0], dtype=float), np.array([vx, vy], dtype=float)))
    corners = []
    for k in range(4):  # corner k is where side k-1 meets side k
        (p, d), (q, e) = sides[k - 1], sides[k]
        det = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(det) < 1e-9:
            return None
        s = ((q - p)[0] * (-e[1]) - (q - p)[1] * (-e[0])) / det
        corners.append(p + s * d)
    return np.array(corners)


def settle(corners, dist):
    """Shift and turn a display outline of known shape until it lies on the edge: (its corners there, the share
    of the outline that then lies on the edge, 0..1).

    What is minimised is the mean distance of the outline's sides to the edge, in pixels, where no point
    counts for more than 8: a picture in the feed that reaches the display's rim, or the stylus, hide part
    of the edge and must not pull the outline towards them.
    """
    centre = corners.mean(axis=0)

    def moved(dx, dy, deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return (corners - centre) @ np.array([[c, s], [-s, c]]) + centre + (dx, dy)

    def cost(c):
        return float(np.minimum(distance_at(dist, along_sides(c, 0.12, 0.88)), 8.0).mean())

    best = (cost(corners), 0.0, 0.0, 0.0)
    for step, turn, n in ((10.0, 2.0, 6), (2.5, 0.5, 4), (0.6, 0.12, 4)):  # coarse to fine, around the best so far
        _, x0, y0, a0 = best
        for dx in x0 + step * np.arange(-n, n + 1):
            for dy in y0 + step * np.arange(-n, n + 1):
                for deg in a0 + turn * np.arange(-3, 4):
                    c = cost(moved(dx, dy, deg))
                    if c < best[0]:
                        best = (c, dx, dy, deg)
    there = moved(*best[1:])
    return there, float((distance_at(dist, along_sides(there, 0.12, 0.88)) < 4.0).mean())


STAYED_PX = 12.0       # upper corners of the display within this of where they were: the phone has not moved


def same_shape(corners, known, tolerance: float = 0.07) -> bool:
    """Do these four corners span the same quadrilateral as the known ones, give or take a shift, a turn and the
    little that perspective changes when the phone lies a few centimetres elsewhere?"""
    a, b = np.asarray(corners, dtype=float), np.asarray(known, dtype=float)
    sides = lambda c: np.array([np.hypot(*(c[(i + 1) % 4] - c[i])) for i in range(4)] + [np.hypot(*(c[2] - c[0])), np.hypot(*(c[3] - c[1]))])   # noqa: E731
    return bool(np.abs(sides(a) / np.maximum(sides(b), 1.0) - 1.0).max() <= tolerance)


def find_display(img, like: Display | None = None) -> Display | None:
    """The display in a photo of a phone that shows a light screen; None if it cannot be made out.

    `like`: the display as it was found before (in an earlier photo, or when the tap map was measured).
    The phone hardly moves between photos, so where this photo shows only part of the edge, the known
    outline is shifted and turned onto the part that is there.

    The bottom side is the doubtful one: a picture in the feed or a dark bar often reaches the rim
    there. The result's `sure` says whether all four sides were seen in this photo itself. With a doubtful
    bottom the outline is still good for everything that is measured from the top and the sides.
    """
    found = outline(img)
    if found is None:
        return None
    points, dist, runs_out = found
    TOP, RIGHT, BOTTOM, LEFT = range(4)
    free = seen = None
    corners = None if runs_out else free_fit(points)   # a display that leaves the picture has no four sides to fit
    if corners is not None:
        candidate = Display(corners)
        # per side: how much of its middle half lies on the edge (the lens bends a long side by a few pixels)
        seen = (distance_at(dist, along_sides(corners, 0.25, 0.75)) < 5.0).mean(axis=1)
        if 1.7 < candidate.height / max(candidate.width, 1.0) < 2.7 and min(seen[TOP], seen[RIGHT], seen[LEFT]) >= 0.7:
            free = corners
    laid = None
    if like is not None:
        corners, on_edge = settle(like.corners, dist)
        if on_edge >= 0.55:   # a whole side may be hidden (a quarter of the outline), and a bit more by the stylus
            laid = corners
        # The phone has not moved if the upper corners are where they were. A display is stiff: an outline that
        # then has other proportions than the known one has caught some other edge further down (white tape
        # around the phone, a bright picture that reaches the rim), and the known outline is the better one.
        if free is not None and np.abs(free[:2] - like.corners[:2]).max() < STAYED_PX and not same_shape(free, like.corners):
            return Display(like.corners, sure=False)
    if free is not None and seen[BOTTOM] >= 0.7:
        # a dark bar across the bottom of the screen looks like the display's rim: believe the known shape if it fits
        if laid is not None and np.abs(free[2:] - laid[2:]).max() > 0.035 * np.linalg.norm(free[1] - free[0]):
            return Display(laid, sure=False)
        return Display(free)
    if laid is not None:
        return Display(laid, sure=False)
    return Display(free, sure=False) if free is not None else None


# ----------------------------------------------------------------------------- what is on the screen
@dataclass
class Target:
    """Something to tap: where it is in the photo, and what it is."""
    xy: np.ndarray
    what: str
    key: str = ""       # tells two targets of the same kind apart (the words before a "Show more")


def is_blue(img, quad) -> bool:
    """A link: the ink inside this outline is blue, not black.

    Judged against the paper right around the letters, so a tinted screen or a camera that balances for the
    lamp does not matter: black ink takes the same share from every colour of the paper, blue ink leaves
    more of the blue. (Measured on real photos: links 0.06, ordinary text 0.00 +- 0.01.)
    """
    x0, y0 = np.floor(quad.min(axis=0)).astype(int)
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
    patch = img[max(0, y0):y1 + 1, max(0, x0):x1 + 1].astype(float)
    if patch.size == 0:
        return False
    grey = patch.mean(axis=2)
    top = np.percentile(grey, 90)
    ink, paper = grey < top - 25, grey >= top - 5           # the letters, and the paper around them
    if ink.sum() < 12 or paper.sum() < 12:
        return False
    share = [patch[..., c][ink].mean() / max(1.0, patch[..., c][paper].mean()) for c in range(3)]   # b, g, r
    return share[0] - share[2] > 0.028


def show_more(img, lines: list[Line]) -> list[Target]:
    """The "Show more" links at the end of shortened posts, top to bottom.

    The two words at the end of a line, read well enough, are the link whatever their colour looks like (with
    Night Shift on, the camera cannot tell blue from black). "Show" alone, the rest covered, must be blue.
    """
    found = []
    for line in lines:
        words = line.words
        for i, word in enumerate(words):
            text = norm(word.text)
            joined = alike(text, "showmore") >= 0.75 and i == len(words) - 1          # read as one word
            if not joined and (alike(text, "show") < 0.75 or i < len(words) - 2):
                continue  # the link ends its line: "Show more", or "Show" alone when something covers the rest
            more = words[i + 1] if i + 1 < len(words) and not joined else None
            if more is not None and alike(norm(more.text), "more") < 0.6:
                continue
            both = joined or (more is not None and alike(norm(more.text), "more") >= 0.75)
            if not both and not is_blue(img, word.quad):
                continue  # the word "show" at the end of an ordinary sentence
            quad = np.vstack([word.quad, more.quad]) if more is not None else word.quad
            found.append(Target(quad.mean(axis=0), "show more", norm(" ".join(w.text for w in words[:i]))[-40:]))
    return found


def opened_post(lines: list[Line], display: Display | None) -> bool:
    """True if the screen shows one opened post with its replies rather than the feed.

    Signs: the field "Post your reply" at the bottom; the title "Post" at the top; the menu
    "Most relevant" under the post; the line with the date and the number of views. One sign alone
    can be a misreading; the reply field is the exception, nothing in the feed looks like it.
    """
    def place(line):
        return display.uv(*line.centre) if display else np.array([0.5, 0.5])

    reply = title = relevant = views = False
    for line in lines:
        text, (u, v) = norm(line.text), place(line)
        if len(text) >= 9 and alike(text, "postyourreply") >= 0.72 and (display is None or v > 0.6):
            reply = True
        if alike(text, "post") >= 0.75 and (display is None or (v < 0.14 and u < 0.62)):
            title = True
        if alike(text, "relevant") >= 0.75 or alike(text, "mostrelevant") >= 0.75:
            relevant = True
        if text.endswith(("views", "view")) and sum(c.isdigit() for c in text) >= 4:
            views = True
    return reply or sum((title, relevant, views)) >= 2


def title_bar(lines: list[Line], display: Display) -> float | None:
    """The height (0..1 of the display) of the bar that carries the title "Post", or None if it is not in view.

    An opened post hides that bar, and the Back arrow with it, as soon as it is scrolled down; it comes
    back when the page is pulled down a little.
    """
    for line in lines:
        lu, lv = display.uv(*line.centre)
        if alike(norm(line.text), "post") >= 0.75 and lv < 0.14 and lu < 0.62:
            return float(lv)
    return None


def back_arrow(lines: list[Line], display: Display) -> Target:
    """Where the Back arrow of an opened post is: at the left of the bar that carries the title "Post"."""
    u, v = BACK_ARROW
    seen = title_bar(lines, display)
    if seen is not None:
        v = seen  # the arrow sits at the height of the title
    return Target(display.at(u, v), "back")


def compose_button(img, display: Display) -> np.ndarray | None:
    """Where the round blue button for writing a post ("+") is, or None if it is not in view.

    It floats over the feed at the lower right, also when a long post fills the whole screen and no row of
    buttons is in view. An opened post, a picture, an advertiser's page and the menu from the left edge do not
    have it. (A profile has it too, and a menu that hangs over the feed leaves it showing.)

    `img`: the photo with the paper white made white (balanced). Looked for is a filled blue disc of the
    button's size at its place; a blue picture underneath that runs into it hides it, which errs on the safe side.
    """
    import cv2

    (u0, u1), (v0, v1) = COMPOSE_AT
    pad = COMPOSE_WIDE[1]
    quad = np.array([display.at(u, v) for u, v in ((u0 - pad, v0 - pad), (u1 + pad, v0 - pad), (u1 + pad, v1 + pad), (u0 - pad, v1 + pad))])
    x0, y0 = np.maximum(np.floor(quad.min(axis=0)).astype(int), 0)
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    blue = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (92, 110, 120), (118, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))   # the white "+" in the middle
    n, _, stats, centres = cv2.connectedComponentsWithStats(blue)
    for k in range(1, n):
        w, h, area = (float(stats[k, c]) for c in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
        if not COMPOSE_WIDE[0] <= max(w, h) / display.width <= COMPOSE_WIDE[1]:
            continue
        if min(w, h) / max(w, h) < 0.8 or not 0.7 <= area / (np.pi / 4 * w * h) <= 1.1:   # round, and filled
            continue
        centre = centres[k] + (x0, y0)
        u, v = display.uv(*centre)
        if u0 <= u <= u1 and v0 <= v <= v1:
            return centre
    return None


MENU = ("notinterestedin", "viewpost", "interactions", "reportpost", "markasspam", "requestcommunitynote")


def menu_open(lines: list[Line]) -> bool:
    """True if the menu of a post hangs over the screen (a tap that was held too long brings it up, together
    with a preview of the opened post). Its entries break over two lines; two of them, read well enough, count."""
    texts = [norm(line.text) for line in lines]
    found = sum(any(len(text) >= 6 and (alike(text, entry) >= 0.78 or entry in text) for text in texts) for entry in MENU)
    return found >= 2


SIDE_MENU = ("profile", "subscription", "premium", "history", "calls", "communities", "lists", "spaces", "creatorstudio",
             "bookmarks", "settingsandprivacy", "helpcentre")   # "Help Center" is alike enough to count, and counts once


def side_menu(lines: list[Line]) -> bool:
    """True if the menu from the left edge covers the feed (Profile, History, Lists, ... one under the other).

    A touch on the round picture at the top left of the feed brings it up. That is where the Back arrow of an
    opened post sits: a tap on Back that the phone takes for two touches closes the post with the first and
    opens this menu with the second. Back does not close it (at that place the menu shows the owner's picture,
    which leads to the profile); a tap on the strip of the feed that stays in view at the right does.
    """
    texts = [norm(line.text) for line in lines]
    return sum(any(alike(text, entry) >= 0.85 for text in texts) for entry in SIDE_MENU) >= 3


def text_lines(lines: list[Line], display: Display) -> tuple[int, int]:
    """How many long lines of text begin in the column of a feed post's text, and how many at the rim of the display.

    In the feed a post's text stands right of the picture of its author. The text of an opened post and the
    description on a profile begin at the rim. (A line whose beginning the stylus hides begins further right
    than either and is not counted.)
    """
    column = rim = 0
    for line in lines:
        y = (line.box[1] + line.box[3]) / 2
        (u0, v), (u1, _) = display.uv(line.box[0], y), display.uv(line.box[2], y)
        if not 0.08 < v < 0.92 or u1 - u0 < 0.3:
            continue
        column += int(TEXT_COLUMN[0] <= u0 <= TEXT_COLUMN[1])
        rim += int(u0 < TEXT_MARGIN)
    return column, rim


# ----------------------------------------------------------------------------- the row of buttons under a post
@dataclass
class Row:
    v: float                   # height on the display, 0..1
    heart: np.ndarray          # where to tap to like, in photo pixels
    liked: bool                # the heart is already pink
    pink: float                # share of pink among the heart's pixels
    starts: list               # where the buttons were found, as display fractions (None = not found)
    text: str = ""             # the words between the row above and this one: the post this row belongs to


def count_like(line: Line, display: Display) -> bool:
    """A scrap of text that may be part of a row of buttons: short, low, with a digit in it."""
    text = line.text.replace(" ", "")
    return (len(text) <= 14 and any(c.isdigit() for c in text)
            and line.box[3] - line.box[1] < 0.05 * display.height)


def groups(strip) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Runs of ink along the strip: [(first column, last column)], and the ink mask."""
    import cv2

    grey = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(float)
    paper = cv2.blur(cv2.dilate(grey.astype(np.uint8), np.ones((15, 15), np.uint8)), (31, 31)).astype(float)
    ink = (paper - grey) > 22
    ink[:, :int(0.09 * STRIP_W)] = False      # the avatar column: a profile picture is not a button
    cols = ink.sum(axis=0) >= 2
    runs, start, gap, max_gap = [], None, 0, round(0.027 * STRIP_W)
    for x, on in enumerate(cols):
        if on:
            start, gap = (x if start is None else start), 0
            end = x
        elif start is not None:
            gap += 1
            if gap > max_gap:
                runs.append((start, end))
                start = None
    if start is not None:
        runs.append((start, end))
    return [r for r in runs if r[1] - r[0] >= 6], ink


def button_starts(runs) -> list | None:
    """Where the four buttons start (as fractions of the strip), if these groups of ink are a row of buttons.

    A row of buttons is four groups one pitch apart, the first at the left of the text column. The heart
    must be among them and at most one of the others may be missing (hidden by the stylus, say).
    """
    firsts = np.array([r[0] / STRIP_W for r in runs])
    if len(firsts) < 3 or max(r[1] - r[0] for r in runs) > 0.22 * STRIP_W:
        return None  # a group as wide as that is a line of text or a picture, not a button with its count
    best, best_score = None, (0, 0.0)
    for first in np.arange(ROW_FIRST - ROW_TOL, ROW_FIRST + ROW_TOL + 1e-9, 0.004):
        for pitch in np.arange(ROW_PITCH[0], ROW_PITCH[1] + 1e-9, 0.003):
            want = first + pitch * np.arange(4)
            off = np.abs(firsts[None, :] - want[:, None])           # (button, group)
            hit = off.min(axis=1) <= ROW_FIT
            score = (int(hit.sum()), -float(off.min(axis=1)[hit].sum()))
            if hit[HEART] and hit.sum() >= 3 and score > best_score:
                best_score = score
                best = [float(firsts[off[k].argmin()]) if hit[k] else None for k in range(4)]
    return best


def read_row(img, display: Display, v: float) -> Row | None:
    """The row of buttons at display height v, or None if what is there is not such a row."""
    strip = display.strip(img, v)
    runs, ink = groups(strip)
    starts = button_starts(runs)
    if starts is None:
        return None
    x0 = round(starts[HEART] * STRIP_W)
    icon = slice(x0, min(STRIP_W, x0 + round(0.05 * STRIP_W)))   # the heart itself, about 18 points wide
    rows = np.nonzero(ink[:, icon].sum(axis=1))[0]
    if len(rows) == 0:
        return None
    dv = ((rows.min() + rows.max()) / 2 / ink.shape[0] - 0.5) * 2 * ROW_HALF
    patch = strip[rows.min():rows.max() + 1, icon].astype(float)
    b, g, r = patch[..., 0], patch[..., 1], patch[..., 2]
    coloured = (r - g > 45) & (r > 120) & (r - b > 10)            # the pink of a liked heart
    marked = ink[rows.min():rows.max() + 1, icon] | coloured
    pink = float(coloured.sum() / max(1, marked.sum()))
    heart = display.at(starts[HEART] + HEART_AIM, v + dv)
    return Row(v + dv, heart, pink >= PINK_SHARE, pink, starts)


def find_rows(img, lines: list[Line], display: Display) -> list[Row]:
    """The rows of buttons (reply, repost, like, views) under the posts of a feed, top to bottom.

    The counts next to the buttons are text, so the text recognition finds where rows may be;
    whether there really is a row is decided by its shape: four groups of ink at the places
    where the four buttons start.
    """
    heights = sorted(float(display.uv(*line.centre)[1]) for line in lines if count_like(line, display))
    rows: list[Row] = []
    for v in heights:
        if not 0.03 < v < 0.99 or any(abs(v - row.v) < 1.2 * ROW_HALF for row in rows):
            continue
        row = read_row(img, display, v)
        if row is not None and not any(abs(row.v - other.v) < 1.2 * ROW_HALF for other in rows):
            rows.append(row)
    rows.sort(key=lambda row: row.v)
    previous = 0.0
    for row in rows:  # the words above a row, down from the row before it, are the post it belongs to
        row.text = " ".join(line.text for line in lines if not count_like(line, display)
                            and previous + ROW_HALF < display.uv(*line.centre)[1] < row.v - 0.5 * ROW_HALF)
        previous = row.v
    return rows


def trigrams(text: str) -> set[str]:
    text = norm(text)
    return {text[i:i + 3] for i in range(len(text) - 2)}


def own_rows(rows: list[Row], posts: list[dict]) -> dict[int, Row]:
    """Which row belongs to which post: {index of the post: its row}.

    `posts` are the posts a reading of the same photo returned (author, handle, text, quoted_text).
    A row is given to the post whose words are found above it. A post with too few words in view,
    or a row that two posts fit about equally well, gets nothing: better no tap than a tap on the
    wrong post.
    """
    owned: dict[int, Row] = {}
    for row in rows:
        seen = trigrams(row.text)
        scores = []
        for i, post in enumerate(posts):
            said = trigrams(" ".join(str(post.get(k, "")) for k in ("author", "handle", "text", "quoted_author", "quoted_text")))
            small = min(len(seen), len(said))
            scores.append((len(seen & said) / small if small >= 12 else 0.0, i))
        scores.sort(reverse=True)
        if scores and scores[0][0] >= 0.45 and (len(scores) == 1 or scores[0][0] >= scores[1][0] + 0.15):
            if scores[0][1] not in owned:
                owned[scores[0][1]] = row
    return owned


# ----------------------------------------------------------------------------- everything at once
@dataclass
class View:
    """What one photo shows, as far as this module can tell."""
    lines: list
    display: Display | None
    opened: bool
    links: list            # "Show more" targets
    rows: list
    seconds: float
    compose: np.ndarray | None = None   # the feed's "+" button, if it is in view
    menu: bool = False                  # a post's menu hangs over the screen
    text: tuple = (0, 0)                # long lines of text in the column of a feed post, and at the rim
    side: bool = False                  # the menu from the left edge covers the feed

    @property
    def long_text(self) -> bool:
        """The feed, with the text of one long post filling the whole screen: no row of buttons is in view, but
        the feed's "+" button is, nothing lies over the feed, and the lines stand in the column of a feed post.
        (To a reader in the cloud such a screen can look like an opened post.)"""
        return (self.compose is not None and not self.rows and not self.opened and not self.menu
                and self.text[0] >= LONG_TEXT and self.text[1] <= 1)


def balanced(img, display: Display):
    """The photo with the display's paper white made white.

    The blue of a link and the pink of a liked heart are judged by colour. Night Shift, True Tone, or a
    camera that balances for the lamp over the table tint the whole screen; what the page shows as white
    then tells how.
    """
    import cv2

    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(display.corners).astype(np.int32), 1)
    paper = img[(mask == 1) & (img.min(axis=2) > 120)]
    if len(paper) < 2000:        # a dark screen: nothing to judge by
        return img
    white = np.median(paper, axis=0)
    gain = np.clip(white.max() / np.maximum(white, 1.0), 1.0, 2.2)
    if gain.max() < 1.04:
        return img
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def look(img, photo: Path, display: Display | None = None) -> View:
    """Look at a photo (`img` is the picture, `photo` the file it was saved as).

    `display`: the display's outline if it is known already. The phone does not move during a run, and a
    dark screen (an opened video) shows no outline of its own.
    """
    t0 = time.perf_counter()
    lines = read_text(photo)
    found = find_display(img, display)
    if found is None and display is not None:  # a dark screen has no outline: the phone lies where it lay
        found = Display(display.corners, sure=False)
    display = found
    if display is not None:
        img = balanced(img, display)
    rows = find_rows(img, lines, display) if display else []
    compose, menu = compose_button(img, display) if display else None, menu_open(lines)
    # An opened post has no "+" button. With the button in view and no menu over the screen, the words that speak
    # for an opened post stand in a picture: somebody posted a screenshot of a post.
    opened = opened_post(lines, display) and (compose is None or menu)
    return View(lines, display, opened, show_more(img, lines), rows, time.perf_counter() - t0, compose, menu,
                text_lines(lines, display) if display else (0, 0), side_menu(lines))


def mark(img, view: View):
    """A copy of the photo with everything drawn in that was found."""
    import cv2

    out = img.copy()
    if view.display:
        cv2.polylines(out, [view.display.corners.astype(np.int32)], True, (0, 200, 255), 2)
    for link in view.links:
        cv2.drawMarker(out, tuple(int(v) for v in link.xy), (255, 0, 0), cv2.MARKER_CROSS, 26, 2)
    for row in view.rows:
        a, b = view.display.at(0.02, row.v), view.display.at(0.98, row.v)
        cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 160, 0), 1)
        cv2.drawMarker(out, tuple(int(v) for v in row.heart), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 22, 2)
    if view.compose is not None:
        cv2.circle(out, tuple(int(v) for v in view.compose), int(0.08 * view.display.width), (0, 200, 255), 2)
    return out


def main():
    import cv2

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photo", type=Path, help="A photo of the iPhone, upright (the way swipe.py --rotate stores it)")
    p.add_argument("--mark", type=Path, default=None, metavar="FILE", help="Draw what was found into a copy of the photo")
    p.add_argument("--text", action="store_true", help="Also print every recognised line of text")
    args = p.parse_args()
    img = cv2.imread(str(args.photo))
    if img is None:
        raise SystemExit(f"{args.photo} cannot be read as an image.")
    try:
        view = look(img, args.photo)
    except LookError as e:
        raise SystemExit(str(e)) from None
    print(f"{args.photo.name}: {len(view.lines)} lines of text in {view.seconds:.2f} s")
    if view.display:
        print(f"Display: {view.display.width:.0f} x {view.display.height:.0f} pixels, corners "
              + " ".join(f"({x:.0f},{y:.0f})" for x, y in view.display.corners))
    else:
        print("Display: not found (dark screen, or the iPhone is not completely in the picture).")
    print("Screen: " + ("an opened post" if view.opened else "no opened post recognised")
          + (", the feed's «+» button is in view" if view.compose is not None else "")
          + (", a menu lies over it" if view.menu else "")
          + (", the menu from the left edge is open" if view.side else "")
          + (", one long post fills the screen" if view.long_text else ""))
    for link in view.links:
        print(f"Show more at ({link.xy[0]:.0f}, {link.xy[1]:.0f})   after: …{link.key}")
    for row in view.rows:
        print(f"Button row at height {row.v:.3f}: heart at ({row.heart[0]:.0f}, {row.heart[1]:.0f})"
              + (f", already liked (pink {100 * row.pink:.0f} %)" if row.liked else "") + f"   Post: {row.text[:60]}")
    if args.text:
        for line in view.lines:
            print(f"  {line.box[0]:4d} {line.box[1]:4d}  {line.text}")
    if args.mark:
        cv2.imwrite(str(args.mark), mark(img, view))
        print(f"Marked: {args.mark}")


if __name__ == "__main__":
    sys.exit(main())
