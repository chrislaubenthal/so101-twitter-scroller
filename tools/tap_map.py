"""Tap anywhere the camera sees: a map from a spot in the photo to the arm pose whose stylus lands on it.

The camera rides on the arm and always photographs from the same pose (the gesture's photo pose).
A spot in that photo is therefore always the same spot on the table, wherever the phone lies, and
one arm pose puts the stylus on it. So the map does not care where the phone lies, only how much
of the table it has measured. It is not computed from the arm's geometry but measured:

    teach      show nine touch poses with the leader, spread over the display
    calibrate  the arm taps each of them; the phone marks where the stylus landed, a photo shows where
               that is in the picture. A smooth surface through these pairs is the map.
    check      the arm taps spots it has never been shown; the photos tell how far off it lands
    extend     the phone lies somewhere else now: the arm measures the map there too, by itself
    tap        one tap in the real app, to try it out: at a pixel, on "Show more", on a heart, on Back

For teach, calibrate and check the phone shows a white page that marks every touch with a black dot
(phone_page.html; served by tools/phone.py if that is running, else by this tool while it runs; the
phone opens it in Safari). The dot is how the camera sees where the stylus really landed. What is
measured is the whole tap as it is driven later: down from above along the gesture's lowering motion,
with all the play and sag of the arm.

`python tools/bench.py glass` measures the same map without photos of dots: the page itself reports
where every tap lands, also where the stylus hides the display from the camera. It also finds out
which joint motion is straight down at every spot. A map measured that way taps firmly without sliding.

The map belongs to its gesture (gestures/<name>.tapmap.json): to its photo pose, its P gain and its
lowering motion. Show one of them again and the map has to be measured again.

Usage:
    python tools/tap_map.py page                         # only the page: does the phone reach this computer?
    python tools/tap_map.py teach
    python tools/tap_map.py calibrate --rotate 90
    python tools/tap_map.py check
    python tools/tap_map.py extend                       # after moving the phone a few centimetres
    python tools/tap_map.py tap --text "Show more"      # in the X app
    python tools/tap_map.py tap --heart --dry            # only hover over the first heart
"""

import argparse
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_shot  # noqa: E402
import phone as phone_page  # noqa: E402
import rig  # noqa: E402
import swipe  # noqa: E402
from swipe import GRIPPER, HOVER_S, PAN, PHOTO, TAG, air_seconds, rel  # noqa: E402

Phone = phone_page.Sheet   # the measuring sheet on the phone: served by tools/phone.py, or by this tool if that is not running
POINTS = 9
WHERE = ["top left", "top centre", "top right", "middle left", "middle", "middle right",
         "bottom left", "bottom centre", "bottom right"]
DOT_PT = 42.0          # diameter of the dot the page draws, in points
MM_PER_PT = float(rig.phone()["mm_per_pt"])   # millimetres per point of the phone's screen (gestures/rig.json; without it:
#                        0.1657, an iPhone with a 460 ppi display at 3 pixels per point)
DOT_LEVEL = 45         # grey levels (of 255) the dot must be darker than the clean page
ROUND = 0.75           # a dot must fill this much of the circle around it (a whole one seen at a slant fills 0.83 and more)
DEEPER = (0.0, 0.15, 0.3)  # a taught point that does not touch is tried again this much deeper (share of the lowering)
MARGIN_MM = 6.0        # how far outside the measured area a tap is still trusted
NEAR_MM = 38.0         # ... and how far from the nearest measured spot (the middle of a mesh of the nine rings is 31 mm away)
LOCAL_FROM = 13        # from this many spots on (the map was extended), a tap is computed from the spots around it,
LOCAL_MM = 45.0        #   weighted by their distance with this reach: one curved surface no longer fits a large area
REACH_MM = 50.0        # extend: a new spot is tried at most this far from the nearest measured one
PAN_FROM = 4.0         # degrees: the base joint comes into the photo pose from this far to one side, every time
SHORT_S = 0.03         # a tap from a bench map rests this long at its deepest point: the whole touch must stay well under
#                        the half second from which the phone takes it for a long press
ARCH = swipe.ARCH      # the way through the air between the photo pose and a spot over the glass rises by this much of
#                        the lowering at its middle
ENTER_ABOVE = 0.5      # the photo pose is entered from this much of the lowering above it (and from PAN_FROM to one side)


class NoMap(SystemExit):
    """There is no usable tap map."""


# ----------------------------------------------------------------------------- the map
def map_path(name: str) -> Path:
    return swipe.GESTURES_DIR / f"{name}.tapmap.json"


def load_raw(name: str) -> dict:
    path = map_path(name)
    if not path.exists():
        raise NoMap(f"{rel(path)} is missing. Teach it first: ./venv_so101/bin/python tools/tap_map.py teach")
    return json.loads(path.read_text())


def save_raw(name: str, data: dict) -> Path:
    swipe.GESTURES_DIR.mkdir(exist_ok=True)
    path = map_path(name)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)
    return path


def lowering(gesture: dict) -> np.ndarray:
    """The joint motion that lowers the stylus from hovering onto the glass, as it was taught for the swipe."""
    cmd = {k: np.array(v["cmd"], dtype=float) for k, v in gesture["poses"].items()}
    down = cmd["start"] - cmd["hover"]
    down[GRIPPER] = 0.0
    return down


class TapMap:
    """From a pixel of the photo to the pose that puts the stylus there."""

    def __init__(self, data: dict, gesture: dict, pecks: bool = False):
        self.data = data
        samples = data.get("pecks" if pecks else "samples", [])
        self.pixels = np.array([s["pixel"] for s in samples], dtype=float).reshape(-1, 2)
        self.poses = np.array([s["cmd"] for s in samples], dtype=float).reshape(-1, len(swipe.JOINTS))
        self.down = lowering(gesture)
        self.grip = float(gesture["poses"]["start"]["cmd"][GRIPPER])
        self.px_per_mm = float(data.get("px_per_mm") or 5.5)
        self.rotate = int(data.get("rotate", 0))
        self.size = tuple(data.get("size", (0, 0)))
        if len(self.pixels) < 4:
            raise NoMap("The tap map has not been measured yet. Next: ./venv_so101/bin/python tools/tap_map.py "
                        "calibrate --rotate 90")
        self.centre = self.pixels.mean(axis=0)
        self.scale = float(np.abs(self.pixels - self.centre).max()) or 1.0
        self.coef = self._fit(self.pixels, self.poses)
        # A map measured on the test bench (bench.py glass) also knows, spot by spot, which joint motion lowers the
        # stylus straight down, and how far beyond first contact a tap should press. An older map knows neither:
        # there the tap follows the taught lowering, down to the taught depth.
        normals = [s.get("normal") for s in samples]
        self.normals = np.array(normals, dtype=float) if samples and all(n is not None for n in normals) else None
        self.firm = float(data.get("firm", 0.0))      # how much deeper than the mapped pose a tap presses
        self.lift = float(data.get("lift", 1.0))      # how far above it the stylus hovers before and after
        self.speed = float(data.get("speed", 0.0))    # lowerings per second at which it comes down (0: the tool's own timing)
        skate = data.get("skate_px")                  # pixels the tip travels sideways per lowering, as the bench measured it
        self.skate_px = np.array(skate, dtype=float) if skate else None
        # The bench measures the glass twice: along the taught lowering (for the swipe, which drags the stylus on
        # from there) and straight down (for taps, which must hold their place). `taps` is the map to tap with.
        self.taps = self
        self.rest_s = self.up_s = None
        lifts = [s.get("lift") for s in samples]      # per spot: how far above its pose the way down begins
        self.lifts = np.array(lifts, dtype=float) if samples and all(v is not None for v in lifts) else None
        if pecks:
            peck = data.get("peck", {})
            self.firm, self.lift, self.speed = float(peck.get("firm", 0.1)), float(peck.get("lift", 0.75)), float(peck.get("speed", 1.2))
            self.rest_s, self.up_s = peck.get("rest_s"), peck.get("up_s")   # set by bench.py tune; None: the tool's own
            self.skate_px = None
        elif len(data.get("pecks") or []) >= 4:
            self.taps = TapMap(data, gesture, pecks=True)

    @classmethod
    def load(cls, name: str, gesture: dict | None = None) -> "TapMap":
        gesture = gesture or swipe.load_gesture(name)
        tap_map = cls(load_raw(name), gesture)
        stale = tap_map.stale(gesture)
        if stale:
            raise NoMap(f"The tap map no longer fits the gesture: {stale} Measure it again: "
                        "./venv_so101/bin/python tools/tap_map.py calibrate --rotate 90")
        return tap_map

    def stale(self, gesture: dict) -> str:
        """Why the map no longer fits the gesture, or "" if it does."""
        poses = gesture["poses"]
        if PHOTO not in poses:
            return "The gesture no longer has a photo pose."
        photo = np.array(poses[PHOTO]["cmd"], dtype=float)[:GRIPPER]  # the moving jaw has no part in it
        if np.abs(photo - np.array(self.data.get("photo_cmd", photo), dtype=float)[:GRIPPER]).max() > 0.3:
            return "The photo pose has been taught again since."
        if np.abs(lowering(gesture) - np.array(self.data.get("down", lowering(gesture)))).max() > 0.3:
            return "Hover or start have been taught again since, so the stylus now lowers differently."
        if gesture["p_gain"] != self.data.get("p_gain", gesture["p_gain"]):
            return "The gesture now has another P gain."
        return ""

    def _terms(self, pixels, quadratic: bool) -> np.ndarray:
        x, y = ((np.atleast_2d(pixels) - self.centre) / self.scale).T
        cols = [np.ones_like(x), x, y] + ([x * x, x * y, y * y] if quadratic else [])
        return np.stack(cols, axis=1)

    def _fit(self, pixels, poses, around=None):
        """A smooth surface through the measured pairs: curved if there are enough of them, else flat.

        `around`: fit for this pixel, with the spots near it counting most (a large map is not one simple surface).
        """
        terms = self._terms(pixels, len(pixels) >= 8)
        if around is not None:
            far = np.linalg.norm(pixels - np.asarray(around, dtype=float), axis=1) / (LOCAL_MM * self.px_per_mm)
            weight = np.sqrt(np.exp(-0.5 * far ** 2) + 1e-3)[:, None]
            terms, poses = terms * weight, poses * weight
        coef, *_ = np.linalg.lstsq(terms, poses, rcond=None)
        return coef

    def _at(self, coef, xy) -> np.ndarray:
        return (self._terms(xy, coef.shape[0] == 6) @ coef)[0]

    def _surface(self, xy):
        """The surface to use at pixel xy: the one for the whole map, or one fitted around xy if the map is large."""
        return self.coef if len(self.pixels) < LOCAL_FROM else self._fit(self.pixels, self.poses, around=xy)

    def pose(self, xy) -> np.ndarray:
        """The commanded pose whose stylus lands on pixel xy of the photo."""
        q = self._at(self._surface(xy), xy)
        q[GRIPPER] = self.grip
        return q

    def normal(self, xy) -> np.ndarray:
        """The joint motion that lowers the stylus straight down at pixel xy (one unit = one taught lowering)."""
        if self.normals is None:
            return self.down.copy()
        coef = self._fit(self.pixels, self.normals, around=xy if len(self.pixels) >= LOCAL_FROM else None)
        n = self._at(coef, xy)
        n[GRIPPER] = 0.0
        return n

    def lift_at(self, xy) -> float:
        """How far above the mapped pose the stylus starts its way down at pixel xy (in lowerings).

        Straight down, the arm does not travel as far as it is told (some joints do not answer small commands),
        and by how much differs from place to place. So a tap starts where the feeling for that spot started,
        and travels as far as that did: only then does it arrive where the glass was felt.
        """
        if self.lifts is None:
            return self.lift
        coef = self._fit(self.pixels, self.lifts[:, None], around=xy if len(self.pixels) >= LOCAL_FROM else None)
        return float(np.clip(self._at(coef, xy)[0], 0.5, 2.0))

    def lean(self, xy, share: float = 1.0) -> np.ndarray:
        """The lowering at pixel xy with `share` of its sideways travel taken out: 1 is straight down, 0 the lowering as taught."""
        n = self.normal(xy)
        if self.skate_px is None or not share:
            return n
        xy, step = np.asarray(xy, dtype=float), 12.0
        for i, e in enumerate(np.eye(2)):
            tangent = (self.pose(xy + step * e) - self.pose(xy - step * e)) / (2 * step)
            tangent[GRIPPER] = 0.0
            n = n - share * float(self.skate_px[i]) * tangent
        return n

    def rise(self, xy, along) -> np.ndarray:
        """The joint motion that lowers the stylus at pixel xy without carrying it in the direction `along` (pixels).

        The lowering is slanted: lifting along it drags the tip a little way over the glass while it leaves. At
        the end of a swipe that would be a flick in the swipe's own direction, and the feed would coast on. Taking
        out the part along the swipe leaves a lift that moves the tip only across it.
        """
        n = self.normal(xy)
        e = np.asarray(along, dtype=float)
        if self.skate_px is None or not np.hypot(*e):
            return n
        e = e / np.hypot(*e)
        xy, step = np.asarray(xy, dtype=float), 12.0
        tangent = (self.pose(xy + step * e) - self.pose(xy - step * e)) / (2 * step)
        tangent[GRIPPER] = 0.0
        return n - float(self.skate_px @ e) * tangent

    def distance_mm(self, xy) -> float:
        """How far pixel xy is from the nearest measured spot."""
        return float(np.linalg.norm(self.pixels - np.asarray(xy, dtype=float), axis=1).min()) / self.px_per_mm

    def covers(self, xy, margin_mm: float = MARGIN_MM) -> bool:
        """Is this pixel on measured ground: inside the measured area (or at most margin_mm outside), near a measured spot?"""
        import cv2

        hull = cv2.convexHull(self.pixels.astype(np.float32))
        inside = cv2.pointPolygonTest(hull, (float(xy[0]), float(xy[1])), True) >= -margin_mm * self.px_per_mm
        return bool(inside and self.distance_mm(xy) <= NEAR_MM)

    def accuracy(self) -> dict | None:
        """How well the measured spots agree with the surface laid through them: {"mm": sideways scatter, "depth":
        scatter in depth as a share of the lowering motion}. None if there are too few spots to tell.

        This is what a tap between the spots is off by if the arm repeats itself as well as it did during
        the measurement. It is an estimate; `check` measures the real thing.
        """
        n, k = len(self.pixels), self.coef.shape[0]
        if n < k + 2:
            return None
        sideways, depth = [], []
        for p, q in zip(self.pixels, self.poses):
            coef = self._surface(p)
            dq = self._at(coef, p) - q
            dq[GRIPPER] = 0.0
            J = np.stack([(self._at(coef, p + d) - self._at(coef, p - d)) / 2 for d in ((1.0, 0.0), (0.0, 1.0))], axis=1)
            J[GRIPPER] = 0.0
            dp, *_ = np.linalg.lstsq(J, dq, rcond=None)
            sideways.append(float(dp @ dp))
            depth.append(float((dq - J @ dp) @ self.down / (self.down @ self.down)) ** 2)
        grow = n / (n - k)   # the surface was bent to fit these very points: between them it is this much worse
        return {"mm": float(np.sqrt(grow * np.mean(sideways))) / self.px_per_mm, "depth": float(np.sqrt(grow * np.mean(depth)))}

    def describe(self) -> list[str]:
        import cv2

        x, y, w, h = cv2.boundingRect(self.pixels.astype(np.float32))
        lines = [f"Tap map: {len(self.pixels)} sample points, measured {str(self.data.get('calibrated', '?')).replace('T', ' ')}, "
                 f"area about {w / self.px_per_mm:.0f} x {h / self.px_per_mm:.0f} mm "
                 f"(in the photo x {x} to {x + w}, y {y} to {y + h})."]
        acc = self.accuracy()
        if acc:
            lines.append(f"The sample points scatter around the map: sideways {acc['mm']:.1f} mm, in depth "
                         f"{100 * acc['depth']:.0f} % of the lowering. A tap in between is about this accurate (an estimate).")
        return lines


# ----------------------------------------------------------------------------- the page on the phone
def invite(phone: Phone, stop=lambda: False):
    """Tell the user how to open the page, and wait until the phone has done so."""
    print("\nWhile it is measured, the iPhone shows a white page that marks every touch with a black dot.")
    print("Open it in Safari on the iPhone (iPhone and Mac on the same Wi-Fi):")
    for address in phone.addresses():
        print(f"    {address}")
    print("Auto-Lock off, brightness as in the run, iPhone in its place. Waiting for the page ...", flush=True)
    phone.wait_connected(stop)
    print("The page is connected.", flush=True)


# ----------------------------------------------------------------------------- seeing the dot
def find_dot(before, after):
    """The dot that `after` shows and `before` does not: (x, y, diameter in pixels), or None.

    A pixel counts only if it is darker than everything around the same place in `before`, so a
    camera that came back a few pixels off does not turn every dark line into a "dot".
    """
    import cv2

    a = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    b = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    lit = a > 128   # the white page. If the screen dimmed or the camera's exposure moved between the two photos,
    if lit.sum() > 1000 and np.median(b[lit]) > 20:   # bring the second one back to the brightness of the first
        b = np.clip(b.astype(np.float32) * (float(np.median(a[lit])) / float(np.median(b[lit]))), 0, 255).astype(np.uint8)
    darker = (cv2.erode(a, np.ones((9, 9), np.uint8)).astype(np.int16) - b.astype(np.int16)) > DOT_LEVEL
    darker = cv2.morphologyEx(darker.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(darker)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not 120 <= area <= 9000 or not 0.5 <= w / h <= 2.0 or area < 0.5 * w * h:
            continue  # too small, too large, or not round: a reflection that moved, a hand, the stylus
        if best is None or area > stats[best][4]:
            best = i
    if best is None:
        return None
    x, y, w, h, _ = stats[best]
    pad = 6
    patch = b[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad].astype(float)
    dark = (patch < (patch.min() + patch.max()) / 2).astype(np.uint8)     # the dot itself, at its full size
    shape = max(cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea, default=None)
    if shape is None:
        return None
    _, radius = cv2.minEnclosingCircle(shape)
    if cv2.contourArea(shape) < ROUND * np.pi * radius * radius:
        return None  # not a whole disc: the stylus hides part of it, and the middle of what is left is not where it landed
    return float(centres[best][0]), float(centres[best][1]), float(2 * np.sqrt(dark.sum() / np.pi))


# ----------------------------------------------------------------------------- driving
def paths(gesture: dict) -> dict:
    """The poses every tool here needs: park, rest (the photo pose), the end of the swipe, and the lowering."""
    if PHOTO not in gesture["poses"]:
        raise SystemExit("The tap map needs the photo pose (camera on the arm). Teach it with: "
                         "./venv_so101/bin/python tools/swipe.py teach --only photo")
    P, _, _ = swipe.build_path(gesture, 1.0, 1.0, False)
    P["down"] = lowering(gesture)
    return P


def cross(arm, P: dict, target, a, tag: int):
    """Through the air to `target`, in an arch.

    The straight way between the photo pose and a spot over the glass is not safe. The shoulder has to raise
    the arm on it, and at this gain it follows its command a fifth of a second late: halfway, the arm hung
    6 degrees (2.5 cm at the tip) lower than commanded, and on 1 December the stylus grazed the glass there.
    Ten milliseconds of that are a tap, and in the feed a tap opens a post. So the command rises on the way,
    and out of the photo pose, where the tip stands close over the glass, the stylus rises on the spot first
    (swipe.leave_rest).
    """
    target = np.asarray(target, dtype=float)
    swipe.leave_rest(arm, P, tag)
    arm.arc(target, air_seconds(arm.q, target, a.approach_s), tag, -ARCH * P["down"])


def tap(arm, P: dict, touch, a, dry: bool = False, dry_s: float = 1.5, normal=None, deep: float = 0.0, lift: float = 1.0,
        speed: float = 0.0, rest_s: float | None = None, up_s: float | None = None):
    """One tap from the photo pose and back: over the spot, down, up. `dry`: only hover over the spot.

    `normal`: the joint motion that lowers the stylus there (default: the taught lowering). The stylus hovers
    `lift` of it above `touch`, goes down to `deep` of it beyond `touch`, and comes up the same way. `speed`:
    lowerings per second on the way down (a map from the bench was felt at one speed, and the arm lags its
    command by an amount that depends on it); 0 takes the tool's own --down-s.
    """
    touch = np.asarray(touch, dtype=float)
    n = P["down"] if normal is None else np.asarray(normal, dtype=float)
    hover = touch - lift * n
    cross(arm, P, hover, a, TAG["approach"])
    arm.hold(dry_s if dry else HOVER_S, TAG["hover"])
    if not dry:
        arm.contact = True
        if speed:   # as the glass was felt: at one even speed all the way down, a short rest, up
            bottom = touch + deep * n
            arm.follow(lambda u: hover + u * (bottom - hover), (lift + deep) / speed, lambda u: TAG["tap"])
            arm.hold(SHORT_S if rest_s is None else rest_s, TAG["tap"])
        else:
            arm.move(touch + deep * n, a.down_s, TAG["tap"])
            arm.hold(a.tap_s, TAG["tap"])
        arm.move(hover, up_s if up_s is not None else min(a.up_s, 0.15) if speed else a.up_s, TAG["lift"])
        arm.contact = False
    cross(arm, P, P["rest"], a, TAG["return"])


class PhotoPose:
    """The photo pose, reached the same way every time, and what little is left of the difference.

    A servo holds a pose only within a few degrees of its command: where exactly depends on where the arm came
    from. For a camera on the arm that is a view shifted by up to 30 pixels (5 mm on the table) from one photo
    to the next. So the arm is brought in the same way before every photo: the base joint from one side (it
    sticks, and stops on the side it came from), the other joints steered onto the angles measured when the
    pose was taught. That leaves about 1.5 pixels. What the encoders still report as off is taken out of the
    pixel coordinates (to_reference), if `bench.py register` has measured how the picture moves per degree.
    """

    def __init__(self, gesture: dict, P: dict, name: str):
        self.P = P
        self.target = np.array(gesture["poses"][PHOTO]["actual"], dtype=float)
        self.measured = None
        self.reg = None
        path = swipe.GESTURES_DIR / f"{name}.photo.json"
        if path.exists():
            import pattern

            reg = pattern.Registration.load(json.loads(path.read_text()))
            if np.abs(reg.target[1:5] - self.target[1:5]).max() < 1.0:   # measured for this photo pose
                self.reg = reg

    def enter(self, arm, a) -> np.ndarray:
        """Bring the arm into the photo pose (it may be there already, by command) and measure where it stands."""
        P = self.P
        # From one side and from above, never sideways at the height of the pose itself: there the stylus tip
        # stands close over the display, and an earthed stylus is seen by the phone at the lightest graze.
        before = P["rest"] - ENTER_ABOVE * P["down"]
        before[PAN] += PAN_FROM
        cross(arm, P, before, a, TAG["return"])
        arm.move(P["rest"], 0.5, TAG["return"])
        arm.hold(0.25, TAG["photo"])
        arm.settle(self.target, tag=TAG["photo"])
        self.measured = arm.measured(0.2, TAG["photo"])
        arm.rest_q = arm.q.copy()   # where the arm stands now, by command: swipe.leave_rest lifts the stylus first from here
        return self.measured

    def to_reference(self, xy) -> np.ndarray:
        """A pixel of the photo just taken, as a photo taken exactly at the photo pose would show it."""
        xy = np.asarray(xy, dtype=float)
        if self.reg is None or self.measured is None:
            return xy
        return self.reg.to_reference(xy, self.measured)[0]

    def from_reference(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        if self.reg is None or self.measured is None:
            return xy
        return self.reg.from_reference(xy, self.measured)[0]


class Session:
    """The follower switched on and brought back at the end, whatever happens in between.

        with Session(gesture, P, args) as arm: ...

    Inside, Ctrl+C raises swipe.Stopped at the next motion step. On the way out the stylus is lifted
    if it may be down, the arm parks and glides back to where it was found.
    """

    def __init__(self, gesture: dict, P: dict, args):
        self.gesture, self.P, self.args = gesture, P, args
        self.reached_park = False

    def __enter__(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.robot = SO101Follower(SO101FollowerConfig(port=swipe.FOLLOWER_PORT, id="follower",
                                                       position_p_coefficient=self.gesture["p_gain"]))
        self.robot.connect()
        try:
            self.arm = arm = swipe.Arm(self.robot)
            arm.photo_pose = PhotoPose(self.gesture, self.P, getattr(self.args, "name", "swipe"))
            if not self.args.yes:
                input("\nEnter = go. The arm drives from its present pose into the park pose (is the way clear?) ... ")
        except BaseException:
            self.robot.disconnect()
            raise

        def on_sigint(_sig, _frame):
            if arm.stop:  # second Ctrl+C: give up immediately
                raise KeyboardInterrupt
            arm.stop = True

        signal.signal(signal.SIGINT, on_sigint)
        return arm

    def to_rest(self):
        """Park, then into the photo pose the way every later photo is reached: from above the display."""
        arm, P, a = self.arm, self.P, self.args
        arm.move(P["park"], air_seconds(arm.home, P["park"], swipe.GLIDE_S))
        self.reached_park = True
        arm.move(P["hover_b"], air_seconds(P["park"], P["hover_b"], a.approach_s), TAG["approach"])
        arm.move(P["rest"], air_seconds(P["hover_b"], P["rest"], a.approach_s), TAG["return"])

    def __exit__(self, kind, error, _tb):
        arm, P = self.arm, self.P
        handled = False
        if kind is swipe.Stopped or (kind is not None and issubclass(kind, camera_shot.CameraError) and arm.stop):
            print("\n■ Stopped: the stylus lifts off, the arm goes back.")
            handled = True
        elif kind is not None and issubclass(kind, camera_shot.CameraError):
            print(f"\n■ The camera failed: {error}\n  The arm goes back.")
            handled = True
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            if arm.contact:
                arm.move(arm.q - P["down"], 0.3, interruptible=False)
            elif swipe.photo_rest(P):
                # The way home leaves the photo pose like every tap and swipe: the stylus rises on the spot first. (Until
                # 2 December 2026 this was the one departure without the lift, at the end of every run.)
                swipe.leave_rest(arm, P, TAG["glide"], interruptible=False)
            if self.reached_park:
                arm.move(P["park"], air_seconds(arm.q, P["park"], 0.0), interruptible=False)
            if float(np.abs(arm.q - arm.home).max()) > 0.5:
                print("Gliding back to the pose it started from ...")
                arm.move(arm.home, air_seconds(arm.q, arm.home, swipe.GLIDE_S), interruptible=False)
        finally:
            self.robot.disconnect()
        return handled


def open_camera(args):
    """The camera, opened before the arm is switched on: this may fail."""
    cam = camera_shot.open_camera(args.camera or None, camera_shot.parse_size(args.size) if args.size else None, args.opencv)
    print(f"Camera: {cam.label}")
    return cam


def photo(cam, arm, args, rotate: int):
    """A photo from the photo pose, once the picture stands still."""
    pose = getattr(arm, "photo_pose", None)
    if pose is not None:
        pose.enter(arm, args)
    arm.hold(args.photo_delay, TAG["photo"])
    img, _ = swipe.steady_photo(cam, rotate, args.steady_s, lambda: arm.stop)
    if arm.stop:
        raise swipe.Stopped
    return img


def save_photo(path: Path, img):
    import cv2

    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def mark_map(img, pixels, labels, tap_map: TapMap | None = None):
    """The photo with the measured spots drawn in, and the area the map covers."""
    import cv2

    out = img.copy()
    if tap_map is not None:
        cv2.polylines(out, [cv2.convexHull(tap_map.pixels.astype(np.float32)).astype(np.int32)], True, (0, 200, 255), 2)
    for (x, y), label in zip(pixels, labels):
        cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(out, str(label), (int(x) + 12, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- teach
def teach(args):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    gesture = swipe.load_gesture(args.name)
    paths(gesture)  # the map needs the photo pose: say so before anything is shown
    data = load_raw(args.name) if args.only else {}
    if args.only and len(data.get("points", [])) != POINTS:
        raise SystemExit("--only needs a tap map whose points have all been taught. Teach all nine points first.")
    points = list(data.get("points", [None] * POINTS))
    wanted = sorted(set(args.only)) if args.only else list(range(1, POINTS + 1))

    phone = Phone(args.port).start()
    try:
        invite(phone)
        leader = SO101Leader(SO101LeaderConfig(port=swipe.LEADER_PORT, id="leader"))
        follower = SO101Follower(SO101FollowerConfig(port=swipe.FOLLOWER_PORT, id="follower",
                                                     position_p_coefficient=gesture["p_gain"]))
        leader.connect()
        follower.connect()
        teleop = swipe.Teleop(leader, follower)
        teleop.start()
        try:
            print("\nTeleoperation is running: the follower follows the leader (gently for the first seconds).")
            print("Set the stylus onto the numbered rings of the page one after the other, sitting on the glass as at START:")
            print("straight from above, the rubber tip pressed in a little, the wrist not twisted.")
            print("You need not hit the rings exactly: where the stylus lands is measured afterwards.")
            for n, k in enumerate(wanted, 1):
                for attempt in range(2):
                    shown = swipe.ask_pose(teleop, f"{n}/{len(wanted)} RING {k}  {WHERE[k - 1]}", skippable=False)
                    touch = phone.holding()
                    if touch or not phone.connected() or attempt:
                        break
                    print("  The iPhone reports no touch. Does the stylus sit on the glass? Enter again "
                          "(the second time the point is taken as it is).")
                cmd, actual = shown
                points[k - 1] = {"cmd": np.round(cmd, 2).tolist(), "actual": np.round(actual, 2).tolist(),
                                 "page": [round(touch["x"], 1), round(touch["y"], 1)] if touch else None}
                print(f"  ✔ Ring {k}  {swipe.fmt(cmd)}" + ("" if touch else "   (without a report from the iPhone)"))
            roll = np.array([p["cmd"][4] for p in points])
            if roll.max() - roll.min() > 15:
                print(f"\nNote: between the points the wrist was twisted by {roll.max() - roll.min():.0f} degrees. "
                      "The map gets more accurate if it stands the same everywhere.")
            data = {"gesture": args.name, "taught": datetime.now().isoformat(timespec="seconds"),
                    "p_gain": gesture["p_gain"], "points": points}  # a measurement made with other points is void
            out = save_raw(args.name, data)
            print(f"\nSaved: {rel(out)}")
            print("Next: ./venv_so101/bin/python tools/tap_map.py calibrate --rotate 90"
                  + ("" if args.name == "swipe" else f" --name {args.name}"))
            input("\nLift the stylus, bring the leader back to its rest position, then Enter to finish ... ")
            if teleop.error:
                raise teleop.error
        finally:
            teleop.stop_flag.set()
            teleop.join(timeout=2)
            leader.disconnect()
            follower.disconnect()
    finally:
        phone.stop()


# ----------------------------------------------------------------------------- calibrate
def measure_tap(arm, P, cam, phone, args, rotate: int, clean, touch, last=None):
    """Tap once and look where the stylus landed: (dot or None, touch report or None, the photo).

    The page is wiped first, so a tap that does not register cannot pass off the dot of the tap before
    as its own. `last`: that earlier dot. If the page did not confirm the wipe, a dot found in the very
    same place counts as the old one.
    """
    wiped = phone.clear()
    t0 = time.time()
    tap(arm, P, touch, args)
    img = photo(cam, arm, args, rotate)
    dot, report = find_dot(clean, img), phone.touched(t0)
    if dot and not wiped and not report and last is not None and np.hypot(dot[0] - last[0], dot[1] - last[1]) < 5:
        dot = None
    return dot, report, img


def probe(arm, P, cam, phone, args, rotate: int, clean, touch, last, name: str):
    """Tap a pose that may lie a little too high: if nothing registers, try again deeper.
    Returns (dot or None, touch report or None, the photo, the pose as it was driven last, how much deeper that was)."""
    for extra in DEEPER:
        pose = touch + extra * P["down"]
        dot, report, img = measure_tap(arm, P, cam, phone, args, rotate, clean, pose, last)
        if dot or report:
            break
        print(f"{name}: no touch" + (", trying deeper ..." if extra != DEEPER[-1] else "."), flush=True)
    return dot, report, img, pose, extra


def clean_page(arm, cam, phone, args, rotate: int):
    """A photo of the page without a dot."""
    if not phone.clear():
        print("Note: the page has not confirmed that the dot was cleared. Is it still open?")
    arm.hold(0.5, TAG["photo"])
    return photo(cam, arm, args, rotate)


def calibrate(args):
    import cv2

    gesture = swipe.load_gesture(args.name)
    P = paths(gesture)
    data = load_raw(args.name)
    points = data.get("points", [])
    if len(points) != POINTS or any(p is None for p in points):
        raise SystemExit("The nine points have not been taught yet: ./venv_so101/bin/python tools/tap_map.py teach")
    if data.get("p_gain") != gesture["p_gain"]:
        raise SystemExit("The points were taught with another P gain than the gesture. Teach them again: tap_map.py teach")
    cam = open_camera(args)
    phone = Phone(args.port).start()
    out = swipe.OUT_DIR / f"tap_map_{datetime.now():%Y%m%d_%H%M%S}"
    samples, failed, sizes, clean, last = [], [], [], None, None
    try:
        invite(phone)
        session = Session(gesture, P, args)
        with session as arm:
            out.mkdir(parents=True, exist_ok=True)
            session.to_rest()
            clean = clean_page(arm, cam, phone, args, args.rotate)
            save_photo(out / "000.jpg", clean)
            print("Ctrl+C lifts the stylus and brings the arm back.\n")
            for k, point in enumerate(points, 1):
                taught = np.array(point["cmd"], dtype=float)
                taught[GRIPPER] = P["rest"][GRIPPER]
                dot, report, img, touch, extra = probe(arm, P, cam, phone, args, args.rotate, clean, taught, last, f"Ring {k}")
                save_photo(out / f"{k:03d}.jpg", img)
                if dot:
                    last = dot
                    samples.append({"pixel": [round(dot[0], 1), round(dot[1], 1)], "cmd": np.round(touch, 2).tolist(),
                                    "source": f"ring {k}" + (f" +{extra:g}" if extra else "")})
                    sizes.append(dot[2])
                    print(f"Ring {k}: landed at ({dot[0]:.0f}, {dot[1]:.0f})"
                          + (f", only {100 * extra:.0f} % deeper than taught" if extra else ""), flush=True)
                else:
                    failed.append(k)
                    print(f"Ring {k}: " + ("touched, but no whole dot can be seen in the photo (hidden by the stylus, or "
                                           "outside the picture)." if report else "not touched, not even 30 % deeper."), flush=True)
    finally:
        phone.stop()
        cam.release()
    if clean is None:
        return
    if len(samples) < 6:
        raise SystemExit(f"\nOnly {len(samples)} of {POINTS} points measured, that is not enough for a map. "
                         f"Photos: {rel(out)}/\nTeach the missing ones again: ./venv_so101/bin/python tools/tap_map.py teach --only "
                         + " ".join(map(str, failed)))
    import look

    display = look.find_display(clean)
    data.update(calibrated=datetime.now().isoformat(timespec="seconds"), rotate=args.rotate,
                size=[clean.shape[1], clean.shape[0]], camera=cam.label, samples=samples,
                photo_cmd=np.round(P["rest"], 2).tolist(), down=np.round(P["down"], 2).tolist(),
                px_per_mm=round(float(np.median(sizes)) / (DOT_PT * MM_PER_PT), 3),
                display=np.round(display.corners, 1).tolist() if display else None)
    path = save_raw(args.name, data)
    tap_map = TapMap(data, gesture)
    cv2.imwrite(str(out / "map.jpg"), mark_map(clean, tap_map.pixels, [s["source"].split()[1] for s in samples], tap_map))
    print(f"\n{len(samples)} of {POINTS} points measured." + (f" Without a result: ring {', '.join(map(str, failed))}." if failed else ""))
    for line in tap_map.describe():
        print(line)
    if display is None:
        print("Note: the outline of the display could not be recognised in the photo of the white page.")
    print(f"Saved: {rel(path)}   Overview: {rel(out / 'map.jpg')}")
    print("Next: ./venv_so101/bin/python tools/tap_map.py check" + ("" if args.name == "swipe" else f" --name {args.name}"))


# ----------------------------------------------------------------------------- extend
def extend(args):
    """Measure the map where the phone lies now: the arm taps a grid of spots on the page, nearest ones first."""
    import cv2

    import look

    gesture = swipe.load_gesture(args.name)
    P = paths(gesture)
    data = load_raw(args.name)
    tap_map = TapMap.load(args.name, gesture)
    cam = open_camera(args)
    phone = Phone(args.port).start()
    out = swipe.OUT_DIR / f"tap_map_{datetime.now():%Y%m%d_%H%M%S}"
    added, clean, last, skipped = 0, None, None, 0
    try:
        invite(phone)
        session = Session(gesture, P, args)
        with session as arm:
            out.mkdir(parents=True, exist_ok=True)
            session.to_rest()
            clean = clean_page(arm, cam, phone, args, tap_map.rotate)
            save_photo(out / "000.jpg", clean)
            display = look.find_display(clean)
            if display is None:
                print("■ The display cannot be recognised in the photo (does the iPhone show the white page, does it lie completely in the picture?).")
                return
            # a grid on the page; the rim of the screen is left out, there Safari's own bars sit
            todo = [display.at(u, v) for v in (0.20, 0.5, 0.80) for u in (0.12, 0.5, 0.88)]
            todo = [xy for xy in todo if tap_map.distance_mm(xy) > 12.0]   # no need to measure a spot twice
            if not todo:
                print("The map is already measured here: nothing to do.")
                return
            print("Ctrl+C lifts the stylus and brings the arm back.\n")
            while todo:
                todo.sort(key=tap_map.distance_mm)   # always the spot nearest to measured ground: a short step into the unknown
                xy = todo.pop(0)
                if tap_map.distance_mm(xy) > REACH_MM:
                    skipped = len(todo) + 1
                    break
                name = f"Spot ({xy[0]:.0f}, {xy[1]:.0f})"
                dot, report, img, touch, extra = probe(arm, P, cam, phone, args, tap_map.rotate, clean, tap_map.pose(xy), last, name)
                save_photo(out / f"{added + 1:03d}.jpg", img)
                if not dot:
                    print(f"{name}: " + ("touched, but no whole dot can be seen in the photo (hidden by the stylus?)." if report
                                         else "not touched, not even 30 % deeper."), flush=True)
                    continue
                last = dot
                off = float(np.hypot(dot[0] - xy[0], dot[1] - xy[1])) / tap_map.px_per_mm
                data["samples"].append({"pixel": [round(dot[0], 1), round(dot[1], 1)], "cmd": np.round(touch, 2).tolist(),
                                        "source": "extend" + (f" +{extra:g}" if extra else "")})
                tap_map = TapMap(data, gesture)   # the next spot is computed with this one already in the map
                added += 1
                print(f"{name}: landed {off:.1f} mm off" + (f", only {100 * extra:.0f} % deeper" if extra else "")
                      + ", taken into the map.", flush=True)
    finally:
        phone.stop()
        cam.release()
    if clean is None or not added:
        if clean is not None:
            print("No new sample point: the map stays as it was.")
        return
    path = save_raw(args.name, data)
    cv2.imwrite(str(out / "map.jpg"), mark_map(clean, tap_map.pixels, [""] * len(tap_map.pixels), tap_map))
    print(f"\n{added} new sample points.")
    if skipped:
        print(f"{skipped} spots lay further than {REACH_MM:.0f} mm from the measured area: move the phone in smaller steps "
              "and extend again.")
    for line in tap_map.describe():
        print(line)
    print(f"Saved: {rel(path)}   Overview: {rel(out / 'map.jpg')}")


# ----------------------------------------------------------------------------- check
def check(args):
    import cv2

    gesture = swipe.load_gesture(args.name)
    P = paths(gesture)
    tap_map = TapMap.load(args.name, gesture)
    rng = np.random.default_rng(args.seed)
    targets = []
    while len(targets) < args.count:  # spots between the measured ones: a random mix of three of them
        w = rng.dirichlet(np.ones(3))
        xy = w @ tap_map.pixels[rng.choice(len(tap_map.pixels), 3, replace=False)]
        if all(np.linalg.norm(xy - t) > 6 * tap_map.px_per_mm for t in targets):
            targets.append(xy)
    cam = open_camera(args)
    phone = Phone(args.port).start()
    out = swipe.OUT_DIR / f"tap_check_{datetime.now():%Y%m%d_%H%M%S}"
    errors, landed, missed, clean, last = [], [], [], None, None
    try:
        invite(phone)
        session = Session(gesture, P, args)
        with session as arm:
            out.mkdir(parents=True, exist_ok=True)
            session.to_rest()
            clean = clean_page(arm, cam, phone, args, tap_map.rotate)
            save_photo(out / "000.jpg", clean)
            print("Ctrl+C lifts the stylus and brings the arm back.\n")
            for k, xy in enumerate(targets, 1):
                touch = tap_map.pose(xy)
                dot, report, img = measure_tap(arm, P, cam, phone, args, tap_map.rotate, clean, touch, last)
                save_photo(out / f"{k:03d}.jpg", img)
                last = dot or last
                if dot is None:
                    missed.append(k)
                    print(f"Target {k} ({xy[0]:.0f}, {xy[1]:.0f}): " + ("touched, but no dot in the photo." if report
                                                                       else "not touched."), flush=True)
                    continue
                off = np.array(dot[:2]) - xy
                errors.append(float(np.linalg.norm(off)) / tap_map.px_per_mm)
                landed.append((dot[:2], touch))
                print(f"Target {k} ({xy[0]:.0f}, {xy[1]:.0f}): landed {errors[-1]:.1f} mm off "
                      f"({off[0]:+.0f}, {off[1]:+.0f} pixels)", flush=True)
    finally:
        phone.stop()
        cam.release()
    if clean is None:
        return
    sheet = mark_map(clean, targets, [f"Z{k}" for k in range(1, len(targets) + 1)], tap_map)
    for dot, _ in landed:
        cv2.circle(sheet, (int(dot[0]), int(dot[1])), 9, (255, 0, 0), 2)
    cv2.imwrite(str(out / "hits.jpg"), sheet)
    print()
    if errors:
        print(f"{len(errors)} of {len(targets)} targets hit: {np.mean(errors):.1f} mm off on average, "
              f"at most {np.max(errors):.1f} mm. (A heart forgives about 2.5 mm.)")
    if missed:
        print(f"Without a touch or without a dot in the photo: target {', '.join(map(str, missed))}. Where it says 'not touched' the "
              "map lies too high there: measuring again with --learn does not help, teach the points near it again, deeper.")
    if args.learn and landed:
        data = tap_map.data
        data["samples"] += [{"pixel": [round(float(d[0]), 1), round(float(d[1]), 1)], "cmd": np.round(q, 2).tolist(),
                             "source": "check"} for d, q in landed]
        save_raw(args.name, data)
        print(f"--learn: {len(landed)} sample points added to the map, it now has {len(data['samples'])}.")
        for line in TapMap(data, gesture).describe()[1:]:
            print(line)
    print(f"Overview (cross = target, circle = where it landed): {rel(out / 'hits.jpg')}")


# ----------------------------------------------------------------------------- tap
def pick_target(args, img, path: Path):
    """What the user asked to tap, found in the photo: (pixel, description), or (None, why not)."""
    import look

    if args.at:
        try:
            x, y = (float(v) for v in args.at.split(","))
        except ValueError:
            raise SystemExit("--at expects two numbers: --at 452,886") from None
        return np.array([x, y]), f"Pixel ({x:.0f}, {y:.0f})"
    view = look.look(img, path)
    if args.text is not None:
        want = look.norm(args.text)
        if want == "showmore":
            if not view.links:
                return None, "No «Show more» found in the picture."
            return view.links[0].xy, "«Show more»"
        best = None
        for line in view.lines:
            for i in range(len(line.words)):
                for j in range(i, min(i + 4, len(line.words))):
                    score = look.alike(look.norm(" ".join(w.text for w in line.words[i:j + 1])), want)
                    if score >= 0.75 and (best is None or score > best[0]):
                        best = (score, np.vstack([w.quad for w in line.words[i:j + 1]]).mean(axis=0),
                                " ".join(w.text for w in line.words[i:j + 1]))
        if best is None:
            return None, f"I cannot find the text «{args.text}» in the picture."
        return best[1], f"Text «{best[2]}»"
    if view.display is None:
        return None, "The display cannot be recognised in the picture."
    if args.back:
        return look.back_arrow(view.lines, view.display).xy, "Back arrow" + ("" if view.opened else " (no opened post recognised!)")
    if not view.rows or args.heart > len(view.rows):
        return None, f"{len(view.rows)} button rows can be recognised in the picture; heart {args.heart} was asked for."
    row = view.rows[args.heart - 1]
    return row.heart, f"Heart {args.heart}" + (" (already liked: a tap takes the like back!)" if row.liked else "")


def tap_once(args):
    import cv2

    if sum(x is not None and x is not False for x in (args.at, args.text, args.heart, args.back)) != 1:
        raise SystemExit("Give exactly one target: --at X,Y, --text TEXT, --heart [N] or --back.")
    gesture = swipe.load_gesture(args.name)
    P = paths(gesture)
    tap_map = TapMap.load(args.name, gesture)
    for line in tap_map.describe():
        print(line)
    cam = open_camera(args)
    out = swipe.OUT_DIR / f"tap_test_{datetime.now():%Y%m%d_%H%M%S}"
    try:
        session = Session(gesture, P, args)
        with session as arm:
            out.mkdir(parents=True, exist_ok=True)
            session.to_rest()
            before = photo(cam, arm, args, tap_map.rotate)
            save_photo(out / "before.jpg", before)
            xy, what = pick_target(args, before, out / "before.jpg")
            if xy is None:
                print(f"■ {what}  Photo: {rel(out / 'before.jpg')}")
                return
            cv2.imwrite(str(out / "target.jpg"), mark_map(before, [xy], ["target"], tap_map))
            at = arm.photo_pose.to_reference(xy)   # the photo pose is never met exactly: this pixel in the pixels of the map
            if not tap_map.taps.covers(at):
                print(f"■ {what} at ({xy[0]:.0f}, {xy[1]:.0f}) lies outside the measured area. No tap. "
                      f"Picture: {rel(out / 'target.jpg')}")
                return
            print(f"Target: {what} at ({xy[0]:.0f}, {xy[1]:.0f})." + (" --dry: the stylus only hovers above it." if args.dry else ""), flush=True)
            t = tap_map.taps
            tap(arm, P, t.pose(at), args, dry=args.dry, normal=t.normal(at), deep=t.firm, lift=t.lift_at(at), speed=t.speed,
                rest_s=t.rest_s, up_s=t.up_s)
            after = photo(cam, arm, args, tap_map.rotate)
            save_photo(out / "after.jpg", after)
            if not args.dry:
                moved = float(swipe.changed(swipe.small_grey(after, True), swipe.small_grey(before, True), True).mean())
                print(f"Picture changed: {100 * moved:.1f} %" + ("  (almost nothing: the tap probably did not take.)" if moved < 0.003 else ""))
    finally:
        cam.release()
    print(f"Photos: {rel(out)}/  (before.jpg, target.jpg, after.jpg)")


def show(args):
    gesture = swipe.load_gesture(args.name)
    data = load_raw(args.name)
    print(f"{rel(map_path(args.name))}: taught {str(data.get('taught', '?')).replace('T', ' ')}, "
          f"{sum(p is not None for p in data.get('points', []))} points.")
    try:
        tap_map = TapMap.load(args.name, gesture)
    except NoMap as e:
        print(e)
        return
    for line in tap_map.describe():
        print(line)
    for sample in tap_map.data["samples"]:
        print(f"   {sample['source']:12s} photo ({sample['pixel'][0]:6.1f}, {sample['pixel'][1]:6.1f})   {swipe.fmt(sample['cmd'])}")


def page(args):
    """Serve the measuring page and print what the phone reports: a check of the connection, without the arm."""
    phone = Phone(args.port).start()
    try:
        invite(phone)
        print("Tap the page with a finger or the stylus: every touch appears here. Ctrl+C to quit.\n", flush=True)
        seen, was_up = phone.link.last(), True
        while True:
            for e in phone.link.events(seen, 0.5):
                seen = e["id"]
                if e.get("k") == "down":
                    g = phone.link.geometry()
                    print(f"Touch at ({e['x']:.0f}, {e['y']:.0f}) of {g.get('w', 0):.0f} x {g.get('h', 0):.0f} points", flush=True)
            if not phone.connected(4.0) and was_up:
                print("The page no longer reports (closed, locked, or the Wi-Fi is gone).", flush=True)
            was_up = phone.connected(4.0)
    finally:
        phone.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(s, arm: bool = True, page: bool = True, camera: bool = True):
        s.add_argument("--name", default="swipe", help="Name of the gesture the map belongs to (default 'swipe')")
        if page:
            s.add_argument("--port", type=int, default=8767, help="Port of the calibration page for the iPhone (default 8767)")
        if camera:
            s.add_argument("--camera", default="", metavar="NAME", help="Part of the camera's name (default: the USB camera)")
            s.add_argument("--opencv", type=int, default=None, metavar="NUMBER", help="Fallback: photos through OpenCV camera NUMBER")
            s.add_argument("--size", default=None, help="Camera resolution (default: the camera's largest mode)")
            s.add_argument("--photo-delay", type=float, default=0.6, help="Photo no earlier than this long after arriving in the photo pose (s)")
            s.add_argument("--steady-s", type=float, default=1.5, help="Then wait at most this long for the picture to stand still (s)")
        if arm:
            s.add_argument("--approach-s", type=float, default=0.7, help="Minimum duration of the paths through the air (s)")
            s.add_argument("--down-s", type=float, default=0.25, help="Duration of the lowering in a tap (s)")
            s.add_argument("--up-s", type=float, default=0.25, help="Duration of the lift-off in a tap (s)")
            s.add_argument("--tap-s", type=float, default=0.12, help="The stylus rests on the glass this long in a tap (s)")
            s.add_argument("--yes", action="store_true", help="Start without asking")

    t = sub.add_parser("teach", help="Teach nine touch poses with the leader")
    common(t, arm=False, camera=False)
    t.add_argument("--only", nargs="+", type=int, choices=range(1, POINTS + 1), metavar="RING",
                   help="Teach only these rings again (then measure again)")
    t.set_defaults(func=teach)

    c = sub.add_parser("calibrate", help="Calibrate: the arm taps the taught points, photos show where it lands")
    common(c)
    c.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                   help="Turn the photos clockwise, exactly as later in the run (swipe.py --rotate)")
    c.set_defaults(func=calibrate)

    k = sub.add_parser("check", help="Check: the arm taps spots between the sample points")
    common(k)
    k.add_argument("--count", type=int, default=6, help="Number of targets (default 6)")
    k.add_argument("--seed", type=int, default=None, help="Random seed for the choice of targets (to repeat a check)")
    k.add_argument("--learn", action="store_true", help="Take the measured hits into the map as further sample points")
    k.set_defaults(func=check)

    e = sub.add_parser("extend", help="Extend the map where the iPhone lies now (it shows the calibration page)")
    common(e)
    e.set_defaults(func=extend)

    o = sub.add_parser("tap", help="One tap in the real app, to try it out")
    common(o, page=False)
    o.add_argument("--at", default=None, metavar="X,Y", help="Tap this pixel of the photo")
    o.add_argument("--text", default=None, metavar="TEXT", help="Tap this text, e.g. \"Show more\"")
    o.add_argument("--heart", type=int, nargs="?", const=1, default=None, metavar="N", help="Tap the heart of the N-th button row (default 1)")
    o.add_argument("--back", action="store_true", help="Tap the Back arrow of an opened post")
    o.add_argument("--dry", action="store_true", help="Do not tap: the stylus only hovers above the target for 1.5 s")
    o.set_defaults(func=tap_once)

    g = sub.add_parser("page", help="Only serve the calibration page and show what the iPhone reports")
    g.add_argument("--port", type=int, default=8767, help="Port of the calibration page (default 8767)")
    g.set_defaults(func=page)

    s = sub.add_parser("show", help="The map in numbers")
    s.add_argument("--name", default="swipe")
    s.set_defaults(func=show)

    args = p.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nCancelled.")
    except (camera_shot.CameraError, NoMap) as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
