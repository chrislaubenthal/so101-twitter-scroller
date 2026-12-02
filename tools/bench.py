"""The test bench: the arm does something, and the page on the phone says what the glass felt.

With the test page open on the phone (tools/phone.py serve) every touch comes back with its place and its
time, and the feed scene reports where each of its buttons is. That turns questions that photos answer
badly into measurements, and lets the arm practise without anybody watching and without a real account:

    register   how does the photo move when a joint is a little off the photo pose? (once per photo pose)
    glass      the map: where the page is in the photo, and at which pose the stylus touches which place.
               Felt twice: along the taught lowering (the swipe drags on from there) and straight down (taps
               must hold their place). Writes gestures/<name>.tapmap.json. --resume takes over an earlier run.
    taps       taps through the map, as the act taps: reported? where? a tap, a drag, or two touches?
    swipes     the swipe in several variants on the copy of the feed: how far does it scroll, does the feed
               coast on after the stylus has left, does it open a post?
    loop       the whole act (scroll.py) on the copy of the feed, with the page's own knowledge standing in
               for the cloud reader, and a tally at the end: likes on the right posts, "Show more", returns.
    night      register (if missing), glass, swipes, loop, one after the other.
    upright    which way up is the photo? Told from the direction in which the words in it run; the answer is
               noted in gestures/rig.json and is the default of --rotate from then on.
    line       the glass along the taught swipe. --auto also feels before its start, as far down as a touch
               may begin on this phone, and notes where the long swipe may set out.
    classic    the taught swipe on the copy of the feed. --auto-long lays the long swipe over that line,
               --store-long keeps it for scroll.py --long if every swipe was clean.
    repeat, photos, where, lean: single measurements (how repeatable is a touch; the photo pose; where the
               page lies now; how upright a tap can come down).

    python tools/bench.py night            # everything, about three quarters of an hour
    python tools/bench.py glass            # only measure the map again (the phone was moved)

What the bench found on the arm (1 December 2026), and what the tools do about it:
  - Light contact flickers: the phone sees the stylus, loses it and sees it again, and every time is a tap to
    it. A swipe that presses less than 0.15 of the lowering beyond first contact opens posts and flings the
    feed; at 0.3 it drags 200 +- 1 points and nothing else happens.
  - Along the taught lowering, which is slanted, a tap skates 20 to 40 points while it presses: a drag to the
    phone. Straight down (the lowering minus its sideways travel, from a standstill above the spot) it does
    not move at all, but only at the speed it was felt at, and only if it starts where the feeling started.
  - Crossing from the photo pose to a spot over the glass, the shoulder trails its command and the stylus
    grazed the glass: the way through the air is an arch now (tap_map.cross).
  - The servos answer small commands late or not at all (dead bands of two to three degrees): whatever a tap
    does, the glass has to be felt the same way first. That is why the map is felt and not computed.

Nothing here works blind. The page must be in front on the phone. A touch the page does not confirm, a
touch while the stylus should be in the air, a guess that does not fit what was measured around it, a tap
that lands far from where it was aimed, a page that is no longer where the first photo showed it (the phone
has moved): each stops the run, the stylus lifts and the arm parks. The phone has to be fixed to the table:
a stylus that presses and moves drags a loose phone along. Results go to outputs/bench_<time>/.
"""

import argparse
import json
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phone  # noqa: E402
import rig  # noqa: E402
import swipe  # noqa: E402
import tap_map  # noqa: E402
from swipe import HOVER_S, TAG, air_seconds, rel  # noqa: E402

MM_PER_PT = tap_map.MM_PER_PT
TEMP_LIMIT = 58          # degrees Celsius at which the bench stops (the servos switch off at 70)
ENVELOPE_DEG = 12.0      # how far beyond everything that was taught a commanded joint angle may lie
MAX_MISSES = 3           # touches in a row that the page did not confirm
MOVED_MM = 6.0           # a tap this far from its aim, twice in a row: the phone is not where it was
CREPT_MM = 1.5           # the page this far from where the first photo showed it: the phone has crept
TAP_LIFT = 0.75          # a tap starts this much of the lowering above the pose of first contact, as the feeling did
TAP_SPEED = 1.2          # ... and sinks at this many lowerings per second, as the feeling did
DRAG_PT = 10.0           # a touch that travels further than this is a drag to the phone, not a tap
LONG_S = 0.45            # ... and one that lasts longer than this a long press
LEAVES_S = 0.35          # the tip leaves the glass this long after the command to lift has ended (the arm lags by some 0.2 s);
#                          a touch within that time belongs to the tap. (With 0.1 s here, a tap seen twice stopped the bench.)
AIR = (TAG["glide"], TAG["approach"], TAG["return"], TAG["park"], TAG["hover"], TAG["photo"])
FLOOR_MARGIN_MM = 5.0    # the long swipe sets out this much above the height from which a touch may begin (rig: bottom_mm)
MAX_REACH = 0.35         # ... and at most this much of the taught stroke before its start: further out the line was never felt
LONG_BACK_PT = 6.0       # a long swipe to keep wipes back less than this as it leaves the glass
LONG_DRAG_PT = 250.0     # ... and drags the feed at least this far
COARSE = {"xs": [0.2, 0.5, 0.8], "ys": [0.12, 0.37, 0.62, 0.87], "r": 9}
DENSE = {"xs": [0.08, 0.22, 0.36, 0.5, 0.64, 0.78, 0.92], "ys": [0.05, 0.14, 0.23, 0.32, 0.41, 0.5, 0.59, 0.68, 0.77, 0.86, 0.95], "r": 5}


class Unsafe(Exception):
    """The bench cannot vouch for where the stylus is or what it would touch: stop."""


class Bench:
    def __init__(self, args):
        self.args = args
        self.gesture = swipe.load_gesture(args.name)
        self.P = tap_map.paths(self.gesture)
        self.raw = tap_map.load_raw(args.name)
        self.link = phone.Link(args.port)
        if not self.link.running():
            raise SystemExit("The server of the phone page is not running: ./venv_so101/bin/python tools/phone.py serve")
        self.out = swipe.OUT_DIR / f"bench_{datetime.now():%Y%m%d_%H%M%S}"
        self.misses = 0
        self.max_misses = MAX_MISSES
        self.late = 0            # contacts the glass answered only after the stylus had stopped sinking
        self.results: list[dict] = []
        self.alarm: str | None = None
        self.cam = None
        self.done = threading.Event()
        taught = [np.array(p["cmd"], dtype=float) for p in self.raw.get("points", []) if p]
        taught += [np.array(v["cmd"], dtype=float) for v in self.gesture["poses"].values()]
        taught = np.array(taught)[:, :5]
        envelope = float(getattr(args, "envelope", None) or ENVELOPE_DEG)
        self.low, self.high = taught.min(axis=0) - envelope, taught.max(axis=0) + envelope
        self.photo_target = np.array(self.gesture["poses"][swipe.PHOTO]["actual"], dtype=float)

    # -- guards
    def page_in_front(self):
        s = self.link.state()
        page = s["page"] or {}
        if not s["connected"] or not page.get("visible", True):
            raise Unsafe(f"The test page is not in front on the iPhone (no report for {s['silent_s']:.0f} s).")
        if self.alarm:
            raise Unsafe(self.alarm)

    def inside(self, pose):
        pose = np.asarray(pose, dtype=float)[:5]
        if np.any(pose < self.low) or np.any(pose > self.high):
            raise Unsafe(f"Pose outside the taught range: {swipe.fmt(pose)}")

    def health(self) -> dict:
        """Temperature, load and voltage of the servos; stops the bench before one gets hot."""
        bus = getattr(self.session.robot, "bus", None)
        out = {}
        for name in ("Present_Temperature", "Present_Load", "Present_Voltage"):
            try:
                out[name] = {k: float(v) for k, v in bus.sync_read(name, normalize=False).items()}
            except Exception as e:  # a failed status read is no reason to stop
                out[name] = {"error": str(e)[:80]}
        temps = [v for v in out["Present_Temperature"].values() if isinstance(v, float)]
        if temps and max(temps) >= TEMP_LIMIT:
            raise Unsafe(f"A servo is at {max(temps):.0f} degrees. Pause.")
        return out

    def tag_near(self, t: float, before: float = 0.3, after: float = 0.12) -> set:
        """The log tags of the motion around wall-clock time t."""
        log = self.arm.log[-1500:]
        return {int(row[2]) for row in log if t - before <= self.wall0 + row[0] <= t + after}

    def watch(self):
        """Runs beside every experiment: a touch while the stylus is meant to be in the air, or the page gone
        from the screen, stops the arm at once."""
        seen = self.link.last()
        while not self.done.is_set():
            try:
                events = self.link.events(seen, 0.4)
                state = self.link.state()
            except phone.NoPhone:
                return self.sound("The server of the phone page no longer answers.")
            except Exception as e:   # whatever it is: without this watch nobody notices a stray touch
                return self.sound(f"The watcher has failed ({type(e).__name__}: {e}).")
            for e in events:
                seen = e["id"]
                if e.get("k") != "down":
                    continue
                time.sleep(0.15)          # let the motion log reach the moment of the touch
                tags = self.tag_near(e["t"])
                if tags and tags <= set(AIR):
                    self.sound(f"Touch at ({e['x']:.0f}, {e['y']:.0f}) while the stylus should be in the air.")
            page = state["page"] or {}
            if not state["connected"] or not page.get("visible", True):
                self.sound("The test page is no longer in front on the iPhone.")

    def sound(self, text: str):
        if not self.alarm:
            self.alarm = text
            self.arm.stop = True      # the next control tick lifts the stylus and brings the arm back

    # -- feeling for the glass
    def step(self, pose, tag: int):
        """One control tick at `pose`."""
        if self.arm.stop:
            raise swipe.Stopped
        self.arm.follow(lambda u: pose, 1.0 / swipe.CONTROL_HZ, lambda u: tag)

    def probe(self, guess, start: float = -0.75, limit: float = 0.45, speed: float = 1.2, hold_s: float = 0.08,
              press: float = 0.0, press_speed: float = 0.4, direction=None, path=None) -> dict | None:
        """Lower the stylus towards `guess` and stop the moment the page reports the touch.

        Depth is counted along `direction` (default: the taught lowering): 0 is the pose `guess`, -1 one full
        lowering above it. The stylus comes fast to `start`, then sinks by `speed` per second, at most to
        `limit`. With `press`, it then sinks that much further, slowly, and the page's reports tell how far the
        tip slid sideways per unit of depth. Returns where the glass was felt (page points), the depth at that
        moment, the commanded and the measured pose there, and how the touch ended; None if nothing was felt.
        `path`: instead of a straight line, the pose for each depth (see hooked()).
        """
        a, arm, P, link = self.args, self.arm, self.P, self.link
        guess = np.asarray(guess, dtype=float)
        down = P["down"] if direction is None else np.asarray(direction, dtype=float)
        at = (lambda d: guess + d * down) if path is None else path
        self.inside(at(start))
        self.inside(at(limit + press))
        self.page_in_front()
        after, i0 = link.last(), len(arm.log)
        felt = {}
        done = threading.Event()

        def listen():
            seen = after
            while not done.is_set():
                try:
                    events = link.events(seen, 0.5)
                except phone.NoPhone:
                    return
                for e in events:
                    seen = e["id"]
                    if e.get("k") == "down" and "e" not in felt:
                        felt["e"] = e
                        return

        ear = threading.Thread(target=listen, daemon=True)
        ear.start()
        try:
            top = at(start)
            tap_map.cross(arm, P, top, a, TAG["approach"])
            arm.hold(HOVER_S, TAG["hover"])
            arm.contact = True
            depth = start
            trace = [(len(arm.log) - 1, depth)]      # which row of the log was commanded to which depth
            while depth < limit and "e" not in felt:
                depth = min(limit, depth + speed / swipe.CONTROL_HZ)
                self.step(at(depth), TAG["tap"])
                trace.append((len(arm.log) - 1, depth))
            reached = depth
            in_time = "e" in felt          # the report stopped the descent (anything later is no measurement)
            if in_time:
                arm.hold(hold_s, TAG["tap"])
                trace.append((len(arm.log) - 1, depth))
                while press and depth < reached + press:
                    depth = min(reached + press, depth + press_speed / swipe.CONTROL_HZ)
                    self.step(at(depth), TAG["hold"])
                    trace.append((len(arm.log) - 1, depth))
                if press:
                    arm.hold(0.15, TAG["hold"])
            arm.move(top, a.up_s, TAG["lift"])
            arm.contact = False
            tap_map.cross(arm, P, P["rest"], a, TAG["return"])
        finally:
            done.set()
        ear.join(timeout=2.0)
        rows = np.array(arm.log[i0:], dtype=float)
        when = self.wall0 + rows[:, 0]
        lowering = np.isin(rows[:, 2], (TAG["tap"], TAG["hold"], TAG["lift"]))
        window = (when[lowering][0] - 0.05, when[lowering][-1] + LEAVES_S)
        stray = [q for q in link.touches(after) if q["k"] == "down" and not window[0] <= q["t"] <= window[1]]
        if stray:   # the glass was touched while the stylus was meant to be in the air: nothing here can be trusted
            raise Unsafe(f"The stylus touched the glass outside the lowering, at ({stray[0]['x']:.0f}, {stray[0]['y']:.0f}).")
        if "e" in felt and not in_time:
            # The stylus sank to its limit unanswered, and the glass reported it only on the way up: it had been
            # pressing and skating for a while by then. Neither the depth nor the place of such a report says
            # where the glass is (the night of 1 December: one bogus contact like this, and every guess after it
            # lay under the glass).
            self.late += 1
            felt.clear()
        if "e" not in felt:
            self.misses += 1
            if self.misses >= self.max_misses:
                raise Unsafe(f"No glass felt {self.misses} times in a row.")
            return None
        self.misses = 0
        stroke = link.wait_stroke(after, 2.0)
        if stroke is None or stroke[-1]["k"] != "up":
            raise Unsafe("The page has not reported that the stylus lifted off.")
        depth_cmd = np.interp(np.arange(len(rows)), [i - i0 for i, _ in trace], [d for _, d in trace])   # flat while it rests
        pressed_until = when[trace[-1][0] - i0] + 0.2
        e, up = stroke[0], stroke[-1]
        onset = float(np.interp(e["t"], when, depth_cmd))
        xs, ys = np.array([q["x"] for q in stroke]), np.array([q["y"] for q in stroke])
        ts = np.array([q["t"] for q in stroke])
        meas = np.array([np.interp(e["t"], when, rows[:, 9 + j]) for j in range(5)])
        out = {"x": e["x"], "y": e["y"], "onset": round(onset, 4), "reached": round(reached, 4),
               "pose": np.round(at(onset), 3).tolist(), "meas": np.round(meas, 3).tolist(),
               "x_up": up["x"], "y_up": up["y"], "held_s": round(up["t"] - e["t"], 3),
               "moved_pt": round(float(np.hypot(xs - xs[0], ys - ys[0]).max()), 2), "late_s": round(e["got"] - e["t"], 3)}
        if press:   # sideways travel per unit of depth, from the stretch where the stylus was pressed further
            depth_at = np.interp(ts, when, depth_cmd)
            use = (depth_at > reached + 0.03) & (ts <= pressed_until)
            if use.sum() >= 4 and np.ptp(depth_at[use]) > 0.05:
                out["slide"] = [round(float(np.polyfit(depth_at[use], xs[use], 1)[0]), 1),
                                round(float(np.polyfit(depth_at[use], ys[use], 1)[0]), 1)]
        return out

    def tap_along(self, touch, normal, lift: float = TAP_LIFT, deep: float = 0.2, speed: float = TAP_SPEED,
                  hold_s: float = tap_map.SHORT_S, up_s: float = 0.25, approach=None, bend: float = 0.3,
                  bounce_pt: float = 0.0) -> dict | None:
        """The tap as it is meant to be used: from the photo pose over the spot, down along `normal` to `deep`
        beyond `touch` at `speed` lowerings per second, hold, up, back. Returns what the page reported, or None.
        With `approach`, the way down is hooked(): along `approach` first, along `normal` from `bend` above the touch."""
        seconds = (lift + deep) / speed
        a, arm, P, link = self.args, self.arm, self.P, self.link
        touch, normal = np.asarray(touch, dtype=float), np.asarray(normal, dtype=float)
        at = (lambda d: touch + d * normal) if approach is None else hooked(touch, normal, approach, bend)
        top, bottom = at(-lift), at(deep)
        self.inside(top)
        self.inside(bottom)
        self.page_in_front()
        after, i0 = link.last(), len(arm.log)
        tap_map.cross(arm, P, top, a, TAG["approach"])
        arm.hold(HOVER_S, TAG["hover"])
        arm.contact = True
        i1 = len(arm.log)
        arm.follow(lambda u: at(-lift + u * (lift + deep)), seconds, lambda u: TAG["tap"])   # at one even speed, as tap_map.tap does
        i2 = len(arm.log)
        arm.hold(hold_s, TAG["tap"])
        arm.move(top, up_s, TAG["lift"])
        arm.contact = False
        tap_map.cross(arm, P, P["rest"], a, TAG["return"])
        stroke = link.wait_stroke(after, 1.5)
        rows = np.array(arm.log[i0:], dtype=float)
        when = self.wall0 + rows[:, 0]
        lowering = np.isin(rows[:, 2], (TAG["tap"], TAG["lift"]))
        window = (when[lowering][0] - 0.05, when[lowering][-1] + LEAVES_S)
        stray = [q for q in link.touches(after) if q["k"] == "down" and not window[0] <= q["t"] <= window[1]]
        # With `bounce_pt`: a touch right after the tap and at its place is the stylus touching once more as it leaves.
        # That is what the tuning is there to count, not a reason to stop.
        again = [q for q in stray if stroke is not None and bounce_pt and window[1] < q["t"] <= window[1] + 1.2
                 and np.hypot(q["x"] - stroke[0]["x"], q["y"] - stroke[0]["y"]) <= bounce_pt]
        stray = [q for q in stray if q not in again]
        if stray:
            raise Unsafe(f"The stylus touched the glass outside the tap, at ({stray[0]['x']:.0f}, {stray[0]['y']:.0f}).")
        if stroke is None:
            self.misses += 1
            if self.misses >= self.max_misses:
                raise Unsafe(f"The page has not confirmed {self.misses} touches in a row.")
            return None
        if stroke[-1]["k"] != "up":
            raise Unsafe("The page has not reported that the stylus lifted off.")
        self.misses = 0
        depth_cmd = np.interp(np.arange(len(rows)), [i1 - i0, i2 - i0 - 1], [-lift, deep])   # flat before and after the way down
        e, up = stroke[0], stroke[-1]
        xs, ys = np.array([q["x"] for q in stroke]), np.array([q["y"] for q in stroke])
        touches = sum(q["k"] == "down" and window[0] <= q["t"] <= window[1] for q in link.touches(after)) + len(again)
        return {"x": e["x"], "y": e["y"], "x_up": up["x"], "y_up": up["y"], "onset": round(float(np.interp(e["t"], when, depth_cmd)), 3),
                "touches": int(touches),
                "held_s": round(up["t"] - e["t"], 3), "moved_pt": round(float(np.hypot(xs - xs[0], ys - ys[0]).max()), 2),
                "slide": [round(float(up["x"] - e["x"]), 1), round(float(up["y"] - e["y"]), 1)]}

    # -- the camera
    def to_photo(self) -> np.ndarray:
        """Into the photo pose the same way every time (tap_map.PhotoPose); returns the measured pose there."""
        return self.arm.photo_pose.enter(self.arm, self.args)

    def camera(self):
        if self.cam is None:
            import camera_shot

            self.cam = camera_shot.open_camera()
        return self.cam

    def shoot(self, name: str | None = None, delay: float = 0.3):
        """A photo from where the arm is, once the picture stands still (upright)."""
        import cv2

        self.arm.hold(delay, TAG["photo"])
        img, _ = swipe.steady_photo(self.camera(), self.args.rotate, 1.5, lambda: self.arm.stop)
        if self.arm.stop:
            raise swipe.Stopped
        if name:
            cv2.imwrite(str(self.out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return img

    # -- running
    def run(self, body):
        args = self.args
        args.yes = True
        self.page_in_front()
        self.session = tap_map.Session(self.gesture, self.P, args)
        stopped = None
        guard = None
        try:
            with self.session as arm:
                self.arm = arm
                self.wall0 = time.time() - (time.perf_counter() - arm.t0)
                signal.signal(signal.SIGTERM, lambda *_: setattr(arm, "stop", True))
                self.out.mkdir(parents=True, exist_ok=True)
                print(f"Servos: {self.brief(self.health())}", flush=True)
                guard = threading.Thread(target=self.watch, daemon=True)
                guard.start()
                self.session.to_rest()
                try:
                    body()
                except Unsafe as e:
                    stopped = str(e)
                    print(f"\n■ Aborted: {e}", flush=True)
                print(f"Servos: {self.brief(self.health())}", flush=True)
        finally:
            self.done.set()
            if guard is not None:
                guard.join(timeout=2.0)
            if self.cam is not None:
                self.cam.release()
            if self.alarm and not stopped:
                stopped = self.alarm
                print(f"\n■ Aborted: {self.alarm}", flush=True)
            self.save(stopped)
        return stopped

    @staticmethod
    def brief(h: dict) -> str:
        t = h.get("Present_Temperature", {})
        v = h.get("Present_Voltage", {})
        temps = [x for x in t.values() if isinstance(x, float)]
        volts = [x for x in v.values() if isinstance(x, float)]
        return (f"{max(temps):.0f} degrees (the warmest)" if temps else "temperature cannot be read") + \
               (f", {min(volts) / 10:.1f} V" if volts else "")

    def save(self, stopped):
        if not self.out.exists():
            return
        (self.out / "results.json").write_text(json.dumps(
            {"command": self.args.command, "args": {k: v for k, v in vars(self.args).items() if k != "func"},
             "stopped": stopped, "geometry": self.link.geometry(), "results": self.results}, indent=1, ensure_ascii=False, default=str))
        arm = getattr(self, "arm", None)
        if arm is not None and arm.log:
            cols = ["t", "swipe", "tag"] + [f"cmd_{j}" for j in swipe.JOINTS] + [f"meas_{j}" for j in swipe.JOINTS]
            np.savez_compressed(self.out / "log.npz", data=np.array(arm.log, dtype=np.float32), columns=np.array(cols),
                                wall0=self.wall0)
        print(f"Results: {rel(self.out)}/", flush=True)


# ----------------------------------------------------------------------------- the glass, as the arm feels it
class Surface:
    """From a place on the page (points) to the commanded pose at which the stylus just touches the glass there.

    Fitted to probes: a plane through few of them, a curved sheet from six on, and from two dozen on a sheet
    weighted towards the probes near the place asked for.
    """

    LOCAL_FROM, LOCAL_PT = 24, 180.0

    def __init__(self, samples=None):
        self.xy = np.empty((0, 2))
        self.pose = np.empty((0, 6))
        for sample in samples or []:
            self.add(sample["xy"], sample["pose"])

    def add(self, xy, pose):
        self.xy = np.vstack([self.xy, np.asarray(xy, dtype=float)])
        self.pose = np.vstack([self.pose, np.asarray(pose, dtype=float)])

    def __len__(self):
        return len(self.xy)

    def _terms(self, xy, curved: bool):
        x, y = (np.atleast_2d(xy) / 400.0).T
        cols = [np.ones_like(x), x, y] + ([x * x, x * y, y * y] if curved else [])
        return np.stack(cols, axis=1)

    def at(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        n = len(self)
        if n < 3:
            raise ValueError("Too few sample points.")
        curved = n >= 6
        weights = np.ones(n)
        if n >= self.LOCAL_FROM:
            weights = np.exp(-0.5 * (np.hypot(*(self.xy - xy).T) / self.LOCAL_PT) ** 2) + 1e-3
        A = self._terms(self.xy, curved) * weights[:, None]
        coef, *_ = np.linalg.lstsq(A, self.pose * weights[:, None], rcond=None)
        return (self._terms(xy, curved) @ coef)[0]

    def tangents(self, xy, step: float = 12.0):
        """How the pose changes per page point to the right and per page point down the page."""
        x, y = np.asarray(xy, dtype=float)
        return ((self.at([x + step, y]) - self.at([x - step, y])) / (2 * step),
                (self.at([x, y + step]) - self.at([x, y - step])) / (2 * step))

    def plausible(self, xy, pose, per_pt: float = 0.12, slack: float = 2.5) -> bool:
        """Does `pose` fit the probe nearest to `xy`? Neighbouring places differ by well under a degree per millimetre."""
        if not len(self):
            return True
        k = int(np.argmin(np.hypot(*(self.xy - np.asarray(xy, dtype=float)).T)))
        gap = float(np.hypot(*(self.xy[k] - np.asarray(xy, dtype=float))))
        return bool(np.abs(np.asarray(pose, dtype=float)[:5] - self.pose[k, :5]).max() <= slack + per_pt * gap)

    def distance(self, xy) -> float:
        """Points to the nearest probe."""
        return float(np.hypot(*(self.xy - np.asarray(xy, dtype=float)).T).min()) if len(self) else float("inf")

    def scatter(self) -> np.ndarray:
        """How far each probe lies from the sheet fitted to all the others (degrees per joint, rms)."""
        if len(self) < 8:
            return np.zeros(5)
        errors = []
        for i in range(len(self)):
            rest = Surface()
            rest.xy, rest.pose = np.delete(self.xy, i, axis=0), np.delete(self.pose, i, axis=0)
            errors.append(rest.at(self.xy[i])[:5] - self.pose[i, :5])
        return np.sqrt(np.mean(np.square(errors), axis=0))


class Slide:
    """How far the stylus tip travels sideways per unit of the taught lowering, as a plane over the page.

    The taught lowering is not straight down: pressed further, the tip skates across the glass. Knowing by
    how much gives the direction that really is straight down (normal()).
    """

    def __init__(self, coef=None):
        self.coef = np.zeros((3, 2)) if coef is None else np.asarray(coef, dtype=float)

    @staticmethod
    def _terms(xy):
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        return np.hstack([np.ones((len(xy), 1)), xy / 400.0])

    @classmethod
    def constant(cls, slide) -> "Slide":
        """The same everywhere on the page."""
        return cls(np.vstack([np.asarray(slide, dtype=float), np.zeros((2, 2))]))

    @classmethod
    def fit(cls, xy, slide) -> "Slide":
        xy, slide = np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(slide, dtype=float).reshape(-1, 2)
        if len(xy) == 0:
            return cls()
        if len(xy) < 10:   # a tip that sticks and then lets go: single values are rough, a tilted plane through a few of them is worse
            return cls.constant(np.median(slide, axis=0))
        A = cls._terms(xy)
        coef, *_ = np.linalg.lstsq(A, slide, rcond=None)
        if len(xy) >= 8:   # once more without the fifth that fits worst: a tip that stuck, a touch that came late
            miss = np.hypot(*(A @ coef - slide).T)
            keep = miss <= np.quantile(miss, 0.8)
            coef, *_ = np.linalg.lstsq(A[keep], slide[keep], rcond=None)
        return cls(coef)

    def at(self, xy) -> np.ndarray:
        return (self._terms(xy) @ self.coef)[0]

    def plus(self, other: "Slide") -> "Slide":
        return Slide(self.coef + other.coef)


def normal(sheet: Surface, slide: Slide, xy, down) -> np.ndarray:
    """The joint motion that lowers the tip straight down at `xy`: the taught lowering minus its sideways part."""
    tx, ty = sheet.tangents(xy)
    cx, cy = slide.at(xy)
    n = np.asarray(down, dtype=float) - cx * tx - cy * ty
    n[swipe.GRIPPER] = 0.0
    return n


class Guess:
    """A first idea of the pose for a place on the page, corrected by what has been felt so far.

    The idea comes from somewhere else (the map there was before, or the taught points moved to where the
    phone lies now): it knows how the pose changes across the page. What has been felt says how far the idea
    is off, and that correction is taken from the contacts nearest by, the nearer the more. Nothing is ever
    extended into the blue from a handful of points.
    """

    def __init__(self, prior):
        self.prior = prior
        self.xy = np.empty((0, 2))
        self.off = np.empty((0, 6))       # felt pose minus the idea, per contact

    def add(self, xy, pose):
        self.xy = np.vstack([self.xy, np.asarray(xy, dtype=float)])
        self.off = np.vstack([self.off, np.asarray(pose, dtype=float) - self.prior(xy)])

    def at(self, xy) -> np.ndarray:
        idea = np.asarray(self.prior(xy), dtype=float)
        if not len(self.xy):
            return idea
        gap = np.hypot(*(self.xy - np.asarray(xy, dtype=float)).T)
        near = np.argsort(gap)[:4]
        weight = 1.0 / (gap[near] ** 2 + 20.0 ** 2)
        return idea + (weight[:, None] * self.off[near]).sum(axis=0) / weight.sum()


def safe_area(geometry: dict, margin: float = 22.0, bottom: float = 34.0, top: float = 12.0):
    """The part of the page the stylus may aim at: clear of its rims, and well clear of the browser's bar below it.
    At the top it goes close to the rim: there, in the app, is the Back arrow of an opened post."""
    w, h = float(geometry.get("w") or 0), float(geometry.get("h") or 0)
    if w < 200 or h < 300:
        raise Unsafe("The page has not reported its size.")
    return margin, top, w - margin, h - bottom


def page_dots(link) -> tuple[np.ndarray, float]:
    """The dots the page shows right now, as it reports them."""
    for _ in range(40):
        page = link.state()["page"] or {}
        view = page.get("view") or {}
        if page.get("scene") == "grid" and view.get("dots"):
            return np.array(view["dots"], dtype=float), float(view["r"])
        time.sleep(0.1)
    raise Unsafe("The page reports no dot pattern.")


def see_dots(img, link, guess=None):
    """The page's dots in a photo: (page points, pixels, homography)."""
    import look
    import pattern

    dots, r = page_dots(link)
    display = look.find_display(img) if guess is None else None
    if guess is None and display is None:
        raise Unsafe("The display cannot be recognised in the photo. Does the iPhone lie completely in the camera's picture?")
    return pattern.match(img, dots, r, display=display, guess=guess, tolerance=55.0 if guess is None else 70.0)


def page_in_photo(bench, reg=None, tag: str = ""):
    """Photograph the coarse, then the fine dot pattern: (PageMap in the pixels of the reference photo, photo, measured pose)."""
    import pattern

    bench.link.show("grid", **COARSE)
    bench.to_photo()
    _, _, H = see_dots(bench.shoot(f"pattern_coarse{tag}.jpg"), bench.link)
    if H is None:
        raise Unsafe("The coarse dot pattern cannot be found in the photo.")
    bench.link.show("grid", **DENSE)
    pose = bench.to_photo()
    img = bench.shoot(f"pattern_fine{tag}.jpg")
    page, pixel, _ = see_dots(img, bench.link, H)
    if len(page) < 30:
        raise Unsafe(f"Only {len(page)} dots of the fine dot pattern can be found.")
    if reg is not None:
        pixel = reg.to_reference(pixel, pose)
    return pattern.PageMap(page, pixel), img, pose


def page_shift(before, now, geometry: dict) -> float:
    """How far (mm on the table) the page lies in `now` from where it lay in `before` (two PageMaps)."""
    spots = np.array([[fx * geometry["w"], fy * geometry["h"]] for fx in (0.2, 0.5, 0.8) for fy in (0.15, 0.5, 0.85)])
    shift = now.to_pixel(spots) - before.to_pixel(spots)
    px_per_pt = float(np.hypot(*(before.to_pixel(spots[4] + [50, 0])[0] - before.to_pixel(spots[4] - [50, 0])[0]))) / 100.0
    return float(np.hypot(*shift.T).max()) / px_per_pt * MM_PER_PT


def page_offset(before, now, geometry: dict) -> tuple[float, float, float]:
    """Which way the page lies in `now` from where it lay in `before` (two PageMaps), seen from the phone itself:
    (mm towards the display's right edge, mm towards its bottom edge, degrees clockwise seen from above).

    The camera stands where it stood (both maps are in the pixels of the photo pose), so this is how far the
    phone itself has moved: push it back by as much and it lies where the map was measured.
    """
    centre, step = np.array([geometry["w"] / 2, geometry["h"] / 2]), 50.0
    at = before.to_pixel([centre, centre + [step, 0], centre + [0, step]])
    ex, ey = (at[1] - at[0]) / step, (at[2] - at[0]) / step       # pixels per page point along the page's own axes
    new = now.to_pixel([centre, centre + [step, 0]])
    right, down = np.linalg.solve(np.array([ex, ey]).T, new[0] - at[0]) * MM_PER_PT
    turn = np.degrees(np.arctan2(new[1][1] - new[0][1], new[1][0] - new[0][0]) - np.arctan2(ex[1], ex[0]))
    return float(right), float(down), float((turn + 180.0) % 360.0 - 180.0)


def say_offset(right: float, down: float, turn: float) -> list[str]:
    """The offset in words, and what to do about it."""
    def way(mm, plus, minus):
        return f"{abs(mm):.1f} mm towards {plus if mm > 0 else minus}"

    sides, ends = ("the right side of the display", "the left side of the display"), ("its bottom edge", "its top edge")
    lines = [f"  Seen from the phone itself: {way(right, *sides)}, {way(down, *ends)}, "
             f"turned {abs(turn):.1f} degrees {'clockwise' if turn > 0 else 'counter-clockwise'}."]
    if np.hypot(right, down) >= 0.5 or abs(turn) >= 0.3:
        lines.append(f"  To make up for it, push the phone {way(-right, *sides)} and {way(-down, *ends)}"
                     + (f", and turn it {abs(turn):.1f} degrees {'counter-clockwise' if turn > 0 else 'clockwise'}." if abs(turn) >= 0.3 else "."))
    else:
        lines.append("  The phone lies where the map was measured.")
    return lines


def page_moved(bench, pagemap, reg, tag: str) -> float:
    """Photograph the dot pattern again: how far (mm on the table) has the page moved in the picture since `pagemap`?"""
    now, _, _ = page_in_photo(bench, reg, tag)
    bench.link.show("blank")
    return page_shift(pagemap, now, bench.link.geometry())


def earlier_page(bench, folder: Path):
    """Where the page lay in the first photos of an earlier run (read again from its two pattern photos)."""
    import cv2
    import pattern

    bench.link.show("grid", **COARSE)
    _, _, H = see_dots(cv2.imread(str(folder / "pattern_coarse.jpg")), bench.link)
    bench.link.show("grid", **DENSE)
    page, pixel, _ = see_dots(cv2.imread(str(folder / "pattern_fine.jpg")), bench.link, H)
    return pattern.PageMap(page, pixel)


def still_there(bench, pagemap, reg, tag: str, when: str):
    """Stop if the phone is no longer where the dot pattern showed it: a map of a phone that crept is worth nothing."""
    moved = page_moved(bench, pagemap, reg, tag)
    print(f"  Place of the iPhone {when}: {moved:.1f} mm in the photo against the beginning.", flush=True)
    if moved > CREPT_MM:
        raise Unsafe(f"The iPhone no longer lies where it lay: {when} it is shifted by {moved:.1f} mm in the photo. It has to lie firmly.")
    return moved


def registration(name: str):
    import pattern

    path = swipe.GESTURES_DIR / f"{name}.photo.json"
    return pattern.Registration.load(json.loads(path.read_text())) if path.exists() else None


# ----------------------------------------------------------------------------- single measurements
def repeat(args):
    """Feel for the glass at one taught point again and again: how repeatable is the place and the depth?"""
    bench = Bench(args)
    points = bench.raw.get("points") or []
    bench.link.show("blank")

    def body():
        for k in args.rings:
            guess = np.array(points[k - 1]["cmd"], dtype=float)
            guess[swipe.GRIPPER] = bench.P["rest"][swipe.GRIPPER]
            got, late = [], bench.late
            for n in range(args.repeat):
                r = bench.probe(guess, speed=args.speed, start=args.start, limit=args.limit)
                bench.results.append({"ring": k, "try": n, "report": r})
                if r is None:
                    bench.misses = 0      # here, counting them is the point
                    print(f"  Ring {k} #{n + 1}: nothing felt" + (" (reported only at lift-off)" if bench.late > late else ""), flush=True)
                    late = bench.late
                    continue
                got.append(r)
                print(f"  Ring {k} #{n + 1}: ({r['x']:6.1f}, {r['y']:6.1f})  contact at depth {r['onset']:+.3f}, "
                      f"stopped at {r['reached']:+.3f}, slid {r['moved_pt']:.1f} pt, reported after {1000 * r['late_s']:.0f} ms", flush=True)
            if len(got) >= 2:
                xy = np.array([[r["x"], r["y"]] for r in got])
                spread = np.hypot(*(xy - xy.mean(axis=0)).T)
                onset = np.array([r["onset"] for r in got])
                print(f"Ring {k}: {len(got)} of {args.repeat} felt. The place scatters by {spread.mean() * MM_PER_PT:.2f} mm on average "
                      f"(at most {spread.max() * MM_PER_PT:.2f} mm), depth of contact {onset.mean():+.3f} ± {onset.std():.3f}", flush=True)
            else:
                print(f"Ring {k}: {len(got)} of {args.repeat} felt.", flush=True)

    return bench.run(body)


def photos(args):
    """Come to the photo pose from different directions: how different are the photos?"""
    bench = Bench(args)
    points = bench.raw.get("points") or []
    bench.link.show("grid", **COARSE)
    P = bench.P
    centre = np.array(points[4]["cmd"], dtype=float)
    centre[swipe.GRIPPER] = P["rest"][swipe.GRIPPER]

    def leave(kind: str):
        arm = bench.arm
        if kind == "tap":      # as after a tap: above the middle of the display
            hover = centre - P["down"]
            arm.move(hover, air_seconds(arm.q, hover, args.approach_s), TAG["approach"])
        elif kind == "swipe":   # as after a swipe: along the swipe in the air
            arm.move(P["hover_a"], air_seconds(arm.q, P["hover_a"], args.approach_s), TAG["approach"])
            arm.move(P["hover_b"], 1.0, TAG["approach"])
        elif kind == "park":
            arm.move(P["park"], air_seconds(arm.q, P["park"], args.approach_s), TAG["park"])
        arm.move(P["rest"], air_seconds(arm.q, P["rest"], args.approach_s), TAG["return"])

    def body():
        ref, H = None, None
        for n in range(3 * args.repeat):
            kind = ("tap", "swipe", "park")[n % 3]
            leave(kind)
            pose = bench.to_photo()
            page, pixel, found = see_dots(bench.shoot(f"{n:03d}_{kind}.jpg"), bench.link, H)
            H = found if H is None else H
            if ref is None:
                ref = dict(zip(map(tuple, page), pixel))
            moved = np.array([pixel[i] - ref[tuple(q)] for i, q in enumerate(page) if tuple(q) in ref])
            bench.results.append({"n": n, "kind": kind, "pose": np.round(pose, 3).tolist(), "dots": len(page),
                                  "shift": np.round(moved.mean(axis=0), 2).tolist()})
            print(f"  {n:2d} {kind:>5}: measured - target {np.round(pose[:5] - bench.photo_target[:5], 2)}  {len(page)} dots, "
                  f"picture shifted by {np.round(moved.mean(axis=0), 1)} px against the first", flush=True)
        shifts = np.array([r["shift"] for r in bench.results])
        print(f"Range of the shift: {np.round(shifts.max(axis=0) - shifts.min(axis=0), 1)} px, "
              f"scatter {np.round(shifts.std(axis=0), 1)} px", flush=True)

    return bench.run(body)


def where(args):
    """A photo of the fine dot pattern from the photo pose: where the page lies in the picture right now."""
    bench = Bench(args)
    reg = registration(args.name)

    def body():
        pagemap, _, pose = page_in_photo(bench, reg)
        bench.results.append({"pose": np.round(pose, 3).tolist(), **pagemap.dump()})
        print(f"{len(pagemap.page)} dots found, error {pagemap.error():.2f} px, measured - target "
              f"{np.round(pose[:5] - bench.photo_target[:5], 2)}", flush=True)
        bench.link.show("blank")
        page = (bench.raw.get("page") or {}) if bench.raw.get("version") == 2 else {}
        if page.get("page"):    # the map is fixed to the table: a phone that lies elsewhere now is tapped just as well, but the
            import pattern      # bench's own tests (swipes, loop, taps) aim by where the page was when the map was measured

            moved = page_shift(pattern.PageMap.load(page), pagemap, bench.link.geometry())
            print(f"Compared with when the map was measured, the page lies {moved:.1f} mm elsewhere in the photo.", flush=True)
            offset = page_offset(pattern.PageMap.load(page), pagemap, bench.link.geometry())
            bench.results.append({"offset_mm": [round(offset[0], 2), round(offset[1], 2)], "turn_deg": round(offset[2], 2)})
            print("\n".join(say_offset(*offset)), flush=True)
            if args.store:      # the map itself stays: it is fixed to the table. Only where the page lies on it is noted anew.
                raw = tap_map.load_raw(args.name)
                raw["page"] = {"geometry": bench.link.geometry(), **pagemap.dump(), "noted": datetime.now().isoformat(timespec="seconds")}
                tap_map.save_raw(args.name, raw)
                print("The place of the page is noted anew in the map: the tests of the bench aim right again.", flush=True)

    return bench.run(body)


def upright(args):
    """Which way up is the photo? The copy of the feed is photographed from the photo pose and its text is read: the
    text recognition finds text whichever way it runs and says in which direction every word runs. From that
    direction follows how the picture has to be turned to stand upright. The answer is noted in gestures/rig.json
    (camera_rotate), and --rotate takes it from there."""
    import cv2
    import look

    args.rotate = 0                       # the picture as the camera delivers it
    bench = Bench(args)
    look.binary()
    found = {}

    def body():
        bench.link.show("feed", seed=args.seed)
        time.sleep(1.0)
        bench.to_photo()
        raw = bench.shoot("as_delivered.jpg")
        runs = np.array([w.quad[1] - w.quad[0] for line in look.read_text(bench.out / "as_delivered.jpg") for w in line.words
                         if len(w.text) >= 4]).reshape(-1, 2)          # from each word's first letter to its last
        bench.link.show("blank")
        if len(runs) < 15:
            raise Unsafe(f"Only {len(runs)} words can be read in the photo: is the whole display in the picture, and is it sharp?")
        total = runs.sum(axis=0)
        agree = float(np.hypot(*total) / np.hypot(*runs.T).sum())     # 1: every word runs the same way
        angle = float(np.degrees(np.arctan2(total[1], total[0])))     # 0: to the right; 90: down the picture
        quarter = int(round(angle / 90.0))
        found.update(words=len(runs), angle=round(angle, 1), agree=round(agree, 2), turn=(-90 * quarter) % 360)
        bench.results.append(dict(found))
        print(f"  {len(runs)} words read; they run at {angle:.0f} degrees in the picture as the camera delivers it "
              f"(0 = to the right, 90 = downwards), {agree:.0%} in agreement", flush=True)
        if agree < 0.9 or abs(angle - 90.0 * quarter) > 20.0:
            raise Unsafe("The words in the photo do not run one way: which way up it is cannot be told from them.")
        turns = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        cv2.imwrite(str(bench.out / "upright.jpg"), raw if not found["turn"] else cv2.rotate(raw, turns[found["turn"]]))

    stopped = bench.run(body)
    if stopped or "turn" not in found:
        return stopped or "no photo"
    rig.save({"camera_rotate": int(found["turn"])})
    print(f"The photo stands upright when it is turned by {found['turn']} degrees (upright.jpg in {rel(bench.out)}/ shows it). "
          f"Noted in {rel(rig.path())} as camera_rotate: --rotate takes it from there.", flush=True)
    return None


def register(args):
    """How does the photo move when a joint is a little off the photo pose? Measured joint by joint, stored with the gesture."""
    import pattern

    bench = Bench(args)
    bench.link.show("grid", **COARSE)
    shots = []   # (measured pose, {page dot: pixel})

    def body():
        H = None
        offsets = [(None, 0.0)] + [(j, d) for j in range(5) for d in (+args.step, -args.step)] + [(None, 0.0)]
        for n, (joint, delta) in enumerate(offsets):
            pose = bench.to_photo()
            if joint == swipe.PAN:      # the base joint sticks: it needs a push to move at all, and lands where it lands
                cmd = bench.arm.q.copy()
                cmd[joint] += 2.0 * delta
                bench.arm.move(cmd, 0.5, TAG["photo"])
                bench.arm.hold(0.4, TAG["photo"])
                pose = bench.arm.measured(0.2, TAG["photo"])
            elif joint is not None:     # the others are steered onto the offset by their measured angle
                aim = bench.photo_target.copy()
                aim[joint] += delta
                bench.arm.settle(aim, tol=0.12, max_s=2.5, tag=TAG["photo"])
                pose = bench.arm.measured(0.2, TAG["photo"])
            page, pixel, found = see_dots(bench.shoot(f"{n:03d}.jpg"), bench.link, H)
            H = found if H is None else H   # every later photo is matched against the first: the offsets are small
            shots.append((pose, dict(zip(map(tuple, page), pixel))))
            bench.results.append({"n": n, "joint": joint, "delta": delta, "pose": np.round(pose, 3).tolist(), "dots": len(page)})
            print(f"  {n:2d} " + (f"{swipe.JOINTS[joint]:>13} {delta:+.1f}" if joint is not None else "         reference")
                  + f": measured - target {np.round(pose[:5] - bench.photo_target[:5], 2)}, {len(page)} dots", flush=True)

    stopped = bench.run(body)
    if stopped or len(shots) < 8:
        return stopped or "too few photos"
    # every shot against the first: displacement of each dot = sum_j dq_j * G_j @ (x, y, 1)
    ref_pose, ref = shots[0]
    rows, rhs = [], []
    for pose, seen in shots[1:]:
        dq = pose[:5] - ref_pose[:5]
        for dot, pixel in seen.items():
            if dot not in ref:
                continue
            x, y = ref[dot]
            rows.append(np.concatenate([dq[j] * np.array([x, y, 1.0]) for j in range(5)]))
            rhs.append(pixel - ref[dot])
    A, B = np.array(rows), np.array(rhs)
    solution, *_ = np.linalg.lstsq(A, B, rcond=1e-6)
    G = solution.T.reshape(2, 5, 3).transpose(1, 0, 2)          # joint, (dx, dy), (x, y, 1)
    rest = A @ solution - B
    reg = pattern.Registration(ref_pose, G)
    centre = np.array([[420.0, 600.0]])
    print("\nShift at the centre of the picture per degree:", flush=True)
    for j in range(5):
        one = ref_pose.copy()
        one[j] += 1.0
        print(f"  {swipe.JOINTS[j]:>13}: {np.round(reg.shift(centre, one)[0], 1)} px")
    print(f"Left over after the model: {np.sqrt(np.mean(rest ** 2)):.2f} px (rms), largest {np.abs(rest).max():.1f} px")
    path = swipe.GESTURES_DIR / f"{args.name}.photo.json"
    path.write_text(json.dumps({"measured": datetime.now().isoformat(timespec="seconds"), "rotate": args.rotate,
                                "pan_from": tap_map.PAN_FROM, "rms_px": round(float(np.sqrt(np.mean(rest ** 2))), 3), **reg.dump()}, indent=1))
    print(f"Saved: {rel(path)}", flush=True)
    return None


# ----------------------------------------------------------------------------- the map
def glass(args):
    """Measure the glass: where the page is in the photo, where the stylus lands for which pose, what is straight down.

    1. A photo of the dot pattern ties page points to photo pixels.
    2. Outwards from one first contact the arm feels for the glass all over the page (and how the tip skates
       when pressed further). The first guesses come from the map there was before, or from the taught points.
    3. What was felt is the map: a tap comes down the way the feeling did and presses a little further.
    4. Taps at random places check it: does the phone report them, where, and do they hold their place?

    --resume FOLDER takes over what an earlier run felt (step 2), if the phone still lies where it lay then.
    """
    import look
    import pattern

    bench = Bench(args)
    points = bench.raw.get("points") or []
    x0, y0, x1, y1 = safe_area(bench.link.geometry())
    P = bench.P
    grip, down = P["rest"][swipe.GRIPPER], P["down"]
    reg = registration(args.name)
    try:
        old_map = tap_map.TapMap(bench.raw, bench.gesture)
    except tap_map.NoMap:
        old_map = None
    rng = np.random.default_rng(args.seed)
    first, second, pecks, checks = [], [], [], []
    state = {"pagemap": None, "slide": Slide(), "depth": None}

    def body():
        # ---- 1. the page in the photo
        pagemap, state["photo"], state["photo_pose"] = page_in_photo(bench, reg)
        state["pagemap"], state["camera"] = pagemap, bench.camera().label
        print(f"Page in the photo: {len(pagemap.page)} dots, error {pagemap.error():.2f} px"
              + ("" if reg is not None else "  (without photo registration: bench.py register is missing)"), flush=True)
        bench.link.show("blank")

        # ---- 2. feeling for the glass
        sheet = Surface()

        def keep(r, source):
            sheet.add([r["x"], r["y"]], r["pose"])
            if state.get("guess") is not None:
                state["guess"].add([r["x"], r["y"]], r["pose"])
            first.append({"xy": [r["x"], r["y"]], "pose": r["pose"], "meas": r["meas"], "onset": r["onset"],
                          "slide": r.get("slide"), "source": source})

        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        prior = None      # a first idea of the pose for a place on the page
        if old_map is not None and old_map.covers(pagemap.to_pixel(centre)[0], margin_mm=0.0):
            prior = lambda xy: old_map.pose(pagemap.to_pixel(xy)[0])   # noqa: E731
            guess, source = prior(centre), "earlier map"
        elif len(points) == tap_map.POINTS:
            guess, source = np.array(points[4]["cmd"], dtype=float), "taught centre point"
        else:
            raise Unsafe("Neither an earlier map nor taught points: ./venv_so101/bin/python tools/tap_map.py teach")
        guess[swipe.GRIPPER] = grip
        # Everything after it hangs on the first contact, so it is felt several times and only believed if it
        # repeats: the glass does not always answer when it is first touched, and an answer that comes late is
        # too deep and in the wrong place. A map from the bench holds poses of first contact; taught points and
        # an older map hold poses that already press 0.3 of the lowering deeper: no further than that.
        earlier = []
        if args.resume:     # what an earlier run felt, if the phone still lies where it lay then
            folder = Path(args.resume)
            old = json.loads((folder / "results.json").read_text())
            earlier = [e for e in old["results"] if e.get("phase") == 1]
            was = next((e for e in old["results"] if e.get("phase") == 0), None)
            before = pattern.PageMap.load(was["pagemap"]) if was else earlier_page(bench, folder)
            bench.link.show("blank")
            moved = page_shift(before, pagemap, bench.link.geometry())
            if len(earlier) < 3 or moved > CREPT_MM:
                raise Unsafe(f"{rel(folder)} cannot be resumed: {len(earlier)} probed spots, and the iPhone lies "
                             f"{moved:.1f} mm elsewhere in the photo than back then.")
            print(f"{len(earlier)} probed spots taken over from {rel(folder)} (the iPhone lies {moved:.1f} mm elsewhere in the photo than back then).", flush=True)
        if earlier:
            near = min(earlier, key=lambda e: float(np.hypot(*(np.array(e["xy"]) - centre))))
            r = {"x": near["xy"][0], "y": near["xy"][1]}
        else:
            pressed = old_map is None or old_map.normals is None or prior is None
            tries, agree = [], []
            for speed in (1.2, 2.0, 1.2, 2.0, 1.2):
                r = bench.probe(guess, start=-1.2, limit=args.first_limit if pressed else args.limit, speed=speed)
                if r is not None:
                    tries.append(r)
                    agree = [t for t in tries if t["onset"] <= min(q["onset"] for q in tries) + 0.08]
                    if len(agree) >= 2:
                        break
                elif bench.misses >= MAX_MISSES - 1 and not tries:
                    break
            if len(agree) < 2:
                raise Unsafe("Where the glass should be, it does not answer reliably"
                             + (f" (depths of contact {[t['onset'] for t in tries]})." if tries else ". Does the iPhone still lie in the field?"))
            r = min(agree, key=lambda t: t["onset"])
            print(f"First contact ({source}) at ({r['x']:.0f}, {r['y']:.0f}), depth {r['onset']:+.2f} "
                  f"({len(agree)} of {len(tries)} tries agree).", flush=True)
        if prior is None:   # the taught points, shifted to where the phone lies now
            taught = Surface([{"xy": q["page"], "pose": q["cmd"]} for q in points if q.get("page")])
            shift = np.array([r["x"], r["y"]]) - np.array(points[4]["page"])
            prior = lambda xy: taught.at(np.asarray(xy, dtype=float) - shift)   # noqa: E731
            print(f"  The iPhone lies {np.hypot(*shift) * MM_PER_PT:.0f} mm elsewhere than when the points were taught.", flush=True)
        state["guess"] = guesses = Guess(prior)
        if earlier:
            for e in earlier:
                sheet.add(e["xy"], e["pose"])
                guesses.add(e["xy"], e["pose"])
                first.append({k: e.get(k) for k in ("xy", "pose", "meas", "onset", "slide", "source")})
        else:
            keep(r, source)

        grid = [np.array([x, y]) for y in np.linspace(y0, y1, args.rows) for x in np.linspace(x0, x1, args.columns)]
        todo = list(grid)
        retried = {}
        while todo:
            todo.sort(key=sheet.distance)
            target = todo.pop(0)
            gap = sheet.distance(target)
            if gap < args.skip_pt:
                continue
            if gap > args.reach_pt:   # too far from anything measured: go part of the way first
                near = sheet.xy[np.argmin(np.hypot(*(sheet.xy - target).T))]
                todo.append(target)
                target = near + (target - near) * (args.reach_pt / gap)
            guess = guesses.at(target)
            guess[swipe.GRIPPER] = grip
            if not sheet.plausible(target, guess):
                raise Unsafe(f"The guess for ({target[0]:.0f}, {target[1]:.0f}) does not fit the measurements beside it.")
            press = args.press if len(sheet) % 4 == 0 else 0.0   # the drag under load only at every fourth spot: it is the one
            why = "nothing felt"
            try:                                                   # motion here that pulls at the phone
                r = bench.probe(guess, press=press, limit=args.limit)
                if r is None:                                      # a light, slow touch is sometimes not registered: once more, faster
                    bench.misses -= 1
                    r = bench.probe(guess, press=press, limit=args.limit, speed=2.5)
                if r is not None and r["onset"] > args.late:       # deeper than everything around it says: did the glass answer late?
                    again = bench.probe(guess, limit=args.limit, speed=2.5)
                    if again is not None and again["onset"] <= args.late:
                        r = again                                  # it did: the second answer is the glass
                    elif again is None or abs(again["onset"] - r["onset"]) > 0.06:
                        r, why = None, "reported late"             # two answers that disagree are no measurement
            except Unsafe as e:
                if "outside the taught range" not in str(e):
                    raise
                r, why = None, "pose outside the allowed range"
            if r is None:
                print(f"  ({target[0]:3.0f}, {target[1]:3.0f}): {why}", flush=True)
                todo = [t for t in todo if np.hypot(*(t - target)) > 40.0]
                continue
            if len(sheet) >= 6 and np.hypot(r["x"] - target[0], r["y"] - target[1]) * MM_PER_PT > 3 * MOVED_MM:
                raise Unsafe(f"Contact {np.hypot(r['x'] - target[0], r['y'] - target[1]) * MM_PER_PT:.0f} mm beside the target: "
                             "the iPhone no longer lies where it lay.")
            keep(r, "tasten")
            print(f"  {len(sheet):3d}  target ({target[0]:3.0f}, {target[1]:3.0f}) -> ({r['x']:5.1f}, {r['y']:5.1f})  off by "
                  f"{np.hypot(r['x'] - target[0], r['y'] - target[1]) * MM_PER_PT:4.1f} mm, contact {r['onset']:+.2f}, "
                  f"slides {r.get('slide')} pt per depth", flush=True)
            key = (round(float(target[0])), round(float(target[1])))
            if np.hypot(r["x"] - target[0], r["y"] - target[1]) > 18.0 and sheet.distance(target) >= args.skip_pt and retried.get(key, 0) < 2:
                retried[key] = retried.get(key, 0) + 1    # it landed beside its aim: with this contact next door, the next guess is better
                todo.append(target)
        slid = [(f["xy"], f["slide"]) for f in first if f.get("slide")]
        if len(sheet) < 8:
            raise Unsafe(f"Only {len(sheet)} spots probed: too few for a map.")
        state["slide"] = Slide.fit([q[0] for q in slid], [q[1] for q in slid])
        print(f"\n{len(sheet)} spots probed ({bench.late} times the glass reported the stylus only at lift-off). Sideways skating "
              f"(measured at {len(slid)} spots) in the middle: {np.round(state['slide'].at(centre), 0)} pt per lowering. "
              f"Deviation from the surface model per joint: {np.round(sheet.scatter(), 2)} degrees", flush=True)
        state["crept"] = [still_there(bench, pagemap, reg, "_after_probing", "after the probing")]

        # ---- 3. the same spots once more, straight down: that is the map for taps
        # What was felt so far came down along the taught lowering, which is slanted: pressed on, the tip skates
        # 20 to 40 points, and the phone takes that for a drag (measured: 5 of 8 taps on the Back arrow). Straight
        # down is the lowering minus its sideways travel along the glass; from a standstill above the spot the
        # elbow does most of it, and a tap that way did not move on the glass at all (17 of 17). The swipe keeps
        # the slanted spots: it lands moving and drags on from there.
        state["taps"] = sheet
        for f in first:
            second.append({"xy": f["xy"], "pose": np.round(sheet.at(f["xy"]), 3).tolist(), "onset": f["onset"], "slide": f.get("slide")})
        plumb = len(slid) >= 2 and not args.no_plumb
        if not plumb:
            print("  The sideways skating is measured at too few spots: taps keep to the taught lowering.", flush=True)
        bench.max_misses = 8
        # Straight down from a pose that touches at one place when it comes down slanted lands somewhere else
        # (some 35 points on). So the stylus starts over the grid moved back by that much, and the landings
        # cover the page, the left and the upper rim included (the Back arrow sits there).
        lands = [np.zeros(2)]      # by how much, is learnt in the middle of the page first
        fine = [np.array([x, y]) for y in np.linspace(y0, y1, args.rows + 1) for x in np.linspace(x0, x1, args.columns + 1)]
        fine.sort(key=lambda t: float(np.hypot(*(t - centre))))
        fine = fine[:6] + sorted(fine[6:], key=lambda t: (round(t[1]), t[0]))
        for aim in (fine if plumb else []):
            target = aim - np.median(lands[-12:], axis=0)
            if sheet.distance(target) > args.reach_pt:
                continue
            guess = sheet.at(target)
            guess[swipe.GRIPPER] = grip
            n = normal(sheet, state["slide"], target, down)
            try:
                r = bench.probe(guess, start=-TAP_LIFT, limit=args.plumb_limit, speed=TAP_SPEED, direction=n)
                if r is None:
                    r = bench.probe(guess, start=-TAP_LIFT, limit=args.plumb_limit, speed=TAP_SPEED, direction=n)
            except Unsafe as e:
                if "outside the taught range" not in str(e):
                    raise
                r = None
            if r is None:
                print(f"  ({target[0]:3.0f}, {target[1]:3.0f}): nothing felt straight down", flush=True)
                continue
            pecks.append({"xy": [r["x"], r["y"]], "pose": r["pose"], "normal": np.round(n, 4).tolist(), "onset": r["onset"],
                          "lift": round(TAP_LIFT + r["onset"], 3), "over": np.round(target, 1).tolist()})
            lands.append(np.array([r["x"], r["y"]]) - target)
            print(f"  {len(pecks):3d}  straight down over ({target[0]:3.0f}, {target[1]:3.0f}) -> ({r['x']:5.1f}, {r['y']:5.1f}), "
                  f"glass at {r['onset']:+.2f}", flush=True)
        if plumb and len(pecks) < 12:
            raise Unsafe(f"Glass felt straight down at only {len(pecks)} spots: too few for a map.")
        if pecks:   # drop what the glass answered late: a pose that lies far beyond the sheet through all the others
            whole = Surface([{"xy": q["xy"], "pose": q["pose"]} for q in pecks])
            beyond = []
            for i, q in enumerate(pecks):
                rest = Surface()
                rest.xy, rest.pose = np.delete(whole.xy, i, axis=0), np.delete(whole.pose, i, axis=0)
                n = np.array(q["normal"])
                beyond.append(float((whole.pose[i] - rest.at(q["xy"]))[:5] @ n[:5] / (n[:5] @ n[:5])))
            dropped = sum(b > 0.3 for b in beyond)
            pecks[:] = [q for q, b in zip(pecks, beyond) if b <= 0.3]
            print(f"\n{len(pecks)} spots probed straight down" + (f" ({dropped} dropped: deeper than the surface through the others)." if dropped else ".")
                  + f" Scatter of the depth around this surface: {np.std(beyond):.2f} of the lowering.", flush=True)
            state["crept"].append(still_there(bench, pagemap, reg, "_after_plumb", "after the vertical probing"))
        tap_sheet = Surface([{"xy": q["xy"], "pose": q["pose"]} for q in pecks]) if pecks else sheet
        tap_dir = Surface([{"xy": q["xy"], "pose": q["normal"]} for q in pecks]) if pecks else None
        tap_lift = Surface([{"xy": q["xy"], "pose": [q["lift"]] + [0.0] * 5} for q in pecks]) if pecks else None   # a tap starts where
        #                                                                          the feeling for its spot started (TapMap.lift_at)

        # ---- 4. the check: taps at places that were never felt, the way the act will tap
        for k in range(args.check):
            target = rng.uniform([x0 + 5, y0 + 5], [x1 - 5, y1 - 5])
            if tap_sheet.distance(target) > args.reach_pt:
                continue
            touch = tap_sheet.at(target)
            touch[swipe.GRIPPER] = grip
            try:
                r = bench.tap_along(touch, down if tap_dir is None else tap_dir.at(target),
                                    lift=TAP_LIFT if tap_lift is None else float(np.clip(tap_lift.at(target)[0], 0.5, 2.0)),
                                    deep=args.firm, speed=TAP_SPEED, up_s=0.15)
            except Unsafe as e:
                if "outside the taught range" not in str(e):
                    raise
                continue
            checks.append({"aimed": np.round(target, 1).tolist(), "report": r})
            if r is None:
                print(f"  Check {k + 1}: tap on ({target[0]:.0f}, {target[1]:.0f}) not reported", flush=True)
                continue
            print(f"  Check {k + 1}: ({target[0]:3.0f}, {target[1]:3.0f}) -> ({r['x']:5.1f}, {r['y']:5.1f})  off by "
                  f"{np.hypot(r['x'] - target[0], r['y'] - target[1]) * MM_PER_PT:4.2f} mm, contact at {r['onset']:+.2f}, "
                  f"wandered {r['moved_pt']:.1f} pt, held {r['held_s']:.2f} s", flush=True)
        state["crept"].append(still_there(bench, pagemap, reg, "_at_the_end", "at the end"))
        hits = [c for c in checks if c["report"]]
        if hits:
            miss = np.array([np.hypot(c["report"]["x"] - c["aimed"][0], c["report"]["y"] - c["aimed"][1]) for c in hits]) * MM_PER_PT
            slip = np.array([c["report"]["moved_pt"] for c in hits]) * MM_PER_PT
            clean = int(sum(c["report"]["moved_pt"] < DRAG_PT and c["report"]["held_s"] < LONG_S for c in hits))
            state["check"] = {"taps": len(checks), "reported": len(hits), "clean": clean, "miss_mm": round(float(miss.mean()), 2),
                              "worst_mm": round(float(miss.max()), 2), "slip_mm": round(float(slip.mean()), 2)}
            print(f"\nCheck: {len(hits)} of {len(checks)} taps reported, {clean} of them are taps to the iPhone (wandered less than {DRAG_PT:g} pt, "
                  f"shorter than {LONG_S:g} s). Off by {miss.mean():.2f} mm on average, at most {miss.max():.2f} mm. "
                  f"Slid {slip.mean():.2f} mm on average, at most {slip.max():.2f} mm.", flush=True)
        elif checks:
            state["check"] = {"taps": len(checks), "reported": 0}
            print(f"\nCheck: none of {len(checks)} taps reported.", flush=True)

    stopped = bench.run(body)
    where_it_lay = [{"phase": 0, "pagemap": state["pagemap"].dump()}] if state["pagemap"] is not None else []
    bench.results.extend(where_it_lay + [{"phase": 1, **f} for f in first] + [{"phase": 2, **f} for f in second]
                         + [{"phase": 3, **c} for c in checks] + [{"phase": 4, **q} for q in pecks])
    bench.save(stopped)
    if state.get("taps") is None:
        return stopped or "no map"
    # ---- the map, in the pixels of the photo: a spot of the table belongs to a pose, wherever the phone lies later
    pagemap, taps = state["pagemap"], state["taps"]
    samples = []
    for t in second:
        pixel = pagemap.to_pixel(t["xy"])[0]
        samples.append({"pixel": [round(float(pixel[0]), 1), round(float(pixel[1]), 1)], "cmd": t["pose"],
                        "normal": np.round(down, 4).tolist(), "page": t["xy"], "source": "bench"})
    tap_spots = []
    for q in pecks:
        pixel = pagemap.to_pixel(q["xy"])[0]
        tap_spots.append({"pixel": [round(float(pixel[0]), 1), round(float(pixel[1]), 1)], "cmd": q["pose"], "normal": q["normal"],
                          "lift": q["lift"], "page": q["xy"], "source": "bench"})
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    px_per_pt = float(np.hypot(*(pagemap.to_pixel(mid + [50, 0])[0] - pagemap.to_pixel(mid - [50, 0])[0]))) / 100.0
    display = look.find_display(state["photo"])
    corners = None
    if display is not None:
        corners = display.corners if reg is None else reg.to_reference(display.corners, state["photo_pose"])
    if args.add and old_map is not None and old_map.normals is not None:   # the phone lies elsewhere now: keep the spots measured before
        new_px = np.array([q["pixel"] for q in samples])
        kept = [q for q in bench.raw["samples"] if np.hypot(*(new_px - np.array(q["pixel"])).T).min() > 14.0]
        print(f"Plus {len(kept)} spots of the earlier map that lie elsewhere on the table.", flush=True)
        samples = kept + samples
    data = dict(bench.raw)
    data.update(version=2, calibrated=datetime.now().isoformat(timespec="seconds"), rotate=args.rotate,
                size=[state["photo"].shape[1], state["photo"].shape[0]], camera=state["camera"], samples=samples,
                photo_cmd=np.round(P["rest"], 2).tolist(), down=np.round(down, 2).tolist(), p_gain=bench.gesture["p_gain"],
                px_per_mm=round(px_per_pt / MM_PER_PT, 3), display=np.round(corners, 1).tolist() if corners is not None else None,
                firm=round(args.firm if not pecks else 0.2, 3), lift=TAP_LIFT, speed=TAP_SPEED, complete=stopped is None,
                check=state.get("check"), pecks=tap_spots, peck={"firm": round(args.firm, 3), "lift": TAP_LIFT, "speed": TAP_SPEED},
                skate=np.round(state["slide"].at(mid), 1).tolist(),
                skate_px=np.round(pagemap.to_pixel(mid + state["slide"].at(mid))[0] - pagemap.to_pixel(mid)[0], 1).tolist(),
                crept_mm=[round(c, 2) for c in state.get("crept", [])],
                page={"geometry": bench.link.geometry(), **pagemap.dump()})
    path = tap_map.save_raw(args.name, data)
    print(f"Tap map saved: {rel(path)} ({len(samples)} spots for the swipe, {len(tap_spots)} probed straight down for taps)", flush=True)
    return stopped


def load_page_map(bench):
    """The tap map from the bench and where the page was in the photo when it was measured."""
    import pattern

    m = tap_map.TapMap.load(bench.args.name, bench.gesture)
    page = m.data.get("page")
    if m.normals is None or not page:
        raise SystemExit("The tap map does not come from the bench. First: ./venv_so101/bin/python tools/bench.py glass")
    g, now = page["geometry"], bench.link.geometry()
    if (g.get("w"), g.get("h")) != (now.get("w"), now.get("h")):
        raise SystemExit(f"The page is now {now.get('w')} x {now.get('h')} points large; when it was measured it was "
                         f"{g.get('w')} x {g.get('h')}. Measure again: ./venv_so101/bin/python tools/bench.py glass")
    return m, pattern.PageMap.load(page)


def hooked(touch, n, approach, bend: float):
    """The way down in two legs, as the pose for each depth: along `approach` (the taught lowering: every joint
    travels far and is under way) until `bend` above the touch, then along `n` without a halt.

    A lowering that is straight down asks each joint for some two degrees. From a standstill the shoulder does
    not answer a command that small (its dead band is two to three degrees wide); under way, it follows.
    """
    touch, n, approach = (np.asarray(v, dtype=float) for v in (touch, n, approach))
    return lambda d: touch + d * n if d >= -bend else touch - bend * n + (d + bend) * approach


def lean(args):
    """How upright can a tap come down? For several shares of the sideways travel taken out of the last leg of the
    lowering: is the glass still found, and does a tap then hold its place?"""
    bench = Bench(args)
    m, pagemap = load_page_map(bench)
    down = bench.P["down"]
    g = bench.link.geometry()
    spots = [np.array([fx * g["w"], fy * g["h"]]) for fx, fy in ((0.07, 0.04), (0.5, 0.28), (0.25, 0.6), (0.78, 0.55), (0.5, 0.88), (0.85, 0.15))]

    def body():
        bench.link.show("blank")
        bench.max_misses = 10 ** 6
        for share in args.shares:
            found, onsets, hits, clean, total, wander, held, spread = 0, [], 0, 0, 0, [], [], []
            for xy in spots:
                pixel = pagemap.to_pixel(xy)[0]
                if not m.covers(pixel):
                    continue
                touch, n = m.pose(pixel), m.lean(pixel, share)
                try:
                    r = bench.probe(touch, start=-TAP_LIFT, limit=args.limit, speed=TAP_SPEED, path=hooked(touch, n, down, args.bend))
                except Unsafe as e:
                    if "outside the taught range" not in str(e):
                        raise
                    r = None
                bench.results.append({"share": share, "xy": np.round(xy, 1).tolist(), "n": np.round(n, 3).tolist(), "probe": r})
                if r is None:
                    print(f"  Share {share:g} at ({xy[0]:3.0f}, {xy[1]:3.0f}): no glass felt", flush=True)
                    continue
                found += 1
                onsets.append(r["onset"])
                line = f"  Share {share:g} at ({xy[0]:3.0f}, {xy[1]:3.0f}): glass at {r['onset']:+.2f} -> ({r['x']:5.1f}, {r['y']:5.1f}); taps:"
                landed = []
                for _ in range(args.repeat):
                    t = bench.tap_along(np.array(r["pose"]), n, lift=TAP_LIFT, deep=args.firm, speed=TAP_SPEED, hold_s=args.rest_s,
                                        up_s=args.up_s, approach=down, bend=args.bend)
                    bench.results.append({"share": share, "xy": np.round(xy, 1).tolist(), "tap": t})
                    total += 1
                    if t is None:
                        line += "  (not reported)"
                        continue
                    hits += 1
                    clean += t["moved_pt"] < DRAG_PT and t["held_s"] < LONG_S
                    wander.append(t["moved_pt"])
                    held.append(t["held_s"])
                    landed.append([t["x"], t["y"]])
                    line += f"  {t['moved_pt']:4.1f} pt in {t['held_s']:.2f} s (contact {t['onset']:+.2f})"
                if len(landed) >= 2:
                    spread.append(float(np.hypot(*(np.array(landed) - np.mean(landed, axis=0)).T).max()) * MM_PER_PT)
                print(line, flush=True)
            print(f"Share {share:g}: glass felt at {found} of {len(spots)} spots"
                  + (f" (depth {np.mean(onsets):+.2f} ± {np.std(onsets):.2f})" if onsets else "")
                  + f"; {hits} of {total} taps reported, {clean} of them real taps"
                  + (f"; wandered {np.mean(wander):.1f} pt on average, at most {np.max(wander):.1f}; held {np.mean(held):.2f} s" if wander else "")
                  + (f"; the place scatters by up to {np.max(spread):.1f} mm" if spread else "") + "\n", flush=True)

    return bench.run(body)


def taps(args):
    """Taps through the map, as the act taps: does the phone report them, where do they land, are they taps or drags?"""
    bench = Bench(args)
    m, pagemap = load_page_map(bench)
    x0, y0, x1, y1 = safe_area(bench.link.geometry())
    rng = np.random.default_rng(args.seed)
    m = m.taps
    firm = m.firm if args.firm is None else args.firm
    # as the act taps: what the map says (bench.py tune may have set rest and lift), else what scroll.py does by itself
    rest_s = args.rest_s if args.rest_s is not None else tap_map.SHORT_S if m.rest_s is None else m.rest_s
    up_s = args.up_s if args.up_s is not None else 0.15 if m.up_s is None else m.up_s
    got = []

    def body():
        bench.link.show("blank")
        bench.max_misses = 10 ** 6       # counting them is the point
        for k in range(args.count):
            target = np.array(args.at, dtype=float) if args.at else rng.uniform([x0 + 5, y0 + 5], [x1 - 5, y1 - 5])
            pixel = pagemap.to_pixel(target)[0]
            if not m.covers(pixel):
                continue
            r = bench.tap_along(m.pose(pixel), m.normal(pixel), lift=m.lift_at(pixel), deep=firm, speed=args.speed or m.speed or TAP_SPEED,
                                hold_s=rest_s, up_s=up_s, bounce_pt=40.0)
            got.append({"aimed": np.round(target, 1).tolist(), "report": r})
            bench.results.append(got[-1])
            if r is None:
                print(f"  {k + 1:2d}: ({target[0]:3.0f}, {target[1]:3.0f}) not reported", flush=True)
                continue
            print(f"  {k + 1:2d}: ({target[0]:3.0f}, {target[1]:3.0f}) -> ({r['x']:5.1f}, {r['y']:5.1f})  off by "
                  f"{np.hypot(r['x'] - target[0], r['y'] - target[1]) * MM_PER_PT:4.2f} mm, contact at {r['onset']:+.2f}, "
                  f"wandered {r['moved_pt']:4.1f} pt, held {r['held_s']:.2f} s" + (f", {r['touches']} touches" if r["touches"] > 1 else ""),
                  flush=True)

    stopped = bench.run(body)
    hits = [g["report"] for g in got if g["report"]]
    if got:
        clean = [r for r in hits if r["moved_pt"] < DRAG_PT and r["held_s"] < LONG_S and r["touches"] == 1]
        miss = [np.hypot(g["report"]["x"] - g["aimed"][0], g["report"]["y"] - g["aimed"][1]) * MM_PER_PT for g in got if g["report"]]
        print(f"\nDepth {firm:+.2f}, rest {rest_s:g} s, lift-off {up_s:g} s: {len(hits)} of {len(got)} reported, {len(clean)} of them "
              f"are a single tap to the iPhone (wandered less than {DRAG_PT:g} pt, shorter than {LONG_S:g} s, one touch; "
              f"{sum(r['touches'] > 1 for r in hits)} were seen as several touches)."
              + (f" Off by {np.mean(miss):.2f} mm on average, at most {np.max(miss):.2f} mm; held on average "
                 f"{np.mean([r['held_s'] for r in hits]):.2f} s." if hits else ""), flush=True)
    return stopped


TUNE_LIMITS = {"firm": (0.05, 0.40), "speed": (0.7, 2.4), "rest_s": (0.0, 0.12), "up_s": (0.08, 0.30)}
CLEAN_PT, CLEAN_S = 6.0, (0.02, 0.30)    # a clean tap: one touch, this little travel, this short (a longer one turns into a long press)


def tune(args):
    """The tap tunes itself: variants of how deep, how fast, how long at the bottom and how fast up again are tried
    on the blank page, and the page grades every tap (one touch? short? in its place? how far off?). The better
    variants are kept and varied again. At the end the best one is compared tap by tap with the one the map had.
    No human in the loop: this is the outer loop of what a learned tap would need, with the page as the reward."""
    bench = Bench(args)
    m, pagemap = load_page_map(bench)
    t = m.taps
    x0, y0, x1, y1 = safe_area(bench.link.geometry())
    rng = np.random.default_rng(args.seed)
    start = {"firm": t.firm, "speed": t.speed or TAP_SPEED, "rest_s": tap_map.SHORT_S if t.rest_s is None else t.rest_s,
             "up_s": 0.15 if t.up_s is None else t.up_s}
    table = []

    def grade(r, target) -> float:
        if r is None:
            return 0.0
        clean = r["touches"] == 1 and r["moved_pt"] < CLEAN_PT and CLEAN_S[0] <= r["held_s"] <= CLEAN_S[1]
        off = float(np.hypot(r["x"] - target[0], r["y"] - target[1])) * MM_PER_PT
        return (1.0 if clean else 0.3 if r["touches"] == 1 and r["moved_pt"] < DRAG_PT else 0.0) - min(0.3, 0.1 * off)

    def one(v) -> dict:
        target = rng.uniform([x0 + 5, y0 + 5], [x1 - 5, y1 - 5])
        pixel = pagemap.to_pixel(target)[0]
        if not t.covers(pixel):
            return one(v)
        r = bench.tap_along(t.pose(pixel), t.normal(pixel), lift=t.lift_at(pixel), deep=v["firm"], speed=v["speed"],
                            hold_s=v["rest_s"], up_s=v["up_s"], bounce_pt=40.0)
        row = {"variant": dict(v), "aimed": np.round(target, 1).tolist(), "report": r, "grade": round(grade(r, target), 3)}
        bench.results.append(row)
        return row

    def summary(v, rows) -> dict:
        hits = [q["report"] for q in rows if q["report"]]
        clean = [r for r in hits if r["touches"] == 1 and r["moved_pt"] < CLEAN_PT and CLEAN_S[0] <= r["held_s"] <= CLEAN_S[1]]
        off = [float(np.hypot(q["report"]["x"] - q["aimed"][0], q["report"]["y"] - q["aimed"][1])) * MM_PER_PT for q in rows if q["report"]]
        return {**v, "taps": len(rows), "score": round(float(np.mean([q["grade"] for q in rows])), 3), "clean": len(clean),
                "twice": sum(r["touches"] > 1 for r in hits), "missed": len(rows) - len(hits),
                "long": sum(r["held_s"] > CLEAN_S[1] for r in hits), "off_mm": round(float(np.mean(off)), 2) if off else None,
                "held_s": round(float(np.mean([r["held_s"] for r in hits])), 3) if hits else None}

    def say(line: dict, label: str = ""):
        print(f"  {label}depth {line['firm']:.2f}, {line['speed']:.2f}/s, rest {line['rest_s']:.3f} s, up in {line['up_s']:.2f} s: "
              f"grade {line['score']:.2f}, clean {line['clean']}/{line['taps']}, twice {line['twice']}, long {line['long']}, "
              f"not reported {line['missed']}" + (f", off by {line['off_mm']:.2f} mm, held {line['held_s']:.2f} s"
                                                   if line["off_mm"] is not None else ""), flush=True)

    def vary(v, scale: float) -> dict:
        new = {}
        for key, (low, high) in TUNE_LIMITS.items():
            step = rng.normal(0.0, scale) * (high - low)
            new[key] = round(float(np.clip(v[key] + step, low, high)), 3)
        return new

    def body():
        bench.link.show("blank")
        time.sleep(0.8)
        bench.max_misses = 10 ** 6      # a variant that does not reach the glass is a finding, not a fault
        pool = [dict(start)] + [{k: round(float(rng.uniform(*TUNE_LIMITS[k])), 3) for k in TUNE_LIMITS} for _ in range(args.pool - 1)]
        for r in range(args.rounds):
            n = args.taps * (r + 1)
            print(f"\nRound {r + 1}: {len(pool)} variants, {n} taps each", flush=True)
            lines = []
            for v in pool:
                lines.append(summary(v, [one(v) for _ in range(n)]))
                say(lines[-1])
                bench.health()
            lines.sort(key=lambda q: -q["score"])
            table.append(lines)
            keep = [{k: q[k] for k in TUNE_LIMITS} for q in lines[:max(2, len(lines) // 3)]]
            pool = keep + [vary(k, 0.18 / (r + 1)) for k in keep]
        best = {k: table[-1][0][k] for k in TUNE_LIMITS}
        print(f"\nComparison tap by tap, {args.final} each: the best variant against the present one", flush=True)
        rows = {"new": [], "present": []}
        for _ in range(args.final):
            rows["new"].append(one(best))
            rows["present"].append(one(start))
        final = {name: summary(v, rows[name]) for name, v in (("new", best), ("present", start))}
        say(final["new"], "new:     ")
        say(final["present"], "present: ")
        better = final["new"]["score"] >= final["present"]["score"] + args.margin and final["new"]["clean"] > final["present"]["clean"]
        (bench.out / "tune.json").write_text(json.dumps({"rounds": table, "final": final, "better": bool(better)}, indent=1, ensure_ascii=False))
        if better and args.apply:
            raw = tap_map.load_raw(args.name)
            keep_path = tap_map.map_path(args.name).with_suffix(f".before_tune_{datetime.now():%H%M}.json")
            keep_path.write_text(json.dumps(raw, indent=1, ensure_ascii=False))
            raw["peck"] = {**raw.get("peck", {}), **best, "tuned": datetime.now().isoformat(timespec="seconds")}
            tap_map.save_raw(args.name, raw)
            print(f"Taken into the map (the earlier one is kept as {rel(keep_path)}).", flush=True)
        else:
            print("The new variant is " + ("clearly better, but it was not taken over (--apply is missing)." if better
                                           else "not clearly better: the map stays as it is."), flush=True)

    return bench.run(body)


# ----------------------------------------------------------------------------- the feed: swipes
def feed_layout(link, settle_s: float = 0.25, timeout: float = 4.0) -> dict:
    """What the feed shows, once it has stopped moving."""
    t_end = time.time() + timeout
    lay = {}
    while time.time() < t_end:
        lay = link.layout()
        if lay and not lay.get("moving") and time.time() - lay.get("got", 0) > settle_s:
            return lay
        time.sleep(0.1)
    return lay


def home(bench, m, pagemap, tries: int = 3) -> bool:
    """Bring the copy of the feed back to its timeline, tapping what the page says closes the screen on top."""
    for _ in range(tries):
        lay = feed_layout(bench.link)
        if lay.get("screen") == "home":
            return True
        box = lay.get("back") or lay.get("cancel")
        if box is None:
            return False
        xy = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        pixel = pagemap.to_pixel(xy)[0]
        if not m.taps.covers(pixel):
            return False
        t = m.taps
        bench.tap_along(t.pose(pixel), t.normal(pixel), lift=t.lift_at(pixel), deep=t.firm, speed=t.speed or TAP_SPEED,
                        hold_s=tap_map.SHORT_S if t.rest_s is None else t.rest_s, up_s=0.15 if t.up_s is None else t.up_s, bounce_pt=40.0)
        time.sleep(0.5)
    return feed_layout(bench.link).get("screen") == "home"


def measure_stroke(events: list[dict]) -> dict:
    """What one swipe did, from the page's reports: how far it scrolled under the stylus, and how far after it had left."""
    touch = [e for e in events if e.get("k") in ("down", "move", "up", "cancel")]
    scroll = [e for e in events if e.get("k") == "scroll" and e.get("on") == "home"]
    acts = [e for e in events if e.get("k") == "act"]
    out = {"touched": bool(touch), "opened": [e["what"] for e in acts if e.get("what") in ("detail", "viewer", "sheet", "composer")],
           "strokes": sum(e["k"] == "down" for e in touch)}
    if not touch:
        return out
    down = next((e for e in touch if e["k"] == "down"), touch[0])
    ups = [e for e in touch if e["k"] in ("up", "cancel")]
    up = ups[-1] if ups else touch[-1]
    path = [e for e in touch if down["t"] <= e["t"] <= up["t"]]
    out.update(finger_pt=round(down["y"] - up["y"], 1), sideways_pt=round(up["x"] - down["x"], 1), contact_s=round(up["t"] - down["t"], 3))
    # how the touch sets out: the app decides within the first points whether this is a scroll or a sideways swipe
    gone = next((e for e in path if np.hypot(e["x"] - down["x"], e["y"] - down["y"]) >= 10.0), None)
    if gone is not None:
        out["sets_out"] = [round(gone["x"] - down["x"], 1), round(gone["y"] - down["y"], 1)]
        out["side"] = bool(abs(gone["x"] - down["x"]) > abs(gone["y"] - down["y"]))
    last = [e for e in path if e["t"] >= up["t"] - 0.12]
    if len(last) >= 2 and last[-1]["t"] > last[0]["t"]:
        out["leaving_pt_s"] = round((last[0]["y"] - last[-1]["y"]) / (last[-1]["t"] - last[0]["t"]), 1)   # > 0: still moving up the screen
    first = [e for e in path if e["t"] <= down["t"] + 0.08]
    if len(first) >= 2 and first[-1]["t"] > first[0]["t"]:
        out["landing_pt_s"] = round((first[0]["y"] - first[-1]["y"]) / (first[-1]["t"] - first[0]["t"]), 1)
    if scroll:
        y_start = scroll[0]["y"]
        under = [e for e in scroll if e["t"] <= up["t"] + 0.02]
        y_up = under[-1]["y"] if under else y_start
        out.update(dragged_pt=round(y_up - y_start, 1), coasted_pt=round(scroll[-1]["y"] - y_up, 1),
                   coast_s=round(max(0.0, scroll[-1]["t"] - up["t"]), 2))
    else:
        out.update(dragged_pt=0.0, coasted_pt=0.0, coast_s=0.0)
    return out


def stroke_args(args, **change):
    """The options scroll.drive_stroke reads, from this command's options with some changed."""
    base = dict(swipe_press=args.swipe_press, drag_s=args.drag_s, down_at=args.down_at, hold_s=args.hold_s, back_off=args.back_off,
                up_s=args.up_s, approach_s=args.approach_s, sway=args.sway)
    base.update(change)
    return argparse.Namespace(**base)


def swipes(args):
    """The swipe in several variants on the copy of the feed: scrolled how far, coasted how far, opened a post?"""
    import scroll

    bench = Bench(args)
    m, pagemap = load_page_map(bench)
    geometry = bench.link.geometry()
    w, h = geometry["w"], geometry["h"]
    start, end = pagemap.to_pixel([w / 2, args.swipe_from * h])[0], pagemap.to_pixel([w / 2, args.swipe_to * h])[0]
    if not (m.covers(start) and m.covers(end)):
        raise SystemExit("The swipe would lie outside the measured area.")
    variants = [dict()]
    if not args.single:
        variants += [dict(sway=v) for v in (0.5, 1.0, 1.4)] + [dict(swipe_press=v) for v in (0.15, 0.22, 0.4)] \
                    + [dict(hold_s=v) for v in (0.1, 0.6)] + [dict(drag_s=v) for v in (0.7, 1.5)] + [dict(down_at=v) for v in (0.12, 0.35)]
    table = []

    def body():
        bench.link.show("feed", seed=args.seed)
        time.sleep(1.0)
        for change in variants:
            a = stroke_args(args, **change)
            rows = []
            for k in range(args.repeat):
                if not home(bench, m, pagemap):
                    raise Unsafe("The copy of the feed cannot be brought back to the timeline.")
                bench.page_in_front()
                after = bench.link.last()
                scroll.drive_stroke(bench.arm, bench.P, m, a, start, end)
                time.sleep(args.coast_s)             # let the feed come to rest
                r = measure_stroke(bench.link.events(after))
                rows.append(r)
                bench.results.append({"variant": change, "try": k, **r})
                if not r["touched"]:
                    bench.misses += 1
                    if bench.misses >= MAX_MISSES:
                        raise Unsafe(f"The page has not felt {bench.misses} swipes in a row.")
                else:
                    bench.misses = 0
            felt = [r for r in rows if r["touched"]]
            line = {"variant": change or {"as set": True}, "felt": len(felt), "of": len(rows),
                    "opened": sum(bool(r["opened"]) for r in rows), "side": sum(bool(r.get("side")) for r in rows)}
            if felt:
                dragged, coasted = np.array([r["dragged_pt"] for r in felt]), np.array([r["coasted_pt"] for r in felt])
                line.update(dragged=round(float(dragged.mean()), 0), spread=round(float(dragged.std()), 0), coasted=round(float(np.abs(coasted).mean()), 0),
                            coast_max=round(float(np.abs(coasted).max()), 0),
                            leaving=round(float(np.mean([abs(r.get("leaving_pt_s", 0.0)) for r in felt])), 0))
            table.append(line)
            print("  " + (", ".join(f"{k} {v:g}" for k, v in change.items()) or "as set").ljust(18) + (
                f"  felt {line['felt']}/{line['of']}, dragged {line.get('dragged', 0):.0f} ± {line.get('spread', 0):.0f} pt, "
                f"coasted {line.get('coasted', 0):.0f} pt (at most {line.get('coast_max', 0):.0f}), "
                f"at lift-off {line.get('leaving', 0):.0f} pt/s, opened {line['opened']}, began sideways {line['side']}"
                + (f" (first 10 pt on average {np.round(np.mean([r['sets_out'] for r in felt if r.get('sets_out')], axis=0), 0)})"
                   if any(r.get("sets_out") for r in felt) else "")), flush=True)
        home(bench, m, pagemap)

    stopped = bench.run(body)
    good = [t for t in table if t["felt"] == t["of"] and not t["opened"] and not t["side"] and "coasted" in t]
    if good:
        best = min(good, key=lambda t: (t["coasted"] + 2 * t["spread"]))
        print(f"\nCalmest: {best['variant']}  (coasts {best['coasted']:.0f} pt, drags {best['dragged']:.0f} ± {best['spread']:.0f} pt)", flush=True)
        (bench.out / "best.json").write_text(json.dumps(best, indent=1, ensure_ascii=False))
    return stopped


def stroke_shape(events: list[dict], tag_at=None) -> dict:
    """Where one stroke began, how high up the page it got and where it left the glass, and the touches beside it.

    `back_pt`: how far the stylus came back down the page between its highest point and leaving the glass."""
    touches, cur = [], None
    for e in events:
        k = e.get("k")
        if k == "down":
            cur = [e]
            touches.append(cur)
        elif k in ("move", "up", "cancel") and cur is not None:
            cur.append(e)
            if k != "move":
                cur = None
    if not touches:
        return {}

    def travel(t):
        return max(float(np.hypot(e["x"] - t[0]["x"], e["y"] - t[0]["y"])) for e in t)

    main = max(touches, key=travel)
    top, end = min(main, key=lambda e: e["y"]), main[-1]
    out = {"start": [round(main[0]["x"]), round(main[0]["y"])], "top": [round(top["x"]), round(top["y"])],
           "end": [round(end["x"]), round(end["y"])], "back_pt": round(end["y"] - top["y"], 1),
           "back_side_pt": round(end["x"] - top["x"], 1), "back_s": round(end["t"] - top["t"], 2), "touches": len(touches),
           "others": [[round(t[-1]["t"] - t[0]["t"], 3), round(travel(t), 1), "before" if t[0]["t"] < main[0]["t"] else "after"]
                      for t in touches if t is not main]}
    if tag_at is not None:
        out["top_in"], out["end_in"] = tag_at(top["t"]), tag_at(end["t"])
    return out


def floor_y(m, pagemap) -> float | None:
    """The height on the page (points from its top) above which a touch may begin: `bottom_mm` of the phone above the
    lower edge of the display, as the photo showed display and page when the map was measured. None if the map
    knows no display outline.

    A stroke that begins at the very bottom of the display is the system's home gesture: it closes the app. In the
    browser the page ends well above that edge (the browser's own bar lies in between), so on the page this line
    is often only a little above its lower rim."""
    corners = m.data.get("display")
    if not corners:
        return None
    corners = np.array(corners, dtype=float)                 # top-left first, clockwise
    edge = pagemap._h(pagemap.Hinv, (corners[2] + corners[3]) / 2)[0]   # beyond the dots: by the plain homography
    return float(edge[1]) - float(rig.phone()["bottom_mm"]) / MM_PER_PT


def line_start(felt: list, floor: float, margin_pt: float) -> dict:
    """Where the long swipe may set out, from the places felt on the taught stroke: the share of the stroke (0 = the
    taught start, negative = before it) at which the stylus is still `margin_pt` above the floor."""
    s, y = np.array([q["s"] for q in felt], dtype=float), np.array([q["y"] for q in felt], dtype=float)
    slope, y0 = np.polyfit(s, y, 1)                          # page height along the stroke: y0 at the taught start
    if slope > -50.0:
        raise Unsafe("The taught swipe does not run up the page (from the lower third of the display to the upper).")
    start = float(np.clip((floor - margin_pt - y0) / slope, -MAX_REACH, 0.0))
    return {"floor_y": round(float(floor), 1), "start": round(start, 3), "y0": round(float(y0), 1), "pt_per_stroke": round(float(-slope), 1)}


def line(args):
    """Feel for the glass along the taught stroke, and before its start: how much of the lowering does it take there?

    Writes gestures/NAME.line.json: for each share of the stroke the press at which the page first felt the stylus,
    and where on the page that was. A swipe that is to land moving, low on the display, is laid out from this
    (swipe.long_profile, swipe.press_profile).

    --auto: the taught stroke first, then before its start, but only as far down as a touch may begin on this
    phone (floor_y): from where the taught places landed, the place where the long swipe may set out is worked out,
    and the glass is felt between there and the taught start."""
    bench = Bench(args)
    P0, _, stroke = swipe.build_path(bench.gesture, 1.0, 1.0, False, offset=args.offset)
    hover, down = P0["hover_a"], P0["down"]
    felt, auto = [], {}
    floor = None
    auto_places = getattr(args, "auto", False)
    if auto_places:
        floor = floor_y(*load_page_map(bench))
        if floor is None:
            raise SystemExit("The tap map holds no outline of the display: measure it again (bench.py glass) with the whole "
                             "display in the camera's picture.")
        places = [1.0, 0.75, 0.5, 0.25, 0.0]
    else:
        places = list(args.at)

    def feel(s: float):
        r = bench.probe(hover + s * stroke, start=args.start, limit=args.limit, speed=args.speed)
        if r is None:
            print(f"  {s:+.2f}: no glass felt up to press {args.limit:g}", flush=True)
            bench.results.append({"s": s, "felt": False})
            return
        felt.append({"s": s, "press": r["onset"], "x": round(r["x"], 1), "y": round(r["y"], 1), "held_s": r["held_s"],
                     "moved_pt": r["moved_pt"]})
        bench.results.append({"s": s, "felt": True, **r})
        print(f"  {s:+.2f}: glass at press {r['onset']:.2f}, page ({r['x']:.0f}, {r['y']:.0f}), held {r['held_s']:.2f} s, "
              f"wandered {r['moved_pt']:.0f} pt", flush=True)

    def body():
        bench.link.show("blank", dark=True)
        time.sleep(0.8)
        for s in places:
            feel(s)
        if not auto_places:
            return
        if len(felt) < 3:
            raise Unsafe(f"The glass was felt at only {len(felt)} places of the taught swipe: too few to go on from.")
        auto.update(line_start(felt, floor, FLOOR_MARGIN_MM / MM_PER_PT))
        low = [q for q in felt if q["y"] > floor]
        if low:
            raise Unsafe(f"The taught swipe itself touches at page height {low[0]['y']:.0f}, below the height from which a touch "
                         f"may begin ({floor:.0f}): teach hover, start and end again, further up the display.")
        print(f"  A touch may begin above page height {floor:.0f}. The long swipe may set out {-auto['start']:.2f} of the taught "
              f"stroke before its start (the stroke covers {auto['pt_per_stroke']:.0f} points).", flush=True)
        for s in sorted({round(auto["start"] + d, 3) for d in (0.09, 0.15, 0.21, 0.27)}, reverse=True):
            if s < -0.02:
                feel(s)

    stopped = bench.run(body)
    if len(felt) >= 3 and not args.no_save:
        path = swipe.line_path(args.name)
        keep = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**{k: keep[k] for k in ("long", "earlier") if k in keep},
                                    "gesture": args.name, "taught": bench.gesture["taught"],
                                    "measured": datetime.now().isoformat(timespec="seconds"), "speed": args.speed,
                                    "offset": list(args.offset) if args.offset else None,
                                    "geometry": bench.link.geometry(), **({"auto": auto} if auto else {}), "felt": felt},
                                   indent=1, ensure_ascii=False))
        print(f"Saved: {rel(path)}", flush=True)
    return stopped


def long_faults(rows: list[dict], floor: float | None) -> list[str]:
    """Why these swipes (bench.py classic, one variant) are not yet a long swipe to keep; none if they are."""
    felt = [r for r in rows if r.get("start")]
    faults = []
    if len(rows) < 3 or len(felt) < len(rows):
        faults.append(f"the page felt {len(felt)} of {len(rows)} swipes (every one of at least three must be felt)")
    if any(r["touches"] != 1 for r in felt):
        faults.append(f"{sum(r['touches'] != 1 for r in felt)} swipes were seen as several touches")
    if any(r["opened"] for r in rows):
        faults.append(f"{sum(bool(r['opened']) for r in rows)} swipes opened something")
    if any(r.get("side") for r in felt):
        faults.append(f"{sum(bool(r.get('side')) for r in felt)} swipes set out sideways (the taught lowering is slanted: see --plumb)")
    if floor is not None and any(r["start"][1] > floor for r in felt):
        faults.append(f"a swipe began at page height {max(r['start'][1] for r in felt)}, below the height from which a touch may "
                      f"begin ({floor:.0f})")
    if any(r["back_pt"] > LONG_BACK_PT for r in felt):
        faults.append(f"the stylus wiped back up to {max(r['back_pt'] for r in felt):.0f} points before it left the glass")
    if felt and float(np.mean([r["dragged_pt"] for r in felt])) < LONG_DRAG_PT:
        faults.append(f"the feed was dragged only {np.mean([r['dragged_pt'] for r in felt]):.0f} points")
    return faults


def store_long(name: str, a, offset, rows: list[dict]) -> Path:
    """Keep the swipe that was just measured as the long swipe of the gesture (the one before it stays under "earlier")."""
    path = swipe.line_path(name)
    data = json.loads(path.read_text()) if path.exists() else {"gesture": name}
    earlier = data.get("earlier")
    if data.get("long"):
        data["earlier"] = (earlier if isinstance(earlier, list) else [earlier] if earlier else []) + [data["long"]]
    felt = [r for r in rows if r.get("start")]
    data["long"] = {"profile": [[float(x), float(v)] for x, v in a.profile], "lift_back": a.lift_back,
                    "offset": [float(v) for v in offset] if offset is not None else None,
                    "plumb": [float(v) for v in a.plumb] if getattr(a, "plumb", None) is not None else None,
                    "plumb_from": float(getattr(a, "plumb_from", 0.0) or 0.0),
                    "stored": datetime.now().isoformat(timespec="seconds"),
                    "measured": {"swipes": len(felt), "start": np.round(np.mean([r["start"] for r in felt], axis=0), 0).tolist(),
                                 "dragged_pt": round(float(np.mean([r["dragged_pt"] for r in felt])), 0)}}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return path


def classic(args):
    """The taught swipe as scroll.py --classic drives it, on the copy of the feed: where it lands, how far it drags,
    whether it sets out sideways, and whether the stylus wipes back before it leaves the glass."""
    bench = Bench(args)
    m, pagemap = load_page_map(bench)
    names = {v: k for k, v in TAG.items()}
    base = dict(press=args.press, press_start=args.press_start, reach=args.reach, land_at=args.land_at, land_press=args.land_press,
                lift_back=args.lift_back, no_relax=args.no_relax, classic=True, arc=False,
                drag_s=args.drag_s, down_s=args.down_s, settle_s=args.settle_s, hold_s=args.hold_s, back_off=0.0,
                up_s=args.up_s, approach_s=args.approach_s)
    felt_line = None
    if args.land_from_line is not None:
        felt_line = json.loads(swipe.line_path(args.name).read_text())["felt"]
        base.update(land_at=None, land_from_line=args.land_from_line, over=args.over, clear=args.clear, ramp=args.ramp, lag=args.lag)
    base.update(plumb=args.plumb, plumb_from=args.plumb_from)
    if args.long:
        found = swipe.long_swipe(args.name)
        args.offset = found.get("offset") if args.offset is None else args.offset
        base.update(profile=[tuple(q) for q in found["profile"]], lift_back=found.get("lift_back"))
        if args.plumb is None:
            base.update(plumb=found.get("plumb"), plumb_from=found.get("plumb_from", 0.0))
    floor = floor_y(m, pagemap)
    if getattr(args, "auto_long", False):     # the long swipe laid over the line that bench.py line --auto felt
        path = swipe.line_path(args.name)
        felt_auto = json.loads(path.read_text()) if path.exists() else {}
        if not felt_auto.get("auto") or len(felt_auto.get("felt", [])) < 3:
            raise SystemExit(f"{rel(path)} does not say where the long swipe may set out. First: "
                             "./venv_so101/bin/python tools/bench.py line --auto")
        base.update(profile=swipe.long_profile([(q["s"], q["press"]) for q in felt_auto["felt"]], felt_auto["auto"]["start"]),
                    lift_back=0.1 if args.lift_back is None else args.lift_back)
        print("Press along the long swipe: " + ", ".join(f"{x:+.2f}: {v:.2f}" for x, v in base["profile"]), flush=True)
    if args.higher:
        base["profile"] = swipe.higher(base["profile"], args.higher)
    if args.profile:
        base.update(profile=swipe.parse_profile(args.profile))
        if args.higher:
            base["profile"] = swipe.higher(base["profile"], args.higher)
    store = getattr(args, "store_long", False)
    if store and (args.sweep or not base.get("profile")):
        raise SystemExit("--store-long keeps one swipe with a press profile (--auto-long, --profile or --long): no --sweep.")
    kept = {}
    variants = [dict()]
    if args.sweep:
        key = args.sweep[0].replace("-", "_")
        if key not in base:
            raise SystemExit(f"--sweep knows {', '.join(k for k in base if k not in ('classic', 'arc'))}.")
        variants = [{key: None if v in ("old", "none") else (v in ("1", "yes", "true") if key == "no_relax" else float(v))}
                    for v in args.sweep[1:]]
    table = []

    def tag_at(t: float) -> str:
        tags = bench.tag_near(t, before=0.03, after=0.03)
        return "/".join(sorted(names.get(v, str(v)) for v in tags))

    def body():
        bench.link.show("feed", seed=args.seed)
        time.sleep(1.0)
        for change in variants:
            a = argparse.Namespace(**{**base, **change})
            if getattr(a, "profile", None):
                a.reach, a.press_start, a.press = -a.profile[0][0], a.profile[0][1], a.profile[-1][1]
            if felt_line is not None:
                a.profile = swipe.press_profile([(q["s"], q["press"] - a.lag) for q in felt_line], a.land_from_line, a.reach,
                                                over=a.over, clear=a.clear, ramp=a.ramp)
                a.press_start, a.press = a.profile[0][1], a.profile[-1][1]
                print("  Press along the swipe: " + ", ".join(f"{x:+.2f}: {v:.2f}" for x, v in a.profile), flush=True)
            P = dict(bench.P)
            mine, _, _ = swipe.build_path(bench.gesture, a.press, 1.0, False, reach=a.reach, press_start=a.press_start,
                                          offset=args.offset)
            P.update({k: mine[k] for k in ("hover_a", "touch_a", "touch_b", "hover_b", "stroke")})
            for k in ("hover_a", "touch_a", "touch_b", "hover_b"):
                bench.inside(P[k])
            segs = swipe.cycle(P, a)
            rows = []
            for k in range(args.repeat):
                if not home(bench, m, pagemap):
                    raise Unsafe("The copy of the feed cannot be brought back to the timeline.")
                bench.page_in_front()
                after = bench.link.last()
                swipe.swipe_once(bench.arm, P, segs, a)
                time.sleep(args.coast_s)
                events = bench.link.events(after)
                r = {**measure_stroke(events), **stroke_shape(events, tag_at)}
                rows.append(r)
                bench.results.append({"variant": change, "try": k, **r})
                print(f"    {k + 1}: " + (f"from {r['start']} to {r['top']}, left the glass at {r['end']} "
                                          f"(back {r['back_pt']:.0f} pt, sideways {r['back_side_pt']:+.0f} pt, in {r.get('end_in', '?')}), "
                                          f"page dragged {r['dragged_pt']:.0f} pt, coasted {r['coasted_pt']:.0f} pt, "
                                          f"first 10 pt {r.get('sets_out')}, "
                                          f"touches {r['touches']}" + (f" {r['others']}" if r["others"] else "")
                                          + (", began sideways" if r.get("side") else "")
                                          + (f", opened {r['opened']}" if r["opened"] else "")
                                          if r.get("start") else "not felt"), flush=True)
                if not r["touched"]:
                    bench.misses += 1
                    if bench.misses >= MAX_MISSES:
                        raise Unsafe(f"The page has not felt {bench.misses} swipes in a row.")
                else:
                    bench.misses = 0
            kept.update(a=a, rows=rows)
            felt = [r for r in rows if r.get("start")]
            line = {"variant": change or {"as set": True}, "felt": len(felt), "of": len(rows),
                    "opened": sum(bool(r["opened"]) for r in rows), "side": sum(bool(r.get("side")) for r in rows)}
            if felt:
                mean = lambda key: np.round(np.mean([r[key] for r in felt], axis=0), 0).tolist()   # noqa: E731
                line.update(start=mean("start"), top=mean("top"), end=mean("end"), back=mean("back_pt"), dragged=mean("dragged_pt"),
                            coasted=mean("coasted_pt"), touches=float(np.mean([r["touches"] for r in felt])))
            table.append(line)
            print("  " + (", ".join(f"{k} {v}" for k, v in change.items()) or "as set").ljust(18) + (
                f"  felt {line['felt']}/{line['of']}, start {line.get('start')}, top {line.get('top')}, back {line.get('back')} pt, "
                f"page dragged {line.get('dragged')} pt, touches per swipe {line.get('touches', 0):.1f}, "
                f"opened {line['opened']}, began sideways {line['side']}"), flush=True)
        home(bench, m, pagemap)

    stopped = bench.run(body)
    (bench.out / "table.json").write_text(json.dumps(table, indent=1, ensure_ascii=False)) if bench.out.exists() else None
    if store and not stopped:
        faults = long_faults(kept.get("rows", []), floor)
        if faults:
            print("Not kept as the long swipe: " + "; ".join(faults) + ".", flush=True)
            return "the long swipe is not clean yet"
        path = store_long(args.name, kept["a"], args.offset, kept["rows"])
        print(f"Kept as the long swipe in {rel(path)}: scroll.py --long drives it from now on.", flush=True)
    return stopped


# ----------------------------------------------------------------------------- the feed: the whole act
def reading_from(lay: dict, photo: str) -> dict:
    """What a reader would say about this screen, from what the page knows about itself (the read_feed.py format)."""
    def entry(p, text, cut="none"):
        quote = p.get("quote") or {}
        return {"author": p["name"], "handle": p["handle"], "age": p.get("age", ""), "text": text,
                "quoted_author": quote.get("name", ""), "quoted_text": quote.get("text", ""),
                "media": {"image": "image", "video": "video", "card": "link", "ad": "image"}.get(p.get("media"), "none"),
                "ad": bool(p.get("ad")), "cut": cut, "interest": float(p.get("interest", 0.0)),
                "reason": "ad" if p.get("ad") else f"topic: {p.get('topic', '?')}"}

    base = {"photo": photo, "model": "bench (the page knows itself)", "seconds": 0.0}
    if lay.get("screen") != "home":
        p = lay.get("post")
        return {**base, "screen": "other", "posts": [entry(p, p["text"])] if p else []}
    top = float(lay.get("top", 0.0))     # what lies above it is hidden under the bar
    posts = []
    for p in lay.get("posts", []):
        heart = p["acts"].get("like")
        if p["box"][3] < top + 8 or p["box"][1] > lay["h"] - 30:
            continue                                  # only a sliver of it is in view
        cut = "top" if p["box"][1] < top - 6 else "bottom" if heart is None or heart[3] > lay["h"] - 2 else "none"
        posts.append(entry(p, p["shown"], cut))
    return {**base, "screen": "feed", "posts": posts}


def loop(args):
    """The whole act on the copy of the feed: scroll.py as it is, the page standing in for the cloud reader."""
    import look
    import scroll

    bench = Bench(args)
    m, pagemap = load_page_map(bench)
    look.binary()
    out = swipe.OUT_DIR / f"swipe_test_{datetime.now():%Y%m%d_%H%M%S}"
    sargs = scroll.build_parser().parse_args(
        ["--name", args.name, "--count", str(args.count), "--like", "--max-likes", "100000", "--yes", "--read-wait-s", "6",
         "--swipe-press", str(args.swipe_press), "--drag-s", str(args.drag_s), "--down-at", str(args.down_at),
         "--hold-s", str(args.hold_s), "--back-off", str(args.back_off), "--swipe-from", str(args.swipe_from),
         "--swipe-to", str(args.swipe_to), "--like-tries", str(args.like_tries), "--sway", str(args.sway)]
        + (["--no-expand"] if args.no_expand else []) + (["--long"] if getattr(args, "long", False) else []))
    run_P = scroll.prepare(sargs, bench.gesture)
    scroll.liked_file = lambda: out / "liked.json"      # these likes are not real: keep them out of the real record
    stop_reader = threading.Event()
    tally = {"done": 0, "lost": None}
    state = {}

    def reader():
        seen = set()
        while not stop_reader.is_set():
            for jpg in sorted(out.glob("[0-9][0-9][0-9].jpg")):
                if jpg.name in seen:
                    continue
                seen.add(jpg.name)
                lay = feed_layout(bench.link, settle_s=0.1, timeout=2.0)
                scroll.write_json(jpg.with_suffix(".json"), reading_from(lay, jpg.name))
            time.sleep(0.15)

    def body():
        bench.link.show("feed", seed=args.seed)
        time.sleep(1.0)
        out.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=reader, daemon=True).start()
        run = scroll.Run(sargs, bench.gesture, run_P, m, bench.camera(), bench.arm, out)
        state["run"], state["first"] = run, bench.link.last()
        run.save()
        try:
            view = run.see("before")
            for k in range(args.count + 1):
                bench.page_in_front()
                view = run.attend(view)
                if k == args.count:
                    break
                bench.arm.swipe = k + 1
                run.status("swipe", "Swiping on")
                run.swipe(view)
                tally["done"] = k + 1
                view = run.after_swipe(view, str(k + 1))
        except swipe.Lost:
            tally["lost"] = "Back did not lead to the feed"
        except scroll.Astray as e:
            tally["lost"] = str(e)
        if tally["lost"]:
            print(f"\n■ {tally['lost']}", flush=True)
        run.status("over", "Done")

    try:
        stopped = bench.run(body)
    finally:
        stop_reader.set()
    run = state.get("run")
    if run is None:
        return stopped
    # ---- the tally: what the arm meant to do against what the page says happened
    events = bench.link.events(state["first"])
    acts = [e for e in events if e.get("k") == "act"]
    liked = [e["post"] for e in acts if e.get("what") == "like"]
    unliked = [e["post"] for e in acts if e.get("what") == "unlike"]
    meant = [n for n in run.actions["likes"] if n["mode"] == "like"]
    taps_on = [e.get("on") for e in acts if e.get("what") == "tap"]
    opened = [e["what"] for e in acts if e.get("what") in ("detail", "viewer", "sheet", "composer")]
    sideways = sum(e.get("what") == "side" for e in acts)      # touches that set out sideways: the app would not have scrolled
    final = feed_layout(bench.link).get("screen")
    scrolls = [e["y"] for e in events if e.get("k") == "scroll" and e.get("on") == "home"]
    summary = {"swipes": tally["done"], "of": args.count, "photos": len(run.photos), "lost": tally["lost"], "stopped": stopped,
               "likes_meant": len(meant), "likes_confirmed_by_arm": sum(bool(n.get("confirmed")) for n in meant),
               "likes_on_page": len(liked), "unlikes_on_page": len(unliked), "taps": {k: taps_on.count(k) for k in sorted(set(map(str, taps_on)))},
               "show_more": [e["result"] for e in run.actions["expanded"]], "opened_on_page": opened,
               "returns": [r["result"] for r in run.actions["returns"]], "ends_in": final, "sideways": sideways,
               "scrolled_pt": round(scrolls[-1] - scrolls[0], 0) if scrolls else 0.0}
    scroll.write_json(out / "bench.json", summary)
    scroll.write_json(out / "summary.json", {"tool": "bench loop", "gesture": args.name, "swipes_done": tally["done"], "photo_pose": True,
                                             "lost": bool(tally["lost"]), "kinds": run.kinds, **summary})
    print(f"\n{tally['done']} of {args.count} swipes, {len(run.photos)} photos, scrolled {summary['scrolled_pt']:.0f} points"
          + (f"; {sideways} touches began sideways (the app would not have scrolled then)." if sideways else "."))
    print(f"Likes: {len(meant)} meant, {len(liked)} arrived on the page, {len(unliked)} taken back by accident, "
          f"{summary['likes_confirmed_by_arm']} confirmed by the arm at the pink heart.")
    print(f"«Show more»: {summary['show_more'] or 'none'}.  Pages opened: {opened or 'none'}.  Back: {summary['returns'] or 'never needed'}.")
    print(f"Taps hit: {summary['taps']}.  At the end the page shows: {final}.")
    print(f"Log: {rel(out)}/  (live_page.py --replay shows the run)", flush=True)
    return stopped or tally["lost"]


def night(args):
    """Everything in a row: the photo pose (if not measured yet), the map, the swipe, the whole act."""
    steps = [("Photo registration", register, lambda: args.again or registration(args.name) is None),
             ("Tap map", glass, lambda: True), ("Swipe", swipes, lambda: True), ("The whole act", loop, lambda: True)]
    for title, step, wanted in steps:
        if not wanted():
            print(f"\n=== {title}: already measured, skipped ===", flush=True)
            continue
        print(f"\n=== {title} ===", flush=True)
        args.command = step.__name__
        stopped = step(args)
        if stopped:
            print(f"\nThe series ends here: {stopped}", flush=True)
            return stopped
        time.sleep(2.0)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(s):
        s.add_argument("--name", default="swipe", help="Name of the gesture")
        s.add_argument("--port", type=int, default=phone.PORT)
        s.add_argument("--approach-s", type=float, default=0.7, help="Minimum duration of the paths through the air (s)")
        s.add_argument("--up-s", type=float, default=0.25, help="Duration of the lift-off (s)")
        s.add_argument("--photo-delay", type=float, default=0.3, help="Photo no earlier than this long after arriving in the photo pose (s)")
        s.add_argument("--rotate", type=int, default=rig.rotate(), choices=(0, 90, 180, 270),
                       help="Turn the photo clockwise so that the phone stands upright in it (default: camera_rotate of gestures/rig.json, else 90; bench.py upright finds it)")
        s.add_argument("--seed", type=int, default=1, help="Chance: check taps, content of the copy of the feed")
        s.add_argument("--envelope", type=float, default=ENVELOPE_DEG,
                       help=f"A joint may go this many degrees beyond everything that was taught (default {ENVELOPE_DEG:g}). If the iPhone "
                            "lies a little elsewhere than when the poses were taught, the default no longer reaches the edge of the display")

    def for_register(s):
        s.add_argument("--step", type=float, default=0.8, help="Photo registration: every joint is offset by this many degrees")

    def for_glass(s):
        s.add_argument("--columns", type=int, default=6)
        s.add_argument("--rows", type=int, default=10)
        s.add_argument("--reach-pt", type=float, default=75.0, help="A target may lie this far from the nearest measurement")
        s.add_argument("--skip-pt", type=float, default=22.0, help="Closer to a measurement than this, nothing is probed again")
        s.add_argument("--press", type=float, default=0.3, help="At every fourth spot the stylus presses this much deeper after the contact, to measure the skating")
        s.add_argument("--limit", type=float, default=0.25,
                       help="While probing, the stylus sinks at most this far below the expected surface (share of the lowering)")
        s.add_argument("--first-limit", type=float, default=0.05,
                       help="At the very first contact: at most this far beyond the taught pose (which already presses 0.3 deeper than the contact)")
        s.add_argument("--late", type=float, default=0.12,
                       help="A contact reported deeper than this below the expected surface is checked again")
        s.add_argument("--deep", type=float, default=0.3,
                       help="Depth of the taps while measuring, beyond the probed surface (0.3 = as firm as the taught points)")
        s.add_argument("--firm", type=float, default=0.2, help="A tap presses this much deeper than the first contact")
        s.add_argument("--plumb-limit", type=float, default=0.8,
                       help="While probing straight down, at most this far below the surface probed at a slant (share of the lowering)")
        s.add_argument("--no-plumb", action="store_true", help="No probing straight down: taps follow the taught lowering")
        s.add_argument("--check", type=int, default=20, help="Number of check taps at random spots")
        s.add_argument("--resume", metavar="FOLDER", help="Build on the probing of an earlier run (outputs/bench_...)")
        s.add_argument("--add", action="store_true",
                       help="Keep the earlier map and extend it by the place where the iPhone lies now")

    def for_stroke(s):
        s.add_argument("--swipe-from", type=float, default=0.72, help="Start of the swipe, share of the page's height from the top")
        s.add_argument("--swipe-to", type=float, default=0.30, help="End of the swipe")
        s.add_argument("--swipe-press", type=float, default=0.3,
                       help="This much deeper than the probed surface (share of the lowering). Measured: below 0.15 the "
                            "iPhone loses the stylus in mid-stroke, and it takes every flicker for a tap")
        s.add_argument("--drag-s", type=float, default=1.0, help="Duration of the swipe up to the standstill (s)")
        s.add_argument("--down-at", type=float, default=0.22, help="From this share of the time on the stylus is down")
        s.add_argument("--hold-s", type=float, default=0.3, help="Standstill before the lift-off (s)")
        s.add_argument("--back-off", type=float, default=0.0, help="Before lifting off, take back this many degrees")
        s.add_argument("--sway", type=float, default=0.0, help="Hold this strongly against the sideways skating at touch-down (0 to about 1.4)")

    def for_swipes(s):
        s.add_argument("--repeat", type=int, default=4, help="Swipes per variant")
        s.add_argument("--single", action="store_true", help="Only the form as set, no variants")
        s.add_argument("--coast-s", type=float, default=1.6, help="Wait this long after the swipe for the coasting (s)")

    def for_loop(s):
        s.add_argument("--count", type=int, default=30, help="Number of swipes in the whole act")
        s.add_argument("--no-expand", action="store_true", help="Do not tap «Show more»")
        s.add_argument("--like-tries", type=int, default=1, help="A heart is tapped at most this often if it is clearly not pink afterwards")
        s.add_argument("--long", action="store_true", help="Scroll with the measured long swipe, as scroll.py --long does")

    s = sub.add_parser("repeat", help="Probe for the glass at the same point again and again: scatter of place and depth")
    common(s)
    s.add_argument("--rings", type=int, nargs="+", default=[5], choices=range(1, 10), metavar="RING")
    s.add_argument("--repeat", type=int, default=5)
    s.add_argument("--speed", type=float, default=1.2, help="Speed of sinking, in lowerings per second")
    s.add_argument("--start", type=float, default=-1.0, help="The stylus sinks from this far above the taught pose (share of the lowering)")
    s.add_argument("--limit", type=float, default=0.05,
                   help="At most this far beyond the taught pose (the taught poses already press 0.3 deeper than the first contact)")
    s.set_defaults(func=repeat)

    s = sub.add_parser("photos", help="Come into the photo pose from different directions: how alike are the photos?")
    common(s)
    s.add_argument("--repeat", type=int, default=2)
    s.set_defaults(func=photos)

    s = sub.add_parser("where", help="Photo of the dot pattern: where does the page lie in the picture now?")
    common(s)
    s.add_argument("--store", action="store_true",
                   help="Note the place of the page anew in the map (after the iPhone was moved, without measuring the map again)")
    s.set_defaults(func=where)

    s = sub.add_parser("upright", help="Which way up is the photo? Finds --rotate and notes it in gestures/rig.json")
    common(s)
    s.set_defaults(func=upright)

    s = sub.add_parser("register", help="Measure how the photo shifts when a joint stands slightly off the photo pose")
    common(s)
    for_register(s)
    s.set_defaults(func=register)

    s = sub.add_parser("glass", help="Measure the tap map: page in the photo, map of the taps, the straight-down direction")
    common(s)
    for_glass(s)
    s.set_defaults(func=glass)

    s = sub.add_parser("taps", help="Taps through the map, the way the act makes them: reported? where? tap or drag?")
    common(s)
    s.add_argument("--count", type=int, default=20)
    s.add_argument("--firm", type=float, default=None, help="This much deeper than the first contact (default: as in the map)")
    s.add_argument("--rest-s", type=float, default=None, help="Rest at the lowest point (s; default: the way the act taps)")
    s.add_argument("--speed", type=float, default=None, help="Speed of sinking in lowerings per second (default: as in the map)")
    s.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), help="Always the same spot of the page (points) instead of random ones")
    s.set_defaults(func=taps, up_s=None)

    s = sub.add_parser("tune", help="The tap tunes itself: variants are driven, the page grades them, the better ones stay")
    common(s)
    s.add_argument("--pool", type=int, default=9, help="Variants in the first round")
    s.add_argument("--rounds", type=int, default=3, help="Rounds: the better variants stay and are varied")
    s.add_argument("--taps", type=int, default=5, help="Taps per variant in the first round (n times as many in round n)")
    s.add_argument("--final", type=int, default=25, help="Taps per side in the final comparison of new against present")
    s.add_argument("--margin", type=float, default=0.08, help="The new variant needs a grade this much better to count")
    s.add_argument("--apply", action="store_true", help="Write the better variant into the map (the old one is kept)")
    s.set_defaults(func=tune)

    s = sub.add_parser("lean", help="Experiment: how vertically can a tap arrive, and does it then keep its place?")
    common(s)
    s.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.7, 1.0], help="Shares of the sideways travel that are taken out")
    s.add_argument("--bend", type=float, default=0.3, help="From this far above the glass on the stylus drives the straightened direction")
    s.add_argument("--limit", type=float, default=0.5, help="While probing, at most this far below the map")
    s.add_argument("--firm", type=float, default=0.08)
    s.add_argument("--rest-s", type=float, default=tap_map.SHORT_S)
    s.add_argument("--repeat", type=int, default=3, help="Taps per spot")
    s.set_defaults(func=lean)

    s = sub.add_parser("swipes", help="Measure the swipe in variants on the copy of the feed")
    common(s)
    for_stroke(s)
    for_swipes(s)
    s.set_defaults(func=swipes)

    s = sub.add_parser("line", help="Feel for the glass along the taught swipe (for a swipe that lands low on the display)")
    common(s)
    s.add_argument("--at", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.26, 0.13, 0.0, -0.08, -0.14, -0.2, -0.23],
                   help="Places along the swipe (0 = the taught start, 1 = its end, negative = before the start)")
    s.add_argument("--start", type=float, default=0.05, help="From this press on the stylus sinks slowly")
    s.add_argument("--limit", type=float, default=1.0, help="At most up to this press")
    s.add_argument("--speed", type=float, default=0.5, help="Speed of sinking in lowerings per second")
    s.add_argument("--offset", type=float, nargs="+", default=None, metavar="DEGREES",
                   help="Feel along the whole line moved by these joint degrees (base, shoulder, elbow, wrist, roll)")
    s.add_argument("--no-save", action="store_true", help="Only measure, do not overwrite gestures/NAME.line.json")
    s.add_argument("--auto", action="store_true",
                   help="Instead of --at: the taught swipe, then before its start as far down as a touch may begin on this phone "
                        "(needs the tap map from bench.py glass). Notes where the long swipe may set out")
    s.set_defaults(func=line)

    s = sub.add_parser("classic", help="Measure the taught swipe (scroll.py --classic) on the copy of the feed")
    common(s)
    s.add_argument("--press", type=float, default=0.4, help="Press: 1 = as taught")
    s.add_argument("--reach", type=float, default=0.0, help="The swipe begins this much of its taught length earlier (lower on the display)")
    s.add_argument("--press-start", type=float, default=None, help="Press at the start of the swipe, if it differs from --press (which then holds at the end)")
    s.add_argument("--land-at", type=float, default=None,
                   help="Land while moving: at this place of the swipe (share of the taught length, 0 = the taught start, "
                        "negative = before it) --land-press holds")
    s.add_argument("--land-press", type=float, default=0.6, help="Press at the place --land-at")
    s.add_argument("--offset", type=float, nargs="+", default=None, metavar="DEGREES",
                   help="Move the whole swipe by these joint degrees (base, shoulder, elbow, wrist, roll)")
    s.add_argument("--long", action="store_true", help="Drive the measured long swipe, as scroll.py --long does")
    s.add_argument("--auto-long", action="store_true",
                   help="Lay the long swipe over the line felt by bench.py line --auto: fly in from where a touch may begin, "
                        "land moving, in the shape that worked on the arm (swipe.long_profile)")
    s.add_argument("--store-long", action="store_true",
                   help="Keep this swipe as the long swipe of the gesture (scroll.py --long) if every swipe here was clean: one "
                        "touch, straight from the start, nothing opened, not too low, no wiping back")
    s.add_argument("--higher", type=float, default=0.0, help="Land later, by this much of the taught swipe (0.21 = about 2 cm higher)")
    s.add_argument("--plumb", type=float, nargs="+", default=None, metavar="DEGREES",
                   help="Joint degrees per lowering that lower the stylus straight down; deeper than --plumb-from the stylus is pressed along them")
    s.add_argument("--plumb-from", type=float, default=0.0, help="From this press on the pressing follows --plumb")
    s.add_argument("--profile", default=None, metavar="PLACE:PRESS,...",
                   help="Press along the swipe as points, e.g. -0.3:0.33,-0.24:0.33,-0.09:0.66,1:0.42 "
                        "(the first place is where the way begins, that is, the reach)")
    s.add_argument("--land-from-line", type=float, default=None, metavar="PLACE",
                   help="Land at this place while moving, with the press worked out from the glass that was felt (bench.py line)")
    s.add_argument("--over", type=float, default=0.15, help="--land-from-line: the drag runs this deep below the surface that was felt")
    s.add_argument("--clear", type=float, default=0.22, help="--land-from-line: the stylus flies in this high above the surface")
    s.add_argument("--ramp", type=float, default=0.10, help="--land-from-line: over this stretch of the way the stylus sinks onto the glass")
    s.add_argument("--lag", type=float, default=0.0, help="--land-from-line: the feeling reports the glass this much too deep (lag)")
    s.add_argument("--lift-back", type=float, default=None,
                   help="When lifting off, take back this much of the taught swipe per lowering (not given: the earlier rule)")
    s.add_argument("--no-relax", action="store_true", help="Do not release the tension before lifting off")
    s.add_argument("--drag-s", type=float, default=1.0)
    s.add_argument("--down-s", type=float, default=0.25)
    s.add_argument("--settle-s", type=float, default=0.1)
    s.add_argument("--hold-s", type=float, default=0.3)
    s.add_argument("--repeat", type=int, default=3, help="Swipes per variant")
    s.add_argument("--coast-s", type=float, default=1.2, help="Wait this long after the swipe for the coasting (s)")
    s.add_argument("--sweep", nargs="+", metavar="VALUE",
                   help="Drive one setting at several values, e.g. --sweep lift-back old 0 0.1 (old = the earlier rule)")
    s.set_defaults(func=classic)

    s = sub.add_parser("loop", help="Drive the whole act (scroll.py) on the copy of the feed and count")
    common(s)
    for_stroke(s)
    for_loop(s)
    s.set_defaults(func=loop)

    s = sub.add_parser("night", help="Everything in a row: photo registration, tap map, swipe, the whole act")
    common(s)
    for_register(s)
    for_glass(s)
    for_stroke(s)
    for_swipes(s)
    for_loop(s)
    s.add_argument("--again", action="store_true", help="Also measure the photo registration again")
    s.set_defaults(func=night)

    args = p.parse_args()
    try:
        stopped = args.func(args)
    except (phone.NoPhone, tap_map.NoMap) as e:
        raise SystemExit(str(e)) from None
    except KeyboardInterrupt:
        raise SystemExit("\nAborted.") from None
    raise SystemExit(1 if stopped else 0)


if __name__ == "__main__":
    main()
