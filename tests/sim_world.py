"""A small world for testing tap_map.py and scroll.py without hardware.

An arm with real (toy) geometry, so that poses and places on the table hang together the way they do on
the real arm: curved, not linear. A phone that lies on the table and reacts to what touches it: the
measuring page draws a dot, the feed scrolls, opens posts, likes. A camera on the arm that sees the phone
from the photo pose only, through a lens that bends the picture, never from exactly the same place twice.

Time is simulated: sleep() advances a clock, nothing waits.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# ----------------------------------------------------------------------------- the arm
L1, L2, L3, HEIGHT, OFF = 116.0, 135.0, 170.0, 120.0, 25.0   # mm: upper arm, forearm, wrist to tip, shoulder, stylus off axis
PITCH, ROLL = 160.0, 10.0                                     # how the "human" holds the wrist when teaching
SAG = np.array([0.0, 1.2, 0.6, 0.2, 0.0, 0.0])                # the arm hangs below its command
GLASS = 9.0                                                   # height of the phone's glass above the table, mm
REST = np.array([-25.0, -20.0, 60.0, 80.0, 10.0, 5.0])


def fk(q) -> np.ndarray:
    """Tip of the stylus for joint angles q (degrees): x forward, y left, z up, in mm."""
    pan, a, b, c, roll = np.radians(np.asarray(q, dtype=float)[:5])
    reach = L1 * np.sin(a) + L2 * np.sin(a + b) + L3 * np.sin(a + b + c)
    z = HEIGHT + L1 * np.cos(a) + L2 * np.cos(a + b) + L3 * np.cos(a + b + c) - 0.3 * OFF * (1 - np.cos(roll))
    side = OFF * np.sin(roll)
    return np.array([reach * np.cos(pan) - side * np.sin(pan), reach * np.sin(pan) + side * np.cos(pan), z])


def ik(xyz, roll: float = ROLL, pitch: float = PITCH) -> np.ndarray:
    """Joint angles that put the tip at xyz, with the wrist held at a fixed pitch and roll."""
    q = np.array([np.degrees(np.arctan2(xyz[1], xyz[0])), 40.0, 70.0, 0.0, roll, 5.0])
    for _ in range(60):
        q[3] = pitch - q[1] - q[2]
        err = fk(q) - xyz
        if np.abs(err).max() < 1e-6:
            break
        jac = np.zeros((3, 3))
        for k in range(3):
            d = q.copy()
            d[k] += 1e-4
            d[3] = pitch - d[1] - d[2]
            jac[:, k] = (fk(d) - fk(q)) / 1e-4
        q[:3] -= np.linalg.solve(jac, err)
    q[3] = pitch - q[1] - q[2]
    return q


def command_for(xyz, **kw) -> np.ndarray:
    """The command the follower needs so that it really ends up with its tip at xyz (it hangs below its command)."""
    return ik(xyz, **kw) - SAG


# ----------------------------------------------------------------------------- the phone on the table
DISPLAY_MM = np.array([66.6, 144.8])
RING_U, RING_V = (0.10, 0.5, 0.90), (0.12, 0.5, 0.86)   # where the measuring page draws its nine rings
PT = 402.0 / 66.6                      # points per mm
CANVAS = (804, 1748)                   # the screen is drawn at 2 pixels per point


class Table:
    """Where the phone lies. `centre` in mm, `turn` in degrees."""

    def __init__(self, centre=(255.0, 5.0), turn=4.0):
        self.place(centre, turn)

    def place(self, centre, turn):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        self.eu, self.ev = np.array([c, s]), np.array([-s, c])        # display: u across, v from top to bottom
        self.origin = np.asarray(centre, dtype=float) - DISPLAY_MM[0] / 2 * self.eu - DISPLAY_MM[1] / 2 * self.ev

    def to_table(self, uv) -> np.ndarray:
        return self.origin + uv[0] * DISPLAY_MM[0] * self.eu + uv[1] * DISPLAY_MM[1] * self.ev

    def to_display(self, xy) -> np.ndarray:
        d = np.asarray(xy, dtype=float) - self.origin
        return np.array([d @ self.eu / DISPLAY_MM[0], d @ self.ev / DISPLAY_MM[1]])


TABLE = Table()


class Clock:
    def __init__(self):
        self.now = 1000.0

    def sleep(self, seconds):
        self.now += max(0.0, seconds)

    def perf_counter(self):
        self.now += 2e-5   # reading the clock takes a moment too; loops that only wait for time must end
        return self.now

    def time(self):
        return self.perf_counter()

    def __getattr__(self, name):   # everything else (strftime, ...) is the real thing
        import time
        return getattr(time, name)


CLOCK = Clock()
TIME = SimpleNamespace(source=__import__("time"))   # the clock the tools run on: real until use_clock() is called


def now() -> float:
    return TIME.source.time()


WORLD = SimpleNamespace(leader=REST.copy(), follower=None, cam=None, phone=None, photo_cmd=None, stop_at=None)


class PagePhone:
    """The phone showing the measuring page: a dot where it was last touched."""

    def __init__(self):
        self.dot = None           # display fractions
        self.touches = []         # (time, u, v)
        self.dead_zone = None     # (u0, v0, u1, v1): touches there are not registered (to test a point that fails)

    def down(self, uv):
        if not (0 <= uv[0] <= 1 and 0 <= uv[1] <= 1):
            return
        if self.dead_zone and self.dead_zone[0] <= uv[0] <= self.dead_zone[2] and self.dead_zone[1] <= uv[1] <= self.dead_zone[3]:
            return
        self.dot = np.array(uv)
        self.touches.append((now(), uv[0], uv[1]))

    def move(self, uv):
        if self.dot is not None:
            self.dot = np.array(uv)

    def up(self, seconds, travel):
        pass

    def draw(self) -> np.ndarray:
        w, h = CANVAS
        img = np.full((h, w, 3), 255, np.uint8)
        for fy in RING_V:
            for fx in RING_U:
                cv2.circle(img, (int(fx * w), int(fy * h)), 52, (196, 196, 196), 3, cv2.LINE_AA)
        if self.dot is not None:
            cv2.circle(img, (int(self.dot[0] * w), int(self.dot[1] * h)), 42, (0, 0, 0), -1, cv2.LINE_AA)
        return img


class FakeCfg(SimpleNamespace):
    def __init__(self, **kw):
        super().__init__(**kw)


STICK_MM = 4.0     # the rubber tip, pressed onto the glass, holds its place until the arm has moved this far sideways
#                    (measured on the arm, 1 December: pressed on by 0.15 to 0.3 of the lowering, 3.5 to 7 mm sideways by
#                    the kinematics, it stayed put in nine of ten contacts)


class FakeFollower:
    def __init__(self, cfg):
        self.cfg = cfg
        self.goal = REST.copy()
        self.pos = REST.copy() + SAG
        self.sent = []
        self.connected = False
        self.touch = None            # while the stylus is on the glass: when and where it landed, how far it has slid
        self.contacts = []           # every finished contact: dict(t, uv, seconds, travel_mm)
        self.torque_off_pose = None
        WORLD.follower = self

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False
        self.torque_off_pose = self.pos.copy()

    def send_action(self, action):
        assert self.connected
        new = np.array([action[f"{j}.pos"] for j in J])
        assert np.all(np.isfinite(new))
        before, tip = fk(self.goal + SAG), fk(new + SAG)
        uv = TABLE.to_display(tip[:2])
        on_phone = -0.05 <= uv[0] <= 1.05 and -0.03 <= uv[1] <= 1.03
        if tip[2] <= GLASS and on_phone:
            if self.touch is None:   # the moment the tip reaches the glass, on its way from `before` to `now`
                f = float(np.clip((before[2] - GLASS) / max(before[2] - tip[2], 1e-9), 0, 1))
                landed = before[:2] + f * (tip[:2] - before[:2])
                self.touch = dict(t=now(), xy=landed, last=landed, travel=0.0, deepest=tip[2])
                WORLD.phone.down(TABLE.to_display(landed))
            else:
                self.touch["deepest"] = min(self.touch["deepest"], tip[2])
                loose = self.touch.get("loose") or float(np.linalg.norm(tip[:2] - self.touch["xy"])) > STICK_MM
                if loose:    # the rubber tip holds its place while the arm gives; pushed further, it lets go and jumps after the arm
                    self.touch["loose"] = True
                    self.touch["travel"] += float(np.linalg.norm(tip[:2] - self.touch["last"]))
                    self.touch["last"] = tip[:2]
                    WORLD.phone.move(uv)
        elif self.touch is not None:
            t = self.touch
            self.contacts.append(dict(t=t["t"], uv=TABLE.to_display(t["xy"]), end=TABLE.to_display(t["last"]),
                                      seconds=now() - t["t"], travel=t["travel"], deepest=t["deepest"]))
            WORLD.phone.up(now() - t["t"], t["travel"])
            self.touch = None
        self.goal = new
        self.sent.append(new.copy())
        if WORLD.stop_at is not None and len(self.sent) == WORLD.stop_at:
            import os
            import signal
            os.kill(os.getpid(), signal.SIGINT)
        tick = getattr(WORLD, "tick", None)
        if tick:
            tick()
        return action

    def get_observation(self):
        assert self.connected
        target = self.goal + SAG
        if fk(target)[2] < GLASS:      # the glass stops the stylus: the lift joint stays where the tip reached it
            target = target.copy()
            target[1] -= 0.4 * (GLASS - fk(target)[2])
        self.pos = self.pos + 0.35 * (target - self.pos)
        return {f"{j}.pos": float(v) for j, v in zip(J, self.pos)}


class FakeLeader:
    def __init__(self, cfg):
        self.rng = np.random.default_rng(1)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_action(self):
        q = WORLD.leader + self.rng.normal(0, 0.05, 6)
        return {f"{j}.pos": float(v) for j, v in zip(J, q)}


# ----------------------------------------------------------------------------- the camera on the arm
PHOTO_SIZE = (720, 1280)
QUAD = np.float32([[257, 212], [646, 144], [656, 1080], [281, 1021]])   # the display's corners as a real photo shows them
BEND = 0.10 / 700.0 ** 2   # the lens: a point 700 pixels from the centre sits 10 % further in than a pinhole would put it


class FakeCam:
    """Sees the phone from the photo pose only; each arrival there is a few pixels off, and the picture swings briefly."""

    def __init__(self, seed: int = 7):
        self.size, self.label = PHOTO_SIZE, "Simulated camera 720x1280"
        w, h = PHOTO_SIZE
        rng = np.random.default_rng(seed)
        table = cv2.GaussianBlur(rng.integers(70, 100, (h, w, 3), dtype=np.uint8), (0, 0), 3)
        table[..., 1] += 50                                     # a green cutting mat
        table[::40] = table[1::40] = (150, 200, 190)
        table[:, ::40] = table[:, 1::40] = (150, 200, 190)
        self.table = table
        # for every pixel of the photo: where on the screen canvas does it look? (inverse lens, then inverse perspective)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w / 2, h / 2
        r2 = (xs - cx) ** 2 + (ys - cy) ** 2
        ix, iy = cx + (xs - cx) * (1 + BEND * r2), cy + (ys - cy) * (1 + BEND * r2)
        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        Hi = cv2.getPerspectiveTransform(QUAD, unit).astype(np.float64)
        den = Hi[2, 0] * ix + Hi[2, 1] * iy + Hi[2, 2]
        u0, v0 = (Hi[0, 0] * ix + Hi[0, 1] * iy + Hi[0, 2]) / den, (Hi[1, 0] * ix + Hi[1, 1] * iy + Hi[1, 2]) / den
        # QUAD is where the display shows when the phone lies in its usual place. The camera is fixed to the arm, so
        # what it really knows is which spot of the TABLE each pixel looks at; the phone may be moved afterwards.
        home = Table()
        self.tx = home.origin[0] + u0 * DISPLAY_MM[0] * home.eu[0] + v0 * DISPLAY_MM[1] * home.ev[0]
        self.ty = home.origin[1] + u0 * DISPLAY_MM[0] * home.eu[1] + v0 * DISPLAY_MM[1] * home.ev[1]
        self.where = None
        self.reads, self.released = 0, False
        self.seen, self.frames_here, self.arrivals, self.off_pose = 0, 0, 0, 0
        self.play = 3                                           # pixels the camera may be off after each arrival
        WORLD.cam = self

    @property
    def u(self):
        return self.fractions()[0]

    @property
    def v(self):
        return self.fractions()[1]

    def fractions(self):
        """For every pixel: the place on the display it shows, with the phone where it lies right now."""
        now = (tuple(TABLE.origin), tuple(TABLE.eu))
        if self.where != now:
            dx, dy = self.tx - TABLE.origin[0], self.ty - TABLE.origin[1]
            self._uv = (((dx * TABLE.eu[0] + dy * TABLE.eu[1]) / DISPLAY_MM[0]).astype(np.float32),
                        ((dx * TABLE.ev[0] + dy * TABLE.ev[1]) / DISPLAY_MM[1]).astype(np.float32))
            self.where = now
        return self._uv

    def pixel_to_table(self, xy) -> np.ndarray:
        """The spot on the table (mm) that a pixel of an (unshifted) photo looks at."""
        x, y = int(round(xy[0])), int(round(xy[1]))
        return np.array([self.tx[y, x], self.ty[y, x]])

    def pixel_to_display(self, xy) -> np.ndarray:
        """Display fractions that a pixel of an (unshifted) photo shows."""
        x, y = int(round(xy[0])), int(round(xy[1]))
        return np.array([self.u[y, x], self.v[y, x]])

    def display_to_pixel(self, uv) -> np.ndarray:
        """The pixel of an (unshifted) photo that shows this place on the display."""
        d = (self.u - uv[0]) ** 2 * (DISPLAY_MM[0] / DISPLAY_MM[1]) ** 2 + (self.v - uv[1]) ** 2
        y, x = np.unravel_index(np.argmin(d), d.shape)
        return np.array([float(x), float(y)])

    def fresh(self, timeout=3.0):
        self.reads += 1
        w, h = PHOTO_SIZE
        f = WORLD.follower
        goal = f.goal
        if any(not np.allclose(q, goal) for q in f.sent[self.seen:]):   # the arm has moved since the last frame
            self.arrivals, self.frames_here = self.arrivals + 1, 0
        self.seen = len(f.sent)
        self.frames_here += 1
        play = np.random.default_rng(1000 + self.arrivals).integers(-self.play, self.play + 1, 2)
        swing = {1: (12, -9), 2: (-8, 6)}.get(self.frames_here, (0, 0))
        shift = (int(play[0] + swing[0]), int(play[1] + swing[1]))
        self.shift = shift
        img = self.table.copy()
        if WORLD.photo_cmd is not None and np.abs(goal[:5] - WORLD.photo_cmd[:5]).max() < 0.5:
            screen = WORLD.phone.draw()
            cw, ch = CANVAS
            seen = cv2.remap(screen, self.u * cw, self.v * ch, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(25, 25, 25))
            bezel = (self.u > -0.035) & (self.u < 1.035) & (self.v > -0.016) & (self.v < 1.016)
            case = (self.u > -0.08) & (self.u < 1.08) & (self.v > -0.037) & (self.v < 1.037)
            img[case] = (120, 125, 125)
            img[bezel] = seen[bezel]
            cv2.line(img, (0, 330), (318, 517), (60, 30, 30), 34, cv2.LINE_AA)        # the stylus, always in the same place
            cv2.fillConvexPoly(img, np.int32([[0, 270], [150, 330], [190, 560], [0, 570]]), (235, 240, 238))   # the gripper
        else:
            self.off_pose += 1
        if shift != (0, 0):
            img = cv2.warpAffine(img, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        return cv2.add(img, np.random.default_rng(self.reads).integers(0, 5, img.shape, dtype=np.uint8))

    def release(self):
        self.released = True


class FakePhonePage:
    """Stands in for tap_map.Phone: the page is "open" and reports what the simulated phone registers."""

    def __init__(self, port):
        self.port, self.clears = port, 0

    def start(self):
        return self

    def stop(self):
        pass

    def addresses(self):
        return ["http://simulation.local:8767"]

    def connected(self, within=2.5):
        return True

    def wait_connected(self, stop=lambda: False):
        pass

    def clear(self, timeout=4.0):
        WORLD.phone.dot = None
        self.clears += 1
        return True

    def touched(self, since):
        late = [t for t in WORLD.phone.touches if t[0] >= since]
        return {"x": late[-1][1] * 402, "y": late[-1][2] * 874, "t": late[-1][0], "kind": "down"} if late else None

    def holding(self):
        down = WORLD.follower.touch is not None and WORLD.phone.dot is not None
        return {"x": WORLD.phone.dot[0] * 402, "y": WORLD.phone.dot[1] * 874, "t": now(), "kind": "move"} if down else None


def install(tools: Path, tmp: Path, fake_clock: bool = True):
    """Point the tools at the simulated world. Returns the modules (swipe, tap_map, camera_shot)."""
    import os

    os.environ["SO101_RIG"] = str(tmp / "gestures" / "rig.json")   # never the rig of a real desk: the tools read it when imported
    sys.path.insert(0, str(tools))
    import camera_shot
    import swipe
    import tap_map
    import lerobot.robots.so_follower as sf
    import lerobot.teleoperators.so_leader as sl

    swipe.ROOT = tmp
    swipe.GESTURES_DIR = tmp / "gestures"
    swipe.OUT_DIR = tmp / "outputs"
    sf.SO101Follower, sf.SO101FollowerConfig = FakeFollower, FakeCfg
    sl.SO101Leader, sl.SO101LeaderConfig = FakeLeader, FakeCfg
    camera_shot.open_camera = lambda name=None, size=None, opencv=None: FakeCam()
    camera_shot.grab = lambda cam, rotate=0: cam.fresh()
    tap_map.Phone = FakePhonePage
    if fake_clock:
        use_clock(swipe, tap_map)
    return swipe, tap_map, camera_shot


def use_clock(*modules):
    TIME.source = CLOCK
    for module in modules:
        module.time = CLOCK


def gesture_poses() -> dict:
    """What the "human" shows for the swipe gesture: park, hover, start, end, photo (commands)."""
    start, end = TABLE.to_table((0.5, 0.72)), TABLE.to_table((0.5, 0.30))
    photo = np.array([-0.2, 22.3, 46.0, 50.0, 99.0, 1.7])
    return {
        "park": np.array([-35.0, -10.0, 60.0, 80.0, 20.0, 5.0]),
        "hover": command_for([*start, GLASS + 10.0]),
        "start": command_for([*start, GLASS - 1.5]),
        "end": command_for([*end, GLASS - 1.5]),
        "photo": photo,
    }


def write_gesture(swipe, name: str = "swipe", p_gain: int = 16) -> dict:
    """Store the gesture as swipe.py teach would."""
    poses = gesture_poses()
    gesture = {"name": name, "taught": "2026-11-30T12:47:21", "joints": J, "p_gain": p_gain,
               "poses": {k: {"cmd": np.round(v, 2).tolist(), "actual": np.round(v + SAG, 2).tolist()} for k, v in poses.items()}}
    swipe.GESTURES_DIR.mkdir(parents=True, exist_ok=True)
    (swipe.GESTURES_DIR / f"{name}.json").write_text(__import__("json").dumps(gesture, indent=1))
    WORLD.photo_cmd = poses["photo"]
    return gesture


def check(cond, text):
    print(("  ok   " if cond else "  FAIL ") + text)
    if not cond:
        check.failed += 1


check.failed = 0


def ring_pose(k: int, miss=(0.0, 0.0), depth: float = 1.5) -> np.ndarray:
    """The command the human shows for ring k (1..9): tip on the glass, pressed `depth` mm "into" it."""
    uv = np.array([RING_U[(k - 1) % 3], RING_V[(k - 1) // 3]]) + miss
    return command_for([*TABLE.to_table(uv), GLASS - depth])


def write_points(tap_map, name: str = "swipe", p_gain: int = 16):
    """Store nine shown points as tap_map.py teach would."""
    miss = np.random.default_rng(5).normal(0, 0.02, (9, 2))
    points = [{"cmd": np.round(ring_pose(k, miss[k - 1]), 2).tolist(), "actual": np.round(ring_pose(k, miss[k - 1]) + SAG, 2).tolist(),
               "page": [0, 0]} for k in range(1, 10)]
    tap_map.save_raw(name, {"gesture": name, "taught": "2026-11-30T18:00:00", "p_gain": p_gain, "points": points})
