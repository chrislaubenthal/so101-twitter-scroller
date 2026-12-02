"""Hardware-free test of tools/swipe.py and tools/camera_shot.py with a simulated leader, follower and camera.

Run:  <venv>/bin/python test_swipe.py <repo>/tools <tmpdir>
"""

import builtins
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(TOOLS))
__import__("os").environ["SO101_RIG"] = str(TMP / "gestures" / "rig.json")   # never the rig of a real desk
import camera_shot  # noqa: E402
import swipe  # noqa: E402

swipe.ROOT = TMP
swipe.GESTURES_DIR = TMP / "gestures"
swipe.OUT_DIR = TMP / "outputs"
J = swipe.JOINTS

REST = np.array([-12.0, -106.0, 95.0, 75.0, 10.0, 2.0])
SAG = np.array([0.0, 1.5, 0.8, 0.3, 0.0, 0.0])      # the arm hangs below its command (lift: larger = lower)
SURFACE_LIFT = -20.0                                 # shoulder_lift angle at which the stylus sits on the glass
# What the "human" shows with the leader (commands), keyed by the title in the prompt.
# Touch poses are commanded 1 deg into the glass.
TAUGHT = {
    "PARK": np.array([35.0, -40.0, 30.0, 60.0, 8.0, 3.0]),
    "HOVER": np.array([-6.0, SURFACE_LIFT - SAG[1] - 3.0, 22.0, 70.0, 9.0, 4.0]),  # 3 deg above the surface
    "START": np.array([-6.2, SURFACE_LIFT - SAG[1] + 1.0, 22.3, 70.2, 9.1, 5.0]),     # 1 deg "into" the glass
    "END": np.array([8.1, SURFACE_LIFT - SAG[1] + 2.2, 23.4, 69.1, 11.0, 1.0]),      # hand not level (+1.2 lift)
    "PHOTO": np.array([1.0, SURFACE_LIFT - SAG[1] - 9.0, 41.0, 52.0, 9.5, 2.0]),       # camera over the phone, stylus high
    "BACK": np.array([16.0, SURFACE_LIFT - SAG[1] + 1.0, 22.5, 70.0, 9.3, 2.0]),    # stylus on the Back arrow
}
BACK_PAN = 16.0
FOTO_2 = np.array([3.0, SURFACE_LIFT - SAG[1] - 11.0, 44.0, 50.0, 9.0, 2.0])          # shown later with --only foto
WORLD = SimpleNamespace(leader=REST.copy(), follower=None, fail_swipes=set(), stop_at=None,
                        cam_on_arm=True, photo_cmd=TAUGHT["PHOTO"], video=False, cam=None)
# The phone and the program that reads the photos. `tap_swipes`: these swipes land as a tap and open a post.
# While a post is open, swipes scroll its replies, not the feed. A tap on the Back arrow closes it, unless
# `back_fails` taps are still to be wasted. `heals_after`: so many swipes later the post closes by itself.
# The reader writes NNN.json `read_ticks` control ticks after a photo appeared, for photos up to `reads_until`.
PHONE = SimpleNamespace()


def reset_phone(**kw):
    PHONE.__dict__.clear()
    PHONE.__dict__.update(dict(screen="feed", tap_swipes=set(), back_fails=0, heals_after=None, away_drags=0, scrolled=0,
                               back_taps=0, taps_in_feed=0, reader=False, read_ticks=300, reads_until=10 ** 6, due={}), **kw)


reset_phone()


class FakeCfg(SimpleNamespace):
    def __init__(self, **kw):
        super().__init__(**kw)


class FakeFollower:
    def __init__(self, cfg):
        self.cfg = cfg
        self.goal = REST.copy()
        self.pos = REST.copy() + SAG
        self.sent = []
        self.connected = False
        self.drags = 0          # completed drags on the glass
        self._armed = False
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
        on_glass = new[1] + SAG[1] >= SURFACE_LIFT
        # a drag = base moves by more than 5 deg while on the glass; count it once per contact
        if on_glass and not self._armed:
            self._armed, self._pan0 = True, new[0]
        if on_glass and self._armed and self._pan0 is not None and abs(new[0] - self._pan0) > 5:
            self.drags += 1
            self._pan0 = None
            if PHONE.screen == "other":                      # a post is open: this scrolls its replies
                PHONE.away_drags += 1
                if PHONE.heals_after is not None and PHONE.away_drags >= PHONE.heals_after:
                    PHONE.screen = "feed"
            elif self.drags in PHONE.tap_swipes:             # lands as a tap: a post opens
                PHONE.screen, PHONE.away_drags = "other", 0
            elif self.drags not in WORLD.fail_swipes:
                PHONE.scrolled += 1
        if not on_glass and self._armed:
            if self._pan0 is not None and abs(self._pan0 - BACK_PAN) < 1.5:   # touched and lifted on the Back arrow
                PHONE.back_taps += 1
                if PHONE.screen == "feed":
                    PHONE.taps_in_feed += 1                  # in the feed this opens the side menu
                    PHONE.screen = "other"
                elif PHONE.back_fails > 0:
                    PHONE.back_fails -= 1
                else:
                    PHONE.screen = "feed"
            self._armed = False
        self.reader_tick()
        self.goal = new
        self.sent.append(new.copy())
        if WORLD.stop_at is not None and len(self.sent) == WORLD.stop_at:
            import os, signal
            os.kill(os.getpid(), signal.SIGINT)
        return action

    def reader_tick(self):
        """The program that reads the photos: it finds a new photo and reports some seconds later what it shows."""
        tick = len(self.sent)
        if not PHONE.reader or tick % 5:
            return
        runs = sorted(swipe.OUT_DIR.glob("swipe_test_*"))
        if not runs:
            return
        for photo in sorted(runs[-1].glob("[0-9][0-9][0-9].jpg")):
            if photo not in PHONE.due and int(photo.stem) <= PHONE.reads_until:
                PHONE.due[photo] = (tick + PHONE.read_ticks, PHONE.screen)
        for photo, (when, screen) in PHONE.due.items():
            if when is not None and tick >= when:
                tmp = photo.with_suffix(".json.tmp")
                tmp.write_text(json.dumps({"photo": photo.name, "screen": screen, "posts": []}))
                tmp.replace(photo.with_suffix(".json"))
                PHONE.due[photo] = (None, screen)

    def get_observation(self):
        assert self.connected
        target = self.goal + SAG
        target[1] = min(target[1], SURFACE_LIFT)       # the glass stops the stylus
        self.pos = self.pos + 0.35 * (target - self.pos)  # servo lag
        return {f"{j}.pos": float(v) for j, v in zip(J, self.pos)}


class FakeLeader:
    def __init__(self, cfg):
        self.rng = np.random.default_rng(1)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_action(self):
        q = WORLD.leader + self.rng.normal(0, 0.05, 6)  # hand tremor / encoder noise
        return {f"{j}.pos": float(v) for j, v in zip(J, q)}


class FakeCam:
    """A cutting mat with a phone on it. The phone shows a long feed that moves on with every completed drag.

    On a stand (cam_on_arm False) the camera always sees the phone from the same place. On the arm it
    sees the phone only from the photo pose, never from exactly the same place twice (a few pixels of
    play), and the picture swings for two frames after the arm arrives.
    """

    def __init__(self):
        rng = np.random.default_rng(7)
        self.size, self.label = (1920, 1080), "Simulated camera 1920x1080"
        table = cv2.GaussianBlur(rng.integers(80, 110, (1080, 1920, 3), dtype=np.uint8), (0, 0), 3)
        table[::28] = table[1::28] = 175             # grid lines of the mat, every 28 px
        table[:, ::28] = table[:, 1::28] = 175
        self.table = table
        feed = np.full((6000, 300, 3), 245, np.uint8)
        for y in range(20, 5980, 28):                       # "text lines" of random length, some "pictures"
            if rng.random() < 0.12:
                feed[y:y + 120, 20:280] = rng.integers(0, 255, 3)
            else:
                feed[y:y + 9, 20:20 + int(rng.integers(60, 260))] = 30
        self.feed = feed
        self.box = (800, 200, 1100, 850)                    # x0, y0, x1, y1 of the display in the picture
        self.on_arm, self.video = WORLD.cam_on_arm, WORLD.video
        self.reads, self.released = 0, False
        self.seen, self.frames_here, self.arrivals, self.off_pose = 0, 0, 0, 0
        WORLD.cam = self

    def fresh(self, timeout=3.0):
        self.reads += 1
        img = self.table.copy()
        f = WORLD.follower
        show_phone, shift = True, (0, 0)
        if self.on_arm:
            goal = f.goal
            if any(not np.allclose(q, goal) for q in f.sent[self.seen:]):   # the arm has moved since the last frame
                self.arrivals, self.frames_here = self.arrivals + 1, 0
            self.seen = len(f.sent)
            self.frames_here += 1
            play = np.random.default_rng(1000 + self.arrivals).integers(-3, 4, 2)
            swing = {1: (12, -9), 2: (-8, 6)}.get(self.frames_here, (0, 0))
            shift = (int(play[0] + swing[0]), int(play[1] + swing[1]))
            show_phone = bool(np.abs(goal[:5] - WORLD.photo_cmd[:5]).max() < 0.5)
            self.off_pose += not show_phone
        if show_phone:
            x0, y0, x1, y1 = self.box
            top = 100 + 240 * PHONE.scrolled
            img[y0:y1, x0:x1] = self.feed[top:top + (y1 - y0)]
            if PHONE.screen == "other":                      # an opened post: one big picture and replies below
                img[y0:y1, x0:x1] = 250
                img[y0 + 40:y0 + 330, x0 + 10:x1 - 10] = (40, 60, 120)
                img[y0 + 360 + 30 * PHONE.away_drags:y0 + 372 + 30 * PHONE.away_drags, x0 + 20:x1 - 60] = 30
            if self.video:                                   # a clip playing in the feed: never the same twice
                img[y0 + 100:y0 + 500, x0 + 20:x0 + 280] = (40, 220)[self.reads % 2]
        if shift != (0, 0):
            img = cv2.warpAffine(img, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (1920, 1080),
                                 borderMode=cv2.BORDER_REPLICATE)
        return cv2.add(img, np.random.default_rng(self.reads).integers(0, 6, img.shape, dtype=np.uint8))

    def release(self):
        self.released = True


def patch():
    import lerobot.robots.so_follower as sf
    import lerobot.teleoperators.so_leader as sl

    sf.SO101Follower, sf.SO101FollowerConfig = FakeFollower, FakeCfg
    sl.SO101Leader, sl.SO101LeaderConfig = FakeLeader, FakeCfg
    camera_shot.open_camera = lambda name=None, size=None, opencv=None: FakeCam()


def run_args(**kw):
    base = dict(name="swipe", count=5, press=1.0, length=1.0, drag_s=1.0, hold_s=0.35, settle_s=0.1, down_s=0.25,
                up_s=0.25, approach_s=0.7, pause_s=1.2, photo_delay=0.6, steady_s=1.5, camera=None, opencv=None,
                size=None, rotate=0, p_gain=None, full_pose=False, yes=True, dry_run=False,
                tap_s=0.12, back_tries=3, read_wait_s=12.0, no_back=False, classic=False, arc=False, back_off=0.0, down_at=0.22, up_at=0.80)
    base.update(kw)
    return SimpleNamespace(**base)


def check(cond, text):
    print(("  ok   " if cond else "  FAIL ") + text)
    if not cond:
        check.failed += 1


check.failed = 0


def display_left_edge(photo) -> int:
    """Column where the display starts: its margin is the only place that is white from top to bottom."""
    cols = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)[260:800].mean(axis=0)
    return int(np.argmax(cols > 235))


def entries_into(sent, pose) -> int:
    """How often the commanded pose arrives at `pose` (joints without the gripper)."""
    at = np.abs(np.asarray(sent)[:, :5] - pose[:5]).max(axis=1) < 0.01
    return int((at[1:] & ~at[:-1]).sum() + at[0])


def teach(shown: dict, **kw):
    """Run swipe.teach with a human who shows `shown` (prompt title -> pose) and presses Enter."""
    real_input = builtins.input
    asked = []

    def fake_input(prompt=""):
        print(prompt, end="")
        for key, pose in shown.items():
            if f" {key}  " in prompt:
                asked.append(key)
                if isinstance(pose, str):
                    return pose                             # e.g. "x": skip this pose
                WORLD.leader = pose.copy()
                time.sleep(2.6 if len(asked) == 1 else 0.8)  # the first pose also waits out the soft start
        return ""

    builtins.input = fake_input
    try:
        swipe.teach(SimpleNamespace(**{"name": "swipe", "p_gain": None, "only": None, **kw}))
    finally:
        builtins.input = real_input
    return json.loads((swipe.GESTURES_DIR / f"{kw.get('name', 'swipe')}.json").read_text()), asked


def test_teach():
    print("\n=== teach: six poses ===")
    g, asked = teach(TAUGHT)
    check(asked == list(TAUGHT), f"asked for six poses in order: {asked}")
    for key, name in zip(TAUGHT, swipe.POSES + swipe.OPTIONAL):
        err = np.abs(np.array(g["poses"][name]["cmd"]) - TAUGHT[key]).max()
        check(err < 0.2, f"pose {name}: stored command matches what the leader showed (max error {err:.2f} deg)")
    start = g["poses"]["start"]
    check(abs(start["actual"][1] - SURFACE_LIFT) < 0.2, "start pose: follower measured ON the surface, command below it")
    check(start["cmd"][1] + SAG[1] > SURFACE_LIFT, "start pose keeps the command that presses (not the measured pose)")
    f = WORLD.follower
    jumps = np.abs(np.diff(np.array(f.sent)[:70], axis=0)).max()
    check(jumps < 2.5, f"soft start: largest command step {jumps:.1f} deg per tick in the first 1.4 s (leader was 66 deg away)")
    check(not f.connected, "follower disconnected at the end")
    check(g["p_gain"] == 16, "default P gain 16 stored")

    print("\n=== teach --only foto ===")
    g2, asked = teach({"PHOTO": FOTO_2}, only=["photo"])
    check(asked == ["PHOTO"], f"asked only for the photo pose: {asked}")
    check(np.abs(np.array(g2["poses"]["photo"]["cmd"]) - FOTO_2).max() < 0.2, "photo pose replaced")
    check(all(g2["poses"][k] == g["poses"][k] for k in swipe.POSES + [swipe.BACK]), "the five other poses untouched")
    prev = json.loads((swipe.GESTURES_DIR / "swipe.prev.json").read_text())
    check(prev["poses"] == g["poses"], "previous gesture kept as swipe.prev.json")
    try:
        teach({"PHOTO": FOTO_2}, only=["photo"], p_gain=24)
        check(False, "--only with another P gain must refuse")
    except SystemExit as e:
        check("P gain 16" in str(e), "--only with another P gain refuses and says why")
    WORLD.photo_cmd = FOTO_2

    print("\n=== teach: camera on a stand, the optional poses skipped with x ===")
    g3, asked = teach({**TAUGHT, "PHOTO": "x", "BACK": "x"}, name="stativ")
    check(list(g3["poses"]) == swipe.POSES, "gesture with the four basic poses stored")
    g4, asked = teach({**TAUGHT, "PHOTO": FOTO_2, "BACK": "x"}, name="nurfoto")
    check(list(g4["poses"]) == swipe.POSES + [swipe.PHOTO], "gesture with a photo pose but no back pose stored")
    g5, asked = teach({"BACK": TAUGHT["BACK"] + np.array([0.5, 0, 0, 0, 0, 0])}, name="nurfoto", only=["return"])
    check(asked == ["BACK"] and list(g5["poses"]) == swipe.POSES + swipe.OPTIONAL and g5["poses"]["photo"] == g4["poses"]["photo"],
          "--only zurueck adds the back pose to an existing gesture")
    teach({**TAUGHT, "PHOTO": FOTO_2, "BACK": "x"}, name="nurfoto")
    return g2


def test_run(label, **kw):
    print(f"\n=== run: {label} ===")
    WORLD.fail_swipes = kw.pop("fail", set())
    WORLD.stop_at = kw.pop("stop_at", None)
    WORLD.cam_on_arm = kw.pop("on_arm", True)
    WORLD.video = kw.pop("video", False)
    WORLD.cam = None
    reset_phone(**kw.pop("phone", {}))
    time.sleep(1.1)  # every run gets its own output folder (named by the second)
    args = run_args(**kw)
    real_sleep = time.sleep
    time.sleep = lambda s: None            # the simulated arm does not need real time
    try:
        swipe.run(args)
    finally:
        time.sleep = real_sleep
        WORLD.stop_at = None
    out = sorted((swipe.OUT_DIR).glob("swipe_test_*"))[-1]
    return WORLD.follower, args, out, json.loads((out / "summary.json").read_text())


def main():
    patch()
    g = test_teach()

    # --- plan only
    print("\n=== run --dry-run ===")
    swipe.run(run_args(dry_run=True, count=50))

    P, base_only, stroke = swipe.build_path(g, 1.0, 1.0, False)
    check(base_only, "taught swipe recognised as a base rotation")
    check(np.allclose(P["touch_a"][1:5], P["touch_b"][1:5]), "base-only: lift, elbow, wrist identical at start and end of the drag")
    check(abs((P["touch_b"] - P["touch_a"])[0] - (TAUGHT["END"] - TAUGHT["START"])[0]) < 0.2, "base rotates by the taught angle")
    check(len({round(float(q[5]), 3) for k, q in P.items() if k not in ("down", "stroke")}) == 1 and P["down"][5] == 0, "gripper constant over the whole gesture")
    check(np.allclose(P["rest"][:5], FOTO_2[:5], atol=0.2), "the arm rests in the photo pose between swipes")
    P2, _, _ = swipe.build_path(g, 1.2, 0.5, False)
    down = np.array(g["poses"]["start"]["cmd"]) - np.array(g["poses"]["hover"]["cmd"])
    check(np.allclose(P2["touch_a"] - P["touch_a"], 0.2 * down * (np.arange(6) != 5), atol=1e-6), "--press 1.2 goes 20 % further along hover->start")
    check(np.isclose((P2["touch_b"] - P2["touch_a"])[0], 0.5 * (P["touch_b"] - P["touch_a"])[0]), "--length 0.5 halves the stroke")
    back = np.array(g["poses"]["back"]["cmd"])
    check(np.allclose(P2["back_touch"][:5], back[:5]) and np.allclose((P2["back_touch"] - P2["back_hover"])[:5], down[:5]),
          "the tap on Back goes as deep as it was taught, whatever --press says, and lifts as far as hover is above start")
    P3, full, _ = swipe.build_path(g, 1.0, 1.0, True)
    check(not full and not np.allclose(P3["touch_a"][1:4], P3["touch_b"][1:4]), "--full-pose keeps the taught end pose")
    g_stand = json.loads((swipe.GESTURES_DIR / "stativ.json").read_text())
    Ps, _, _ = swipe.build_path(g_stand, 1.0, 1.0, False)
    check(np.array_equal(Ps["rest"], Ps["park"]), "without a photo pose the arm rests in the park pose")

    # --- 5 swipes without camera
    f, args, out, s = test_run("5 swipes, no camera", count=5)
    sent = np.array(f.sent)
    check(f.drags == 5, f"5 drags happened on the glass (counted {f.drags})")
    step = np.abs(np.diff(sent, axis=0)).max()
    check(step < swipe.FREE_SPEED / swipe.CONTROL_HZ * 1.05, f"largest command step {step:.2f} deg/tick stays below the speed limit")
    check(np.abs(sent[-1] - REST - SAG).max() < 0.5, "last command = the pose the arm was found in")
    check(np.abs(f.torque_off_pose - (REST + 2 * SAG)).max() < 1.0, "torque goes off only when the arm has arrived there")
    check((out / "log.npz").exists() and s["swipes_done"] == 5 and s["photo_pose"], "log and summary written")
    n_park, n_photo = entries_into(sent, P["park"]), entries_into(sent, P["rest"])
    check(n_park == 2 and n_photo == 6, f"park only at the start and the end ({n_park}x), photo pose before and after every swipe ({n_photo}x)")
    n_risen = entries_into(sent, P["rest"] - swipe.LIFT_FIRST * P["down"])
    check(n_risen == 6, f"out of the photo pose the stylus rises on the spot first: before each of the 5 swipes and before the way home ({n_risen}x)")
    lowest = (sent[np.abs(sent[:, :5] - P["rest"][:5]).max(axis=1) < 0.01][:, 1] + SAG[1]).max()
    check(lowest < SURFACE_LIFT - 5, "in the photo pose the stylus stays well above the glass")

    # --- the shape of the swipe: an arc that lands moving and leaves almost at rest
    glass = sent[:, 1] + SAG[1] >= SURFACE_LIFT
    on, off = np.nonzero(glass[1:] & ~glass[:-1])[0] + 1, np.nonzero(~glass[1:] & glass[:-1])[0] + 1
    pan_speed = np.abs(np.diff(sent[:, 0], prepend=sent[0, 0])) * swipe.CONTROL_HZ          # deg/s, commanded
    stroke_deg = abs((P["touch_b"] - P["touch_a"])[0])
    check(len(on) == 5 and len(off) == 5, "five contacts with the glass")
    landing, leaving = pan_speed[on], pan_speed[off - 1]
    check(landing.min() > 15, f"the stylus lands while it is moving: base at {landing.min():.0f} deg/s at first contact (a standing landing is a tap)")
    check(leaving.max() < 0.05, f"and leaves the glass straight up, the base at rest: {leaving.max():.2f} deg/s (leaving at speed flings the feed on)")
    dragged = np.abs(sent[off - 1, 0] - sent[on, 0])
    check(0.8 * stroke_deg < dragged.min() and dragged.max() <= 1.01 * stroke_deg,
          f"dragged on the glass over {dragged.mean() / stroke_deg:.0%} of the taught stroke ({dragged.mean():.1f} of {stroke_deg:.1f} deg)")
    first_arc = int(on[0])
    start_of_arc = np.nonzero(np.abs(sent[:first_arc, :5] - P["hover_a"][:5]).max(axis=1) < 0.01)[0][-1]
    end_of_arc = start_of_arc + round(args.drag_s * swipe.CONTROL_HZ)
    check(np.abs(sent[end_of_arc, :5] - P["touch_b"][:5]).max() < 0.01 and not glass[start_of_arc] and glass[end_of_arc],
          "it starts hovering above the start point and comes to rest on the glass at the end point")
    step = np.abs(np.diff(sent[start_of_arc:end_of_arc + 1], axis=0)).max()
    check(step < 1.0, f"one flowing motion: no command step above {step:.2f} deg per tick")
    still = round(args.hold_s * swipe.CONTROL_HZ)
    check(np.abs(sent[end_of_arc:end_of_arc + still, :5] - P["touch_b"][:5]).max() < 0.01, f"it stands still on the glass for {args.hold_s:g} s before it lifts")
    lifted = end_of_arc + still + round((swipe.RELAX_S + args.up_s) * swipe.CONTROL_HZ)
    up = sent[lifted, :5] - sent[end_of_arc + still + round(swipe.RELAX_S * swipe.CONTROL_HZ), :5]
    depth = (P["touch_a"] - P["hover_a"])[:5]
    stroke_dir = (P["touch_b"] - P["touch_a"])[:5] / np.linalg.norm((P["touch_b"] - P["touch_a"])[:5])
    straight = depth - (depth @ stroke_dir) * stroke_dir
    check(np.abs(up + straight).max() < 0.01 and abs(up @ stroke_dir) < 0.01 and not glass[lifted],
          f"then it lifts straight up: by the lowering reversed, without its part along the stroke ({abs(depth @ stroke_dir):.2f} deg, which would wipe on)")
    check(np.abs(sent[lifted, :5] - P["hover_b"][:5]).max() < 1.0, f"and ends above the end point (within {np.abs(sent[lifted, :5] - P['hover_b'][:5]).max():.2f} deg: the tension let go)")
    # the wind-up is taken out along the stroke only, and only if the command runs ahead
    fake = SimpleNamespace(q=np.array([10.0, 5.0, 3.0, 0.0, 0.0, 2.0]), meas=np.array([8.5, 5.0, 3.4, 0.0, 0.0, 2.0]))
    stroke = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    check(np.allclose(swipe.relaxed(fake, stroke), [8.5, 5.0, 3.0, 0.0, 0.0, 2.0]), "letting go: the base command goes back to where the base is, the pressing joints keep pressing")
    check(np.allclose(swipe.relaxed(fake, stroke, 0.5), [8.0, 5.0, 3.0, 0.0, 0.0, 2.0]), "--back-off takes it further back")
    fake.meas[0] = 11.0
    check(np.allclose(swipe.relaxed(fake, stroke), fake.q), "a command that lags behind is left alone")
    f3, args3, out3, s3 = test_run("5 swipes as the earlier fly-through arc", count=5, arc=True)
    sent3 = np.array(f3.sent)
    glass3 = sent3[:, 1] + SAG[1] >= SURFACE_LIFT
    on3, off3 = np.nonzero(glass3[1:] & ~glass3[:-1])[0] + 1, np.nonzero(~glass3[1:] & glass3[:-1])[0] + 1
    speed3 = np.abs(np.diff(sent3[:, 0], prepend=sent3[0, 0])) * swipe.CONTROL_HZ
    drag3 = np.abs(sent3[off3 - 1, 0] - sent3[on3, 0])
    check(f3.drags == 5 and speed3[off3 - 1].max() > 0.3 and drag3.max() < 0.85 * stroke_deg,
          f"--arc is the earlier shape: leaves the glass still moving ({speed3[off3 - 1].max():.1f} deg/s) after {drag3.mean() / stroke_deg:.0%} of the stroke")
    f2, args2, out2, s2 = test_run("5 swipes the classic way", count=5, classic=True)
    sent2 = np.array(f2.sent)
    glass2 = sent2[:, 1] + SAG[1] >= SURFACE_LIFT
    on2 = np.nonzero(glass2[1:] & ~glass2[:-1])[0] + 1
    speed2 = np.abs(np.diff(sent2[:, 0], prepend=sent2[0, 0])) * swipe.CONTROL_HZ
    check(f2.drags == 5 and speed2[on2].max() < 2, f"--classic still lands standing still ({speed2[on2].max():.1f} deg/s) and drags 5 times")

    # --- camera on the arm: swipes 3 and 7 do not scroll
    f, args, out, s = test_run("10 swipes, camera on the arm, swipes 3 and 7 fail", count=10, camera="", fail={3, 7})
    cam = WORLD.cam
    check(f.drags == 10 and s["swipes_done"] == 10, "10 drags")
    check(cam.off_pose == 0, f"every frame was taken from the photo pose ({cam.reads} frames, {cam.off_pose} from elsewhere)")
    check(s["suspects"] == [3, 7], f"missed swipes found from the photos although the view shifts a little every time: {s['suspects']}")
    photos = [cv2.imread(str(p)) for p in sorted(out.glob("[0-9][0-9][0-9].jpg"))]
    check(len(photos) == 11 and (out / "overview.jpg").exists(), "11 photos (before + one per swipe) and the overview sheet")
    edges = [display_left_edge(p) for p in photos]
    check(max(abs(e - 800) for e in edges) <= 3, f"no photo taken while the picture still swung: display edge at {min(edges)}..{max(edges)} px (800 +-3 at rest, 788..815 while swinging)")
    check(s["restless"] == [], "every photo taken from a picture that stood still")
    check(cam.reads >= 11 * 4, f"each photo waited for the swing to end ({cam.reads} frames for 11 photos)")
    fine = [float(swipe.changed(swipe.small_grey(b), swipe.small_grey(a)).mean()) for a, b in zip(photos, photos[1:])]
    worst_miss, typical = max(fine[2], fine[6]), float(np.median(fine))
    check(worst_miss > 0.2 * typical, f"(the old fine comparison would not have found them: missed swipes change {100 * worst_miss:.0f} % of the picture, real ones {100 * typical:.0f} %)")
    print(f"  changed, tolerant comparison: {[round(100 * c, 1) for c in s['changed']]} %")
    box = s["screen_box"]
    check(box is not None and abs(box[0] - 800) <= 40 and abs(box[1] - 200) <= 40 and abs(box[2] - 1100) <= 40
          and abs(box[3] - 850) <= 40, f"display found in the picture: {box} (true 800,200,1100,850)")

    # --- a video plays in the feed: the picture never stands still
    f, args, out, s = test_run("3 swipes, a video plays in the feed", count=3, camera="", video=True, steady_s=0.3)
    check(s["swipes_done"] == 3 and len(list(out.glob("[0-9][0-9][0-9].jpg"))) == 4, "run does not wait forever: 4 photos")
    check(s["restless"] == [0, 1, 2, 3], f"reported which photos never stood still: {s['restless']}")

    # --- camera on a stand: gesture without a photo pose, as before
    f, args, out, s = test_run("10 swipes, camera on a stand, swipes 3 and 7 fail", name="stativ", count=10, camera="",
                               fail={3, 7}, on_arm=False)
    sent = np.array(f.sent)
    check(not s["photo_pose"] and s["suspects"] == [3, 7], f"missed swipes found: {s['suspects']}")
    box = s["screen_box"]
    check(box is not None and abs(box[0] - 800) <= 25 and abs(box[1] - 200) <= 25 and abs(box[2] - 1100) <= 25
          and abs(box[3] - 850) <= 25, f"display found in the picture: {box} (true 800,200,1100,850)")
    check(entries_into(sent, Ps["park"]) == 11, "the arm parks after every swipe")
    check(len(list(out.glob("[0-9][0-9][0-9].jpg"))) == 11 and (out / "overview.jpg").exists(), "11 photos and the overview sheet")

    # --- a swipe lands as a tap and opens a post; the reader reports it six seconds later
    import contextlib
    import io

    def lost_run(label, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = test_run(label, **kw)
        out = buf.getvalue()
        print("    " + "\n    ".join(ln for ln in out.splitlines() if "hoto" in ln or "Tapping" in ln or "feed" in ln or "■" in ln or "Back" in ln or "read" in ln))
        return (*result, out)

    f, args, out, s, text = lost_run("swipe 3 opens a post, Back brings the feed back", count=8, camera="",
                                     phone=dict(reader=True, tap_swipes={3}))
    kinds = [k for k in ["before"] + [str(i) for i in range(1, 9)]]
    check(s["swipes_done"] == 8 and not s["lost"], "all 8 swipes driven")
    check(PHONE.back_taps == 1 and PHONE.taps_in_feed == 0 and PHONE.screen == "feed", f"one tap on Back, none while the feed was showing ({PHONE.back_taps} taps)")
    check(s["returns"] == [{"photo": 3, "taps": 1, "result": "feed"}], f"recorded: {s['returns']}")
    check(PHONE.scrolled == 5 and PHONE.away_drags == 2, f"the feed scrolled 5 times: not on the swipe that tapped, nor on the "
          f"{PHONE.away_drags} that went into the opened post before the alarm came ({PHONE.scrolled})")
    check(len(list(out.glob("[0-9][0-9][0-9].jpg"))) == 10 and (out / "overview.jpg").exists(), "10 photos: before, 8 swipes, one after the tap on Back")
    sent = np.array(f.sent)
    check(entries_into(sent, P["back_touch"]) == 1 and entries_into(sent, P["back_hover"]) == 2, "the tap goes down and up above the Back arrow")
    check("Back gesture active" in text and "Photo 003 shows no feed" in text and "Back in the feed" in text, "said in plain words what happened")
    check("Waiting for the reading of photo 005" in text, "nothing tapped on old news: first the newest photo (005) had to be read too")
    check("Left the feed: 1 times, 1 tap on Back." in text, "summed up at the end")

    f, args, out, s, text = lost_run("the first two taps on Back do nothing", count=6, camera="",
                                     phone=dict(reader=True, tap_swipes={2}, back_fails=2))
    check(PHONE.back_taps == 3 and s["returns"][0]["taps"] == 3 and s["returns"][0]["result"] == "feed" and s["swipes_done"] == 6,
          f"three taps, then back in the feed and on with the run: {s['returns']}")

    f, args, out, s, text = lost_run("Back never helps", count=6, camera="", phone=dict(reader=True, tap_swipes={2}, back_fails=99))
    sent = np.array(f.sent)
    check(s["lost"] and PHONE.back_taps == 3 and s["swipes_done"] < 6, f"gives up after 3 taps: {s['swipes_done']} of 6 swipes driven")
    check("still shows no feed" in text and np.abs(sent[-1] - REST - SAG).max() < 0.5, "says so and brings the arm back to where it started")
    check((out / "summary.json").exists() and (out / "overview.jpg").exists(), "results so far written")

    f, args, out, s, text = lost_run("the opened post closes by itself with the next swipe", count=6, camera="",
                                     phone=dict(reader=True, tap_swipes={2}, heals_after=1))
    check(PHONE.back_taps == 0 and PHONE.taps_in_feed == 0, "no tap on Back: by the time the alarm came, the newest photo showed the feed again")
    check(s["returns"] == [{"photo": 2, "taps": 0, "result": "feed by itself"}] and s["swipes_done"] == 6, f"recorded as a false alarm: {s['returns']}")

    f, args, out, s, text = lost_run("the reader stops reading after photo 2", count=5, camera="", read_wait_s=2.0,
                                     phone=dict(reader=True, tap_swipes={2}, reads_until=2))
    check(PHONE.back_taps == 0 and s["swipes_done"] == 5 and s["returns"] == [{"photo": 2, "taps": 0, "result": "unread"}],
          f"newest photo never read: no tap, run goes on: {s['returns']}")
    check(text.count("Waiting for the reading") == 1, "and it does not wait again for the same old alarm")

    probe, _, _, _ = test_run("no reader running: as before", count=5, camera="", phone=dict(tap_swipes={2}))
    ticks_plain = len(probe.sent)
    check(PHONE.back_taps == 0 and not list(sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1].glob("[0-9][0-9][0-9].json")), "nothing read, nothing tapped")
    f, args, out, s, text = lost_run("--no-back", count=5, camera="", no_back=True, phone=dict(reader=True, tap_swipes={2}))
    check(PHONE.back_taps == 0 and len(f.sent) == ticks_plain and "Back gesture active" not in text, "--no-back: the run is tick for tick the one without a reader")
    f, args, out, s, text = lost_run("gesture without a back pose", name="nurfoto", count=5, camera="", phone=dict(reader=True, tap_swipes={2}))
    check(PHONE.back_taps == 0 and s["swipes_done"] == 5 and s["returns"] == [] and "Back gesture active" not in text, "no back pose taught: nothing changes")

    # --- Ctrl+C in the middle of a drag
    probe, _, _, _ = test_run("probe: when is the stylus on the glass", count=2)
    glass = np.array(probe.sent)[:, 1] + SAG[1] >= SURFACE_LIFT
    starts = np.nonzero(glass[1:] & ~glass[:-1])[0] + 1
    ends = np.nonzero(~glass[1:] & glass[:-1])[0] + 1
    stop_at = int((starts[1] + ends[1]) // 2)               # middle of the second contact
    f, args, out, s = test_run("Ctrl+C during the 2nd drag", count=5, stop_at=stop_at)
    sent = np.array(f.sent)
    check(f.drags <= 2, f"stopped early ({f.drags} drags)")
    check(np.abs(sent[-1] - REST - SAG).max() < 0.5, "after Ctrl+C the arm is commanded back to where it started")
    after = sent[stop_at - 1:]
    on_glass = after[:, 1] + SAG[1] >= SURFACE_LIFT
    first_free = int(np.argmax(~on_glass)) if (~on_glass).any() else -1
    check(on_glass[0], "(the stop really came while the stylus was on the glass)")
    check(0 <= first_free <= 20, f"stylus leaves the glass within {first_free} ticks of Ctrl+C")
    check(not on_glass[first_free:].any(), "and never touches down again")
    check(entries_into(after, P["park"]) == 1, "the way back leads through the park pose")

    # --- camera tool on its own
    print("\n=== camera_shot ===")
    import importlib
    importlib.reload(camera_shot)           # undo the fake open_camera
    sample = """[AVFoundation indev @ 0x1] Selected video size (2x2) is not supported by the device.
[AVFoundation indev @ 0x1] Supported modes:
[AVFoundation indev @ 0x1]   640x480@[30.000030 30.000030]fps
[AVFoundation indev @ 0x1]   1280x720@[5.000000 30.000030]fps
[AVFoundation indev @ 0x1]   1280x720@[60.000240 60.000240]fps
[AVFoundation indev @ 0x1]   1920x1080@[30.000030 30.000030]fps
[in#0 @ 0x2] Error opening input: Invalid argument"""
    modes = camera_shot.parse_modes(sample)
    check(modes[0][:2] == (1920, 1080) and (1280, 720, 60.00024) in modes and len(modes) == 3,
          f"modes parsed from ffmpeg's listing, largest first: {modes}")
    check(camera_shot.parse_modes("garbage") == [], "unreadable listing gives no modes")
    cams = camera_shot.system_cameras()
    print("  cameras macOS reports:", [(c["name"], c["usb"]) for c in cams])
    if any(c["usb"] for c in cams):
        picked = camera_shot.pick_camera(None)
        check(next(c for c in cams if c["name"] == picked)["usb"], f"default camera is a USB camera: {picked}")

    cam = camera_shot.Camera(["-re", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30"], (1280, 720), "ffmpeg test card")
    a1 = cam.fresh(); t1 = time.perf_counter(); a2 = cam.fresh(); t2 = time.perf_counter()
    check(a1.shape == (720, 1280, 3) and a1.dtype == np.uint8, f"real ffmpeg pipe delivers frames {a1.shape}")
    check(not np.array_equal(a1, a2), "fresh() returns a new frame each time (the test picture has a running clock)")
    check(0.05 < t2 - t1 < 0.6, f"fresh() waits {1000 * (t2 - t1):.0f} ms for a frame captured after the call")
    t0 = time.perf_counter()
    img, still = swipe.steady_photo(cam, 0, 0.8)
    check(not still and 0.8 <= time.perf_counter() - t0 < 1.6, f"steady_photo on a moving picture gives up after its time limit ({time.perf_counter() - t0:.1f} s)")
    cam.release()
    check(cam.proc.poll() is not None, "ffmpeg process ended on release()")
    cam = camera_shot.Camera(["-re", "-f", "lavfi", "-i", "smptebars=size=1280x720:rate=30"], (1280, 720), "ffmpeg-Standbild")
    t0 = time.perf_counter()
    img, still = swipe.steady_photo(cam, 90, 3.0)
    check(still and img.shape == (1280, 720, 3) and time.perf_counter() - t0 < 1.0, f"steady_photo on a still picture returns after two frames ({time.perf_counter() - t0:.2f} s), rotated")
    cam.release()
    try:
        camera_shot.Camera(["-f", "lavfi", "-i", "nonsense_source"], (64, 64), "broken")
        check(False, "broken source must raise")
    except RuntimeError as e:
        check(len(str(e)) > 0, f"broken source raises with ffmpeg's message: {str(e).splitlines()[-1][:70]}")

    camera_shot.OUT_DIR = TMP / "outputs" / "camera"
    camera_shot.open_camera = lambda name=None, size=None, opencv=None: camera_shot.Camera(
        ["-re", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30"], (1920, 1080), "ffmpeg test card 1920x1080")
    sys.argv = ["camera_shot.py", "--live", "1", "--rotate", "90"]
    camera_shot.main()
    shot = sorted(camera_shot.OUT_DIR.glob("photo_*.png"))[-1]
    img = cv2.imread(str(shot))
    check(img.shape[:2] == (1920, 1080), f"rotated photo saved at full size {img.shape[1]} x {img.shape[0]}")
    sharp, blurred = camera_shot.sharpness(img), camera_shot.sharpness(cv2.GaussianBlur(img, (0, 0), 2))
    check(sharp > 3 * blurred, f"sharpness drops when the picture is blurred ({sharp:.0f} -> {blurred:.0f})")

    print(f"\n{'ALL OK' if check.failed == 0 else str(check.failed) + ' FAILED'}")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
