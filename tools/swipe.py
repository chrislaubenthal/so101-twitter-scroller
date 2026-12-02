"""Teach a touchscreen swipe with the leader arm and replay it with the follower.

The stylus is tied to the follower's fixed jaw. A swipe is not a recorded hand motion but a short
generated path between taught poses, so every repetition is identical and its length, speed
and pressure can be changed afterwards:

    park   arm beside the phone; every run starts and ends here
    hover  stylus about 1 cm above the start point
    start  stylus touching the start point
    end    stylus touching the end point (dragged there on the glass)
    photo  optional, for a camera that rides on the arm: camera above the phone, whole display in view
    back   optional: stylus on the Back arrow at the top left of an opened post

Between swipes the arm waits in the photo pose and the photo is taken there, once the picture
stands still. Without a photo pose (camera on a stand) it waits in the park pose instead, out of
the camera's view.

A swipe sometimes lands as a tap and opens a post. With a back pose, and with read_feed.py or
live_page.py reading the photos alongside, the arm notices: when a photo is read as "no feed", it
waits for the newest photo to be read, taps Back, and checks the next photo before it goes on.

The swipe lands on the glass while the stylus is already moving, slows to a full stop at the end of
the stroke, stands still, lets go of the tension that dragging has wound into the arm, and then lifts
straight up. A stylus that lands standing still is a tap to the phone and opens the post under it; one
that leaves the glass while it still moves, or springs forward as it lifts, flings the feed on.
(`--classic` sets the stylus down standing still; `--arc` is the earlier fly-through arc.)

The poses are stored as the LEADER's positions, i.e. the commands the follower received, not where
it ended up: on the glass the command lies a little "below" the surface, and that difference is the
contact force. Replaying the commands with the same P gain reproduces the same force.

Layout: put the phone crosswise in front of the arm, so the swipe is a rotation of the base joint
only. Height and pressure then stay constant by themselves; `run` detects this case and takes all
other joints from the start pose (hand-held end poses are never exactly level).

Usage:
    python tools/swipe.py teach                        # show the poses with the leader
    python tools/swipe.py teach --only photo           # show one pose again, keep the others
    python tools/swipe.py run --dry-run                # print the plan, arm stays off
    python tools/swipe.py run --count 5                # first try
    python tools/swipe.py run --count 50 --camera      # go/no-go test, one photo after every swipe

Tuning: --press 1.2 pushes 20 % deeper (0.9 lighter), --length 0.7 shortens the swipe and with it
how far the feed scrolls, --drag-s sets how long the stroke takes, --down-at from where on it the
stylus is down, --hold-s how long it stands before lifting, --back-off pulls it back a little first.
Ctrl+C lifts the stylus, parks the arm and returns it to where it started.
"""

import argparse
import collections
import json
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_shot  # noqa: E402
import rig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GESTURES_DIR = ROOT / "gestures"
OUT_DIR = ROOT / "outputs"
# The serial ports of the two arms: from the environment (SO101_FOLLOWER_PORT, SO101_LEADER_PORT), else from
# gestures/rig.json, where tools/setup.py notes them (`ls /dev/tty.usbmodem*` lists what is plugged in).
FOLLOWER_PORT = rig.port("follower")
LEADER_PORT = rig.port("leader")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINT_WORDS = ["base", "shoulder", "elbow", "wrist", "roll", "gripper"]
PAN, GRIPPER = 0, 5
LOAD = slice(1, 4)    # shoulder_lift, elbow_flex, wrist_flex: they carry the arm and press the stylus down
CONTROL_HZ = 50
GLIDE_S = 3.0         # between the pose the arm was found in and the park pose
SOFT_START_S = 1.5    # teach: blend from where the follower is to where the leader is
FREE_SPEED = 120.0    # deg/s, peak joint speed through the air; moves take longer rather than exceed it
POSES = ["park", "hover", "start", "end"]
PHOTO = "photo"       # optional pose, for a camera that rides on the arm
BACK = "back"         # optional pose: the stylus on the Back arrow, to get out of a post that a swipe opened
OPTIONAL = [PHOTO, BACK]
POSE_WORDS = {"park": "park", "hover": "hover", "start": "start", "end": "end", "photo": PHOTO,
              "back": BACK, "return": BACK}
PROMPTS = {
    "park": ("PARK", ["Arm beside the iPhone, stylus about 5 cm above the table.",
                      "If the camera stands on a tripod: so that the arm does not hide the display."]),
    "hover": ("HOVER", ["Stylus about 1 cm above the starting point: the lower third of the display,",
                        "at least 2 cm above its lower edge."]),
    "start": ("START", ["Lower it straight down until the stylus sits on the glass and the rubber tip gives a little."]),
    "end": ("END", ["Drag it, still on the glass, into the upper third (the feed scrolls along) and stop there.",
                    "Do not lift off."]),
    PHOTO: ("PHOTO", ["Camera on the arm above the iPhone: the whole display in the picture.",
                      "The tip of the stylus stays at least 1 cm above the glass, best beside the display.",
                      "If the camera stands on a tripod: x and Enter, then there is no photo pose."]),
    BACK: ("BACK", ["For the return to the feed: open a post on the iPhone, then set the stylus onto the",
                    "Back arrow at the top left, sitting on the glass as at START (this closes the post).",
                    "Without a Back gesture: x and Enter."]),
}
SKIPPED = {PHOTO: "no photo pose: photos are taken in the park pose.", BACK: "no Back gesture."}
TAG = {"glide": 0, "approach": 1, "set_down": 2, "settle": 3, "drag": 4, "hold": 5, "lift": 6,
       "return": 7, "park": 8, "hover": 9, "photo": 10, "tap": 11}
HOVER_S = 0.15        # rest above the start point: the arm catches up with its command before it descends
ARCH = 1.2            # the way through the air between the rest pose and a spot over the glass rises by this much of
#                       the taught lowering at its middle. The straight way is not safe: the shoulder trails its
#                       command by a fifth of a second, the stylus sinks on the way and grazes the glass. A stylus
#                       that is not earthed gets away with that; an earthed one is seen at the lightest touch.
SHRINK = 4            # photos are compared at a quarter of their resolution
CHANGE_LEVEL = 25     # grey levels (of 255) a pixel must differ to count as changed
COARSE_SHRINK = 8     # camera on the arm: it comes back to the photo pose only within a few pixels, so
COARSE_BLUR = 10      #   photos are blurred (sigma in pixels) and compared more coarsely; text lines even out
STILL_FRACTION = 0.01  # two consecutive frames differing in fewer pixels than this: the picture stands still
TILE = 320            # longer side of one picture in the overview sheet


class Stopped(Exception):
    """Ctrl+C: the caller lifts the stylus and brings the arm back."""


class Lost(Exception):
    """The screen has left the feed and tapping Back did not bring it back."""


def smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def glide(u: float) -> float:
    """How far along the stroke the stylus is at time fraction u: off quickly, fastest after a quarter of
    the time, then slower and slower. At u = 0.8 it has covered 99 % and is almost at rest."""
    u = min(1.0, max(0.0, u))
    return 1.0 - (1.0 - u) ** 4 * (1.0 + 4.0 * u)


def dip(u: float, down_at: float, up_at: float) -> float:
    """How far the stylus is lowered at time fraction u: 0 = hovering, 1 = down. It is down from down_at to up_at."""
    if u < down_at:
        return smoothstep(u / down_at)
    if u > up_at:
        return smoothstep((1.0 - u) / (1.0 - up_at))
    return 1.0


def as_action(q) -> dict:
    return {f"{j}.pos": float(v) for j, v in zip(JOINTS, q)}


def read_pose(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)


def fmt(q) -> str:
    return " ".join(f"{v:8.1f}" for v in q)


def rel(path: Path) -> str:
    """Path relative to the repository if it lies inside it."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def air_seconds(a, b, minimum: float) -> float:
    """Duration of a smoothstep move from a to b that stays below FREE_SPEED (its peak is 1.5x the mean)."""
    return max(minimum, 1.5 * float(np.abs(np.asarray(b) - np.asarray(a)).max()) / FREE_SPEED)


def is_base_swipe(stroke) -> bool:
    """The swipe is essentially a rotation of the base joint (phone lying crosswise)."""
    return abs(stroke[PAN]) >= 5.0 and float(np.abs(stroke[LOAD]).max()) <= 4.0


# ----------------------------------------------------------------------------- teach
class Teleop(threading.Thread):
    """Leader -> follower at CONTROL_HZ; keeps the last second of (command, follower position)."""

    def __init__(self, leader, follower):
        super().__init__(daemon=True)
        self.leader, self.follower = leader, follower
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.buf = collections.deque(maxlen=CONTROL_HZ)
        self.error: Exception | None = None

    def run(self):
        try:
            first = read_pose(self.follower)
            t_start = time.perf_counter()
            while not self.stop_flag.is_set():
                t0 = time.perf_counter()
                action = self.leader.get_action()
                cmd = np.array([float(action[f"{j}.pos"]) for j in JOINTS])
                u = (t0 - t_start) / SOFT_START_S
                if u < 1.0:  # no jump at the start, whatever pose the leader is in
                    cmd = first + smoothstep(u) * (cmd - first)
                self.follower.send_action(as_action(cmd))
                actual = read_pose(self.follower)
                with self.lock:
                    self.buf.append((cmd, actual))
                time.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.perf_counter() - t0)))
        except Exception as e:  # surfaced in the main thread
            self.error = e

    def snapshot(self, seconds: float = 0.4):
        """Median command and follower position over the last `seconds`, and how much the command moved."""
        with self.lock:
            rows = list(self.buf)[-int(seconds * CONTROL_HZ):]
        if not rows:
            raise RuntimeError("The teleoperation delivers no data.")
        cmd = np.array([r[0] for r in rows])
        actual = np.array([r[1] for r in rows])
        return np.median(cmd, axis=0), np.median(actual, axis=0), float((cmd.max(axis=0) - cmd.min(axis=0)).max())


def describe_gesture(cmd: dict, actual: dict | None = None) -> list[str]:
    """What the taught poses amount to, in words (used after teaching and before every run)."""
    stroke = cmd["end"] - cmd["start"]
    down = cmd["start"] - cmd["hover"]
    lines = []
    if is_base_swipe(stroke):
        lines.append(f"Swipe: the base turns by {stroke[PAN]:+.1f} degrees. The other joints (up to "
                     f"{np.abs(stroke[LOAD]).max():.1f} degrees different at the end) are taken from the start.")
    else:
        parts = ", ".join(f"{JOINT_WORDS[j]} {stroke[j]:+.1f}" for j in range(4))
        lines.append(f"Swipe: several joints move ({parts} degrees). In between the arm drives straight in\n"
                     "       joint angles, so the tip can lift off or press harder in the middle.\n"
                     "       Steadier: put the iPhone crosswise in front of the arm, then only the base turns.")
    lines.append("Lowering from hover to start: "
                 + ", ".join(f"{JOINT_WORDS[j]} {down[j]:+.1f}" for j in range(1, 4)) + " degrees.")
    if float(np.abs(down[LOAD]).max()) < 0.8:
        lines.append("Note: hover and start lie almost at the same place. The stylus then hardly lifts off -> teach again.")
    if actual is not None:
        sag = cmd["hover"] - actual["hover"]  # how far the arm hangs below its command in free air
        push = [float(np.abs((cmd[k] - actual[k] - sag)[LOAD]).sum()) for k in ("start", "end")]
        lines.append(f"Pressure: start {push[0]:.1f}, end {push[1]:.1f} degrees (command minus position, compared with "
                     "hovering freely, over shoulder, elbow, wrist; 0 = no force).")
    return lines + pose_notes(cmd)


def pose_notes(cmd: dict) -> list[str]:
    """What the optional poses add to the run."""
    notes = ["Photo pose: between the swipes the arm waits above the iPhone, the photo is taken there." if PHOTO in cmd
             else "No photo pose: the arm waits in the park pose, the camera stands on a tripod."]
    if BACK in cmd:
        notes.append("Back gesture: if a photo that was read shows no feed, the stylus taps Back.")
    return notes


def prompt_text(key: str, k: int, n: int) -> str:
    title, lines = PROMPTS[key]
    head = f"{k}/{n} {title}  "
    return head + ("\n" + " " * len(head)).join(lines)


def ask_pose(teleop, text: str, skippable: bool):
    """Wait for Enter; return (command, follower position) as held at that moment, or None if the pose was skipped."""
    for attempt in range(3):
        answer = input(f"\n{text}\n  Enter ... ")
        if teleop.error:
            raise teleop.error
        if skippable and answer.strip().lower() == "x":
            return None
        cmd, actual, jitter = teleop.snapshot()
        if jitter <= 1.0 or attempt == 2:
            return cmd, actual
        print(f"  The leader was still moving ({jitter:.1f} degrees in 0.4 s). Hold it still, then Enter again.")


def teach(args):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    only = [POSE_WORDS[name] for name in args.only] if args.only else None
    old = load_gesture(args.name) if only else None  # --only: every other pose stays as stored
    if old and args.p_gain not in (None, old["p_gain"]):
        raise SystemExit(f"The gesture was taught with P gain {old['p_gain']}. Single poses can only be taught again with "
                         "the same value (leave out --p-gain), or height and pressure no longer fit together.")
    p_gain = old["p_gain"] if old else (16 if args.p_gain is None else args.p_gain)
    wanted = [k for k in POSES + OPTIONAL if only is None or k in only]
    cmd = {k: np.array(v["cmd"], dtype=float) for k, v in old["poses"].items()} if old else {}
    actual = {k: np.array(v["actual"], dtype=float) for k, v in old["poses"].items()} if old else {}

    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id="leader"))
    follower = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", position_p_coefficient=p_gain))
    leader.connect()
    follower.connect()
    teleop = Teleop(leader, follower)
    teleop.start()
    try:
        print("\nTeleoperation is running: the follower follows the leader (gently for the first seconds).")
        print("Hold the leader still for every pose, then press Enter." if len(wanted) > 1
              else "Hold the leader still, then press Enter.")
        for i, key in enumerate(wanted, 1):
            shown = ask_pose(teleop, prompt_text(key, i, len(wanted)), skippable=key in OPTIONAL)
            if shown is None:
                cmd.pop(key, None), actual.pop(key, None)
                print(f"  – {SKIPPED[key]}")
                continue
            cmd[key], actual[key] = shown
            print(f"  ✔ {key:5s} {fmt(cmd[key])}")

        GESTURES_DIR.mkdir(exist_ok=True)
        out = GESTURES_DIR / f"{args.name}.json"
        if out.exists():
            out.replace(out.with_name(f"{args.name}.prev.json"))
        out.write_text(json.dumps({
            "name": args.name,
            "taught": datetime.now().isoformat(timespec="seconds"),
            "joints": JOINTS,
            "p_gain": p_gain,
            "poses": {k: {"cmd": np.round(cmd[k], 2).tolist(), "actual": np.round(actual[k], 2).tolist()}
                      for k in POSES + OPTIONAL if k in cmd},
        }, indent=1))
        print(f"\nSaved: {rel(out)}")
        for line in describe_gesture(cmd, actual):
            print(line)
        print("Next: ./venv_so101/bin/python tools/swipe.py run --count 5"
              + (" --camera" if PHOTO in cmd else "") + ("" if args.name == "swipe" else f" --name {args.name}"))
        input("\nLift the stylus, bring the leader back to its rest position, then Enter to finish ... ")
        if teleop.error:
            raise teleop.error
    finally:
        teleop.stop_flag.set()
        teleop.join(timeout=2)
        leader.disconnect()
        follower.disconnect()


# ----------------------------------------------------------------------------- path
def load_gesture(name: str) -> dict:
    path = GESTURES_DIR / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"{rel(path)} is missing. Teach it first: ./venv_so101/bin/python tools/swipe.py teach")
    return json.loads(path.read_text())


def build_path(gesture: dict, press: float, length: float, full_pose: bool, reach: float = 0.0,
               press_start: float | None = None, offset=None):
    """Key poses of one swipe: park, rest, hover_a, touch_a, touch_b, hover_b, and back_hover, back_touch if a
    back pose was taught. Returns (poses, base_only, stroke).

    `rest` is where the arm waits between swipes and where the photo is taken: the photo pose if the
    gesture has one (camera on the arm), otherwise the park pose (camera on a stand).
    `reach`: the stroke begins this much of its taught length earlier, on the taught line continued backwards
    (0.2: a fifth longer, starting lower on the display). It ends where it was taught to end.
    `press_start`: the press at the start of the stroke, if it is to differ from `press`, which then holds at its
    end. Measured on the test bench: the straight line between the taught poses lies deepest in the glass in the
    middle of the stroke, so with one light press for the whole way the stylus touches down only after the first
    third. Pressed more at the start, the stroke comes down onto the glass early, and while already moving.
    `offset`: joint degrees added to every pose of the stroke: the whole stroke moved sideways on the glass, by a
    joint motion that the test bench found to do that (bench.py line --offset).
    """
    cmd = {k: np.array(v["cmd"], dtype=float) for k, v in gesture["poses"].items()}
    grip = cmd["start"][GRIPPER]
    for q in cmd.values():
        q[GRIPPER] = grip  # the moving jaw has no part in the gesture; keep it where it was at the start
    stroke = cmd["end"] - cmd["start"]
    base_only = is_base_swipe(stroke) and not full_pose
    if base_only:
        stroke = np.where(np.arange(len(JOINTS)) == PAN, stroke, 0.0)
    down = cmd["start"] - cmd["hover"]
    if offset is not None:
        shift = np.zeros(len(JOINTS))
        shift[:len(offset)] = np.asarray(offset, dtype=float)
        shift[GRIPPER] = 0.0
        cmd["hover"] = cmd["hover"] + shift   # start and end follow below: both are built from the hover pose
    hover_a = cmd["hover"] - reach * stroke
    touch_a = hover_a + (press if press_start is None else press_start) * down  # press 1 = as taught, above 1 = further along the same direction
    P = {
        "park": cmd["park"],
        "rest": cmd.get(PHOTO, cmd["park"]),
        "hover_a": hover_a,
        "touch_a": touch_a,
        "touch_b": cmd["hover"] + press * down + length * stroke,
        "hover_b": cmd["hover"] + length * stroke,
        "down": down,                      # the taught lowering: one hover-to-glass
        "stroke": stroke,                  # the taught stroke: start-to-end
    }
    if BACK in cmd:  # a tap: down and up above the Back arrow, by the joint motion that lowers the stylus at the
        # start of the swipe. Always as deep as it was taught: --press tunes the drag, a tap has nothing to tune.
        P["back_touch"] = cmd[BACK]
        P["back_hover"] = cmd[BACK] - down
    return P, base_only, stroke


RELAX_S = 0.12        # letting go of the wind-up before the stylus lifts


def cycle(P: dict, a) -> list[tuple[str, str | None, float]]:
    """One swipe as (segment name, target pose, seconds). Every segment starts and ends at rest.

    Three forms. The default: the stylus lands on the glass already moving ("land"), slows to a full stop at
    the end of the stroke, stands still, lets go of the tension that dragging has wound into the arm ("relax"),
    and only then lifts, straight up. --classic sets down standing still instead. --arc is the earlier
    fly-through: one arc that leaves the glass while still moving (the feed then coasts on).
    """
    there = [("approach", "hover_a", air_seconds(P["rest"], P["hover_a"], a.approach_s)),
             ("hover", "hover_a", HOVER_S)]  # same starting point every time, whatever the lag of the approach
    back = [("return", "rest", air_seconds(P["hover_b"], P["rest"], a.approach_s))]
    stop = [("hold", None, a.hold_s)]  # the stylus must stand still before it lifts, or the feed coasts on
    if not getattr(a, "no_relax", False):
        stop += [("relax", None, RELAX_S)]
    stop += [("lift", None, a.up_s)]
    if getattr(a, "arc", False):
        return there + [("arc", None, a.drag_s)] + back
    if not a.classic:
        return there + [("land", None, a.drag_s)] + stop + back
    drag_s = a.drag_s * (1.0 + float(getattr(a, "reach", 0.0) or 0.0))   # a longer stroke at the same speed
    return there + [("set_down", "touch_a", a.down_s), ("settle", "touch_a", a.settle_s), ("drag", "touch_b", drag_s)] + stop + back


def relaxed(arm, stroke, back_off: float = 0.0) -> np.ndarray:
    """The command with the wind-up along the stroke taken out.

    Dragging the stylus over the glass winds the arm up like a spring: friction holds the tip back, the
    command runs ahead of it. When the stylus lifts, the spring lets go and the tip wipes on along the stroke.
    Pulling the command back to where the arm really is, along the stroke, lets the spring go while the stylus
    still stands on the glass. `back_off`: degrees further back than that.
    """
    stroke = np.asarray(stroke, dtype=float)
    size = float(np.linalg.norm(stroke[:5]))
    if size < 1e-6:
        return arm.q.copy()
    along = stroke[:5] / size
    ahead = float((arm.q[:5] - arm.meas[:5]) @ along)   # how far the command runs ahead of the arm, along the stroke
    cmd = arm.q.copy()
    cmd[:5] -= (max(0.0, ahead) + back_off) * along
    return cmd


def across(motion, stroke) -> np.ndarray:
    """`motion` without its part along the stroke.

    The lowering is taught by hand as the difference between two poses, and those are never exactly above
    one another: on the real arm the base joint turns 1.75 degrees between them, 8 mm at the tip, along the
    swipe. Lifting by the lowering reversed would wipe that far on. Lifting by what is left of it when the
    part along the stroke is taken out does not move the stylus along the swipe at all.
    """
    motion, stroke = np.asarray(motion, dtype=float).copy(), np.asarray(stroke, dtype=float)
    size = float(np.linalg.norm(stroke[:5]))
    if size > 1e-6:
        along = stroke[:5] / size
        motion[:5] -= (motion[:5] @ along) * along
    return motion


def lift_off(P: dict, depth, span, back: float | None) -> np.ndarray:
    """The joint motion that the stylus is lowered by, to be reversed when it lifts at the end of a stroke.

    The taught lowering is slanted, so lifting along it drags the tip over the glass while it leaves. `back` says
    how much of the taught stroke is taken back per lowering to make up for that: measured on the test bench
    (bench.py classic), where the page reports how the touch ends. None: the earlier rule, which takes out the part
    of the lowering that lies along the stroke in joint angles. On the glass that turned out to be too much: the
    stylus wiped back a little before it left.
    """
    if back is None:
        return across(depth, span)
    down = np.asarray(P["down"], dtype=float)
    lowerings = float(np.linalg.norm(np.asarray(depth)[:5]) / max(float(np.linalg.norm(down[:5])), 1e-9))
    return np.asarray(depth, dtype=float) + back * lowerings * np.asarray(P.get("stroke", span), dtype=float)


def landing_path(P: dict, a, share: float) -> np.ndarray:
    """The pose `share` of the way along the classic drag, when the stylus is to come down onto the glass while it
    already moves (--land-at).

    The drag runs along the taught line, from `reach` before the taught start to the taught end. How deep the stylus
    is pressed changes along the way: --press-start where the drag begins (little: the stylus hovers), --land-press
    at --land-at (a share of the taught stroke, 0 = the taught start, negative = before it), --press at the end, and
    evenly in between. So the stylus sinks through the glass on the way to --land-at, moving, and is then held just
    below the surface. (Set down standing still, it skates sideways while it presses, and the app takes that for a
    sideways swipe or a tap: measured on the test bench.)
    """
    reach = float(getattr(a, "reach", 0.0) or 0.0)
    stroke, down = np.asarray(P["stroke"], dtype=float), np.asarray(P["down"], dtype=float)
    hover = P["hover_a"] + reach * stroke
    length = float(np.linalg.norm((P["hover_b"] - hover)[:5]) / max(float(np.linalg.norm(stroke[:5])), 1e-9))
    s = -reach + share * (length + reach)
    profile = getattr(a, "profile", None)
    if profile:     # the press all along the stroke, as worked out from the glass that was felt along it
        press = float(np.interp(s, [q[0] for q in profile], [q[1] for q in profile]))
    else:
        first = a.press if getattr(a, "press_start", None) is None else a.press_start
        press = float(np.interp(s, [-reach, a.land_at, length], [first, a.land_press, a.press]))
    plumb = getattr(a, "plumb", None)
    if plumb is None:
        return hover + s * stroke + press * down
    # The taught lowering is slanted: pressing on along it after landing carries the tip sideways, and a touch that
    # sets out sideways is taken by whatever scrolls sideways under it (a gallery of pictures). `plumb` is a lowering
    # that the bench found to go straight down; everything below the height at which the stylus flies in follows it.
    level = float(getattr(a, "plumb_from", 0.0) or 0.0)
    straight = np.zeros(len(JOINTS))
    straight[:len(plumb)] = np.asarray(plumb, dtype=float)
    return hover + s * stroke + min(press, level) * down + max(0.0, press - level) * straight


def higher(profile: list, by: float) -> list:
    """The press profile of a stroke that lands `by` of the taught stroke later, that is higher up on the display:
    the flight in and the landing are moved, the end stays where it is."""
    points = [(float(x), float(v)) for x, v in profile]
    moved = [(min(x + by, 0.6), v) for x, v in points[:-1]] + [points[-1]]
    return [(round(x, 4), v) for x, v in moved]


def parse_profile(text: str) -> list:
    """ "-0.3:0.33,-0.09:0.66,1:0.42" as pairs of (share of the taught stroke, press), in the order of the stroke."""
    try:
        points = sorted((float(a), float(b)) for a, b in (item.split(":") for item in text.split(",") if item.strip()))
    except ValueError:
        raise SystemExit("--profile expects pairs PLACE:PRESS, separated by commas, e.g. -0.3:0.33,-0.09:0.66,1:0.42") from None
    if len(points) < 2 or points[0][0] > 0.0 or points[-1][0] < 0.5:
        raise SystemExit("--profile needs at least one point at the beginning (place 0 or before it) and one at the end of the swipe.")
    return points


def line_path(name: str) -> Path:
    return GESTURES_DIR / f"{name}.line.json"


def long_swipe(name: str) -> dict:
    """The long form of the taught swipe, as it was laid out and measured on the test bench (bench.py line, then
    bench.py classic --profile): {"profile": pairs of (share of the stroke, press), "lift_back": ...}."""
    path = line_path(name)
    found = json.loads(path.read_text()).get("long") if path.exists() else None
    if not found or not found.get("profile"):
        raise SystemExit(f"For --long the measured swipe is missing in {rel(path)}. First, on the bench: "
                         "./venv_so101/bin/python tools/bench.py line")
    return found


def press_profile(felt: list, land_at: float, reach: float, over: float = 0.15, clear: float = 0.22,
                  ramp: float = 0.10, grow: float = 0.25, first: float = 0.03) -> list:
    """How hard to press all along the taught stroke so that the stylus lands moving at `land_at` and is then held just
    under the surface: pairs of (share of the taught stroke, press).

    `felt`: where the glass was felt along the stroke (bench.py line): pairs of (share, press at first contact).
    Before the landing the stylus flies `clear` above the glass it will meet; over the last `ramp` of the way to
    `land_at` it sinks to `first` below the surface, so it goes through the surface quickly and moving; from there
    the press grows to `over` below the surface over the next `grow` of the stroke, gently, because pressing on is
    what makes the tip skate sideways.
    """
    xs = np.array([q[0] for q in felt], dtype=float)
    cs = np.array([q[1] for q in felt], dtype=float)
    order = np.argsort(xs)
    xs, cs = xs[order], cs[order]

    def glass(x: float) -> float:
        if x < xs[0] and len(xs) > 1:   # below the lowest spot that was felt: carry on as between the lowest two
            return float(cs[0] + (x - xs[0]) * (cs[1] - cs[0]) / (xs[1] - xs[0]))
        return float(np.interp(x, xs, cs))

    c_land = glass(land_at)
    points = [(-reach, c_land - clear), (land_at - ramp, c_land - clear), (land_at, c_land + first)]
    for x in sorted({land_at + grow, *[float(v) for v in xs if v > land_at + 0.02]}):
        deep = first + (over - first) * min(1.0, (x - land_at) / grow)
        points.append((float(x), glass(x) + deep))
    if points[-1][0] < 1.0:
        points.append((1.0, glass(1.0) + over))
    return [(round(float(x), 4), round(float(v), 4)) for x, v in points]


def long_profile(felt: list, start: float, clear: float = 0.22, land: float = 0.22, hold: float = 0.18,
                 end: float = 0.16) -> list:
    """The press all along the taught stroke for its long form, beginning at `start` (a share of the stroke; negative:
    before the taught start): pairs of (share of the stroke, press).

    `felt`: where the glass was felt along the stroke (bench.py line): pairs of (share, press at first contact).
    The shape is the one that worked on the arm, laid over the glass as it was felt: the stylus flies in `clear` of
    a lowering above the glass it is about to meet, comes down through the surface within a tenth of the stroke
    and on to `land` below it (a light contact flickers: the phone sees the stylus, loses it and sees it again,
    and every time is a tap to it), eases to `hold` below the surface, and runs out to `end` below it at the end
    of the stroke.
    """
    xs = np.array([q[0] for q in felt], dtype=float)
    cs = np.array([q[1] for q in felt], dtype=float)
    order = np.argsort(xs)
    xs, cs = xs[order], cs[order]

    def glass(x: float) -> float:
        if x < xs[0] and len(xs) > 1:   # below the lowest spot that was felt: carry on as between the lowest two
            return float(cs[0] + (x - xs[0]) * (cs[1] - cs[0]) / (xs[1] - xs[0]))
        return float(np.interp(x, xs, cs))

    start = min(0.0, float(start))
    fly = glass(start + 0.09) - clear   # the height of the flight in: above the glass where the stylus will cross it
    points = [(start, fly), (start + 0.03, fly), (start + 0.15, glass(start + 0.15) + land),
              (start + 0.25, glass(start + 0.25) + hold), (1.0, glass(1.0) + end)]
    return [(round(float(x), 4), round(float(v), 4)) for x, v in points]


def swipe_once(arm, P: dict, segs: list, a) -> None:
    """Drive one swipe: the segments of cycle(), from the rest pose and back to it."""
    span, depth = P["hover_b"] - P["hover_a"], P["touch_a"] - P["hover_a"]
    for name, target, seconds in segs:
        if name == "arc":  # one flowing arc that dips onto the glass; logged like the classic segments it replaces
            arm.contact = True
            arm.follow(lambda u: P["hover_a"] + glide(u) * span + dip(u, a.down_at, a.up_at) * depth, seconds,
                       lambda u: TAG["set_down"] if u < a.down_at else TAG["lift"] if u > a.up_at else TAG["drag"])
            arm.contact = False
        elif name == "land":  # the same arc, but it stays down: lands moving, comes to rest at the end of the stroke
            arm.contact = True
            arm.follow(lambda u: P["hover_a"] + glide(u) * span + smoothstep(u / a.down_at) * depth, seconds,
                       lambda u: TAG["set_down"] if u < a.down_at else TAG["drag"])
        elif name == "hold":
            arm.hold(seconds, TAG["hold"])
        elif name == "relax":
            arm.move(relaxed(arm, span, getattr(a, "back_off", 0.0)), seconds, TAG["hold"])
        elif name == "lift":  # up from wherever the stylus stands now
            arm.move(arm.q - lift_off(P, depth, span, getattr(a, "lift_back", None)), seconds, TAG["lift"])
            arm.contact = False
        elif name == "drag" and (getattr(a, "land_at", None) is not None or getattr(a, "profile", None)):   # lands on the way
            arm.contact = True
            arm.follow(lambda u: landing_path(P, a, smoothstep(u)), seconds, lambda u: TAG["drag"])
        elif name in ("approach", "return") and photo_rest(P):   # through the air, between the photo pose and the glass: in an arch
            if name == "approach":
                leave_rest(arm, P, TAG[name])
            arm.arc(P[target], seconds, TAG[name], -ARCH * P["down"])
        else:
            if name == "set_down":
                arm.contact = True
            arm.move(P[target], seconds, TAG[name])


LIFT_FIRST = 0.6      # leaving the photo pose, the stylus first rises this much of the lowering, on the spot, before it travels
LIFT_FIRST_S = 0.3    # ... in this time, and waits LIFT_WAIT_S for the shoulder, which trails its command, to arrive
LIFT_WAIT_S = 0.12


def leave_rest(arm, P: dict, tag: int, interruptible: bool = True) -> None:
    """Up and away from the photo pose: first straight up, only then sideways.

    In the photo pose the tip stands close over the glass. Setting out in an arch, the base joint turns at once
    while the shoulder, which has to lift the arm, trails its command by up to ten degrees (measured in a run in
    the app): the tip travels sideways before it has risen, and where the glass lies a little higher it touches.

    "In the photo pose" is where the arm was last settled for a photo (arm.rest_q, kept by tap_map.PhotoPose.enter).
    Settling steers by the measured angles and leaves the command two to three degrees beside P["rest"] (shoulder
    +2.5, elbow -2.4): against P["rest"] alone the arm never counted as standing in the photo pose, and until
    2 December 2026, 06:10, this lift never happened on the real arm (0 of 294 departures in the logs). Measured
    since: by the time the arm has travelled 2 degrees sideways it stands 0.49 of the lowering higher than it
    rested (before: 0.04), and it does not sag first.
    """
    if "down" not in P:
        return
    stands = (P["rest"], getattr(arm, "rest_q", None))   # the photo pose by command, and as settled for the last photo
    if not any(at is not None and float(np.abs(arm.q[:5] - at[:5]).max()) <= 0.5 for at in stands):
        return
    arm.move(arm.q - LIFT_FIRST * P["down"], LIFT_FIRST_S, tag, interruptible)
    arm.hold(LIFT_WAIT_S, tag, interruptible)


def photo_rest(P: dict) -> bool:
    """Does the arm rest in a photo pose, with the stylus close over the phone? (With a camera on a stand it rests in
    the park pose, away from the phone, and the straight way there is the taught one.)"""
    return "down" in P and float(np.abs(P["rest"] - P["park"]).max()) > 1.0


class Arm:
    """The follower: 50 Hz position commands along smooth paths, logging command against measurement."""

    def __init__(self, robot):
        self.robot = robot
        self.home = read_pose(robot)  # the pose the arm was found in; it returns there before torque goes off
        self.q = self.home.copy()     # last commanded pose
        self.rest_q = None            # the command at which the arm was last settled in the photo pose (tap_map.PhotoPose.enter)
        self.meas = self.home.copy()
        self.stop = False             # set by Ctrl+C
        self.contact = False          # the stylus may be on the glass
        self.swipe = 0
        self.read_errors = 0
        self.log: list[tuple] = []    # (t, swipe, tag, 6 x command, 6 x measured)
        self.t0 = time.perf_counter()

    def move(self, target, seconds: float, tag: int = 0, interruptible: bool = True):
        start = self.q.copy()
        target = np.asarray(target, dtype=float)
        self.follow(lambda u: start + smoothstep(u) * (target - start), seconds, lambda u: tag, interruptible)

    def arc(self, target, seconds: float, tag: int, over, interruptible: bool = True):
        """Like move, but by way of a bulge: halfway, the command is `over` (a joint offset) off the straight path."""
        start = self.q.copy()
        target, over = np.asarray(target, dtype=float), np.asarray(over, dtype=float)

        def pose_at(u: float):
            s = smoothstep(u)
            return start + s * (target - start) + 4.0 * s * (1.0 - s) * over

        self.follow(pose_at, seconds, lambda u: tag, interruptible)

    def follow(self, pose_at, seconds: float, tag_at, interruptible: bool = True):
        """Drive along a path: pose_at(u) is the pose and tag_at(u) the log tag at time fraction u, from 0 to 1."""
        n = max(1, round(seconds * CONTROL_HZ))
        for i in range(1, n + 1):
            if interruptible and self.stop:
                raise Stopped
            tick = time.perf_counter()
            self.q, tag = np.asarray(pose_at(i / n), dtype=float), tag_at(i / n)
            self.robot.send_action(as_action(self.q))
            try:
                self.meas = read_pose(self.robot)
                self.read_errors = 0
            except Exception:  # an occasional corrupted status packet must not drop the stylus on the phone
                self.read_errors += 1
                if self.read_errors > CONTROL_HZ:
                    raise
            self.log.append((tick - self.t0, self.swipe, tag, *self.q, *self.meas))
            time.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.perf_counter() - tick)))

    def hold(self, seconds: float, tag: int = 0, interruptible: bool = True):
        self.move(self.q, seconds, tag, interruptible)

    def measured(self, seconds: float = 0.2, tag: int = 0) -> np.ndarray:
        """The measured pose, averaged while the arm holds still."""
        i0 = len(self.log)
        self.hold(seconds, tag)
        return np.array(self.log[i0:], dtype=float)[:, 9:15].mean(axis=0)

    def settle(self, target, joints=(1, 2, 3, 4), tol: float = 0.2, max_s: float = 1.6, gain: float = 0.7, tag: int = 0) -> float:
        """Nudge the command until the *measured* angles of `joints` are those of `target`; returns what is left (degrees).

        The servos hold a pose only within a few degrees of their command: gravity and friction decide where
        exactly, and that depends on where the arm came from. Steering by the measured angles ends in the
        same place whatever the approach. The base joint is left out by default: it sticks and jumps, and is
        better brought in from one side.
        """
        joints = list(joints)
        target = np.asarray(target, dtype=float)
        start = self.q.copy()
        t_end = time.perf_counter() + max_s
        while True:
            self.hold(0.1, tag)
            error = target[joints] - self.meas[joints]
            if float(np.abs(error).max()) <= tol or time.perf_counter() > t_end:
                return float(np.abs(error).max())
            cmd = self.q.copy()
            cmd[joints] = np.clip(cmd[joints] + gain * error, start[joints] - 8.0, start[joints] + 8.0)
            self.move(cmd, 0.08, tag)


# ----------------------------------------------------------------------------- photos
def small_grey(img, coarse: bool = False) -> np.ndarray:
    """The photo small and grey, for comparing. `coarse` also blurs it, so a view shifted by a few pixels compares equal."""
    import cv2

    if coarse:
        img = cv2.GaussianBlur(img, (0, 0), COARSE_BLUR)
    k = COARSE_SHRINK if coarse else SHRINK
    small = cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)


def changed(a, b, shift_tolerant: bool = False) -> np.ndarray:
    """Where two small grey photos differ by more than CHANGE_LEVEL.

    `shift_tolerant`: a pixel counts only if it lies outside the range of its 3x3 neighbourhood in the
    other photo, so the same view shifted by up to one (coarse) pixel compares equal.
    """
    if not shift_tolerant:
        return np.abs(a - b) > CHANGE_LEVEL
    import cv2

    box = np.ones((3, 3), np.uint8)
    return np.maximum(cv2.erode(b, box) - a, a - cv2.dilate(b, box)) > CHANGE_LEVEL


def steady_photo(cam, rotate: int, max_s: float, stop=lambda: False):
    """A photo taken once the picture stands still, and whether it did.

    A camera on the arm swings for a moment after the arm arrives and its exposure follows the new
    view; an autofocus camera on a stand refocuses once the arm has left its view. Two consecutive
    frames that agree mean all of that is over. If the picture does not stand still within `max_s`
    (a video playing in the feed), the sharpest frame seen is returned.
    """
    prev = camera_shot.grab(cam, rotate)
    best, best_sharp = prev, camera_shot.sharpness(prev)
    t_end = time.perf_counter() + max_s
    while not stop():
        img = camera_shot.grab(cam, rotate)
        if float(changed(small_grey(img), small_grey(prev)).mean()) < STILL_FRACTION:
            return img, True
        sharp = camera_shot.sharpness(img)
        if sharp > best_sharp:
            best, best_sharp = img, sharp
        if time.perf_counter() > t_end:
            break
        prev = img
    return best, False


def judge(fractions, idle: float):
    """Which swipes probably did not move the picture: below the idle noise or far below the typical swipe."""
    f = np.asarray(fractions, dtype=float)
    floor = max(3 * idle, 0.002)
    typical = float(np.median(f)) if len(f) else 0.0
    return (f < floor) | (f < 0.2 * typical), floor, typical


def screen_box(masks, shape, shrink: int = SHRINK):
    """Full-resolution box (x0, y0, x1, y1) around what changed in at least a quarter of the swipes: the display."""
    import cv2

    if not masks:
        return None
    often = (np.sum(masks, axis=0) >= max(1, len(masks) / 4)).astype(np.uint8)
    often = cv2.morphologyEx(often, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(often)
    if len(xs) < 50:
        return None
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = np.percentile(ys, [1, 99])
    mx, my = 0.03 * (x1 - x0), 0.03 * (y1 - y0)  # the margins of a feed never change; add a little back
    return [max(0, int((x0 - mx) * shrink)), max(0, int((y0 - my) * shrink)),
            min(shape[1], int((x1 + 1 + mx) * shrink)), min(shape[0], int((y1 + 1 + my) * shrink))]


def contact_sheet(paths, labels, flagged, box, out: Path):
    """All photos side by side (cropped to the display if it was found), suspect swipes framed in red."""
    import cv2

    tiles = []
    for path, label, bad in zip(paths, labels, flagged):
        img = cv2.imread(str(path))
        if box:
            img = img[box[1]:box[3], box[0]:box[2]]
        k = TILE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        img = cv2.copyMakeBorder(img, 22, 3, 3, 3, cv2.BORDER_CONSTANT, value=(0, 0, 255) if bad else (40, 40, 40))
        cv2.putText(img, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    per_row = max(1, 1600 // tiles[0].shape[1])
    rows = []
    for i in range(0, len(tiles), per_row):
        row = tiles[i:i + per_row]
        row += [np.zeros_like(tiles[0])] * (per_row - len(row))
        rows.append(np.hstack(row))
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def shows_feed(photo: Path):
    """What read_feed.py made of this photo: True = a feed, False = something else, None = not read (yet)."""
    try:
        return json.loads(photo.with_suffix(".json").read_text()).get("screen") != "other"
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- report
def tracking_report(log) -> list[str]:
    """A few numbers from the log that explain most misses: lag, how the stylus lands and leaves, contact force."""
    L = np.asarray(log, dtype=float)
    if len(L) == 0:
        return []
    swipe, tag = L[:, 1].astype(int), L[:, 2].astype(int)
    cmd, meas = L[:, 3:9], L[:, 9:15]
    err = cmd - meas
    land, drag, hold, air = (tag == TAG[t] for t in ("set_down", "drag", "hold", "hover"))
    arc = drag.any() and not hold.any()  # the arc never stands still on the glass
    last = drag if arc else hold         # the rows just before the stylus leaves the glass

    def speed(rows):  # of the base over the last 0.1 s of these rows, in deg/s
        m = meas[rows, PAN]
        return abs(m[-1] - m[-6]) * CONTROL_HZ / 5 if len(m) >= 6 else None

    lines = []
    if drag.any():
        lines.append(f"  Base while dragging: position up to {np.abs(err[drag, PAN]).max():.1f} degrees behind the command.")
    landing, leaving, push = [], [], []
    for k in np.unique(swipe[last]):
        landing.append(speed(land & (swipe == k)))
        leaving.append(speed(last & (swipe == k)))
        free, touching = err[air & (swipe == k)], err[last & (swipe == k)]
        if len(free) >= 3 and len(touching) >= 3:
            push.append(touching[-3:, LOAD].mean(axis=0) - free[-3:, LOAD].mean(axis=0))
    landing, leaving = [v for v in landing if v is not None], [v for v in leaving if v is not None]
    if arc and landing:
        lines.append(f"  Base at touch-down: median {np.median(landing):.0f} deg/s (the stylus should land moving).")
    if leaving:
        lines.append(f"  Motion left in the base before lift-off: median {np.median(leaving):.1f}, at most {max(leaving):.1f} deg/s "
                     + ("(above ~5: a smaller --up-at or a longer --drag-s)." if arc else "(above ~2: lengthen --hold-s)."))
    if push:
        p = np.mean(push, axis=0)
        lines.append("  Pressure, as a guide (command minus position, compared with hovering freely): "
                     + ", ".join(f"{JOINT_WORDS[j + 1]} {p[j]:+.1f}" for j in range(3)) + " degrees.")
    return lines


# ----------------------------------------------------------------------------- run
def run(args):
    gesture = load_gesture(args.name)
    P, base_only, stroke = build_path(gesture, args.press, args.length, args.full_pose)
    if not 0.0 < args.down_at < args.up_at < 1.0:
        raise SystemExit("--down-at and --up-at must lie between 0 and 1, --down-at before --up-at.")
    segs = cycle(P, args)
    cycle_s = sum(s for _, _, s in segs) + args.pause_s
    p_gain = gesture["p_gain"] if args.p_gain is None else args.p_gain
    on_arm = PHOTO in gesture["poses"]  # the camera rides on the arm and looks at the phone from the photo pose
    with_camera = args.camera is not None or args.opencv is not None
    can_go_back = "back_touch" in P and with_camera and not args.no_back
    rest_tag = TAG["photo"] if on_arm else TAG["park"]

    print(f"\nGesture '{args.name}', taught {gesture['taught'].replace('T', ' ')}, P gain {p_gain}"
          + (f", press x{args.press:g}" if args.press != 1 else "")
          + (f", length x{args.length:g}" if args.length != 1 else ""))
    taught = {k: np.array(v["cmd"], dtype=float) for k, v in gesture["poses"].items()}
    for line in describe_gesture(taught)[:2] + pose_notes(taught):
        print(line)
    if is_base_swipe(taught["end"] - taught["start"]) and not base_only:
        print("--full-pose: all joints drive to the taught end pose.")
    if p_gain != gesture["p_gain"]:
        print(f"Note: taught with P gain {gesture['p_gain']}. With another value the arm sags differently, "
              "height and pressure change.")
    print("Sequence: " + " · ".join(f"{n} {s:.2f}" for n, _, s in segs)
          + f" · {'photo' if on_arm else 'park'} {args.pause_s:.2f}"
          f"  = {cycle_s:.1f} s per swipe, {args.count} swipes about {args.count * cycle_s / 60:.1f} min")
    if args.dry_run:
        print("\n" + " " * 10 + " ".join(f"{n:>10}" for n in JOINT_WORDS))
        for key in ("park", "rest", "hover_a", "touch_a", "touch_b", "hover_b", "back_hover", "back_touch"):
            if key in P and (key != "rest" or on_arm):
                print(f"{'photo' if key == 'rest' else key:10s}" + " ".join(f"{v:10.1f}" for v in P[key]))
        print("\n--dry-run: the arm stays off.")
        return

    cam = cv2 = None
    if with_camera:  # before the arm is switched on: this may fail
        import cv2

        cam = camera_shot.open_camera(
            args.camera or None, camera_shot.parse_size(args.size) if args.size else None, args.opencv
        )
        print(f"Camera: {cam.label}")
    elif on_arm:
        print("Without --camera no photos are taken; the arm goes to the photo pose all the same.")
    if can_go_back:
        print("Back gesture active. It needs the reading: live_page.py or read_feed.py --watch has to run alongside.")
    out = OUT_DIR / f"swipe_test_{datetime.now():%Y%m%d_%H%M%S}"

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=FOLLOWER_PORT, id="follower", position_p_coefficient=p_gain))
    robot.connect()
    photos, kinds, masks, fractions, restless, shape = [], [], [], [], [], None  # kinds: what each photo was taken after
    returns, cleared = [], -1  # returns to the feed; photos up to `cleared` are dealt with
    idle, done, reached_park, lost = 0.0, 0, False, False
    try:
        arm = Arm(robot)
        if not args.yes:
            input("\nEnter = go. The arm drives from its present pose into the park pose (is the way clear?) ... ")
        out.mkdir(parents=True, exist_ok=True)  # only now: stopping at the question leaves no empty folder

        def on_sigint(_sig, _frame):
            if arm.stop:  # second Ctrl+C: give up immediately
                raise KeyboardInterrupt
            arm.stop = True

        signal.signal(signal.SIGINT, on_sigint)

        def shoot(kind: str):
            nonlocal shape
            img, still = steady_photo(cam, args.rotate, args.steady_s, lambda: arm.stop)
            if not still:
                restless.append(len(photos))
            path = out / f"{len(photos):03d}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            photos.append(path)
            kinds.append(kind)
            shape = img.shape
            return small_grey(img, on_arm)

        def wait_for_reading(i: int):
            """Hold still until photo i has been read, but no longer than --read-wait-s. None = not read in time."""
            waited = 0.0
            while shows_feed(photos[i]) is None and waited < args.read_wait_s:
                arm.hold(0.25, rest_tag)
                waited += 0.25
            return shows_feed(photos[i])

        def tap_back():
            arm.move(P["back_hover"], air_seconds(arm.q, P["back_hover"], args.approach_s), TAG["approach"])
            arm.hold(HOVER_S, TAG["hover"])
            arm.contact = True
            arm.move(P["back_touch"], args.down_s, TAG["tap"])
            arm.hold(args.tap_s, TAG["tap"])
            arm.move(P["back_hover"], args.up_s, TAG["lift"])
            arm.contact = False
            arm.move(P["rest"], air_seconds(arm.q, P["rest"], args.approach_s), TAG["return"])

        def back_to_feed() -> bool:
            """Before a swipe: has the screen left the feed? Then tap Back until it shows the feed again.

            The reader is a few seconds behind, so the photo that raised the alarm may be old. Nothing
            is tapped on old news: first the newest photo must be read as "no feed" too. Tapping Back
            while the feed is showing would open the side menu.
            """
            nonlocal cleared, prev
            i, feed = next(((i, shows_feed(photos[i])) for i in range(len(photos) - 1, cleared, -1)
                            if shows_feed(photos[i]) is not None), (None, None))
            if feed is not False:
                cleared = cleared if i is None else i
                return True
            newest = len(photos) - 1
            print(f"Photo {i:03d} shows no feed.", flush=True)
            if i < newest:
                print(f"  Waiting for the reading of photo {newest:03d} ...", flush=True)
                feed = wait_for_reading(newest)
                if feed is not False:
                    cleared = newest if feed else i  # unread: this alarm is dropped, a newer one may follow
                    print("  Back in the feed by now, carrying on." if feed else "  Not read in time, carrying on without tapping.", flush=True)
                    returns.append({"photo": i, "taps": 0, "result": "feed by itself" if feed else "unread"})
                    return True
            for taps in range(1, args.back_tries + 1):
                print(f"  Tapping Back ({taps}/{args.back_tries}) ...", flush=True)
                tap_back()
                arm.hold(args.photo_delay, rest_tag)
                prev = shoot("back")
                feed = wait_for_reading(len(photos) - 1)
                cleared = len(photos) - 1
                if feed is not False:
                    print("  Back in the feed." if feed else "  The photo after it was not read in time, carrying on.", flush=True)
                    returns.append({"photo": i, "taps": taps, "result": "feed" if feed else "unread"})
                    return True
            returns.append({"photo": i, "taps": args.back_tries, "result": "lost"})
            return False

        try:
            arm.move(P["park"], air_seconds(arm.home, P["park"], GLIDE_S))
            reached_park = True
            if on_arm:  # reach the photo pose the way every later photo does: from the end of the stroke, lifted.
                # Where the arm settles depends a little on where it comes from, and its camera would see that.
                arm.move(P["hover_b"], air_seconds(P["park"], P["hover_b"], args.approach_s), TAG["approach"])
                arm.move(P["rest"], segs[-1][2], TAG["return"])
            prev = None
            if cam:  # photo 0 is the feed before the first swipe; a second one measures change without a swipe
                arm.hold(args.photo_delay, rest_tag)
                prev = shoot("before")
                arm.hold(0.5, rest_tag)
                idle = float(changed(small_grey(camera_shot.grab(cam, args.rotate), on_arm), prev, on_arm).mean())
                print(f"Change of the picture without a swipe: {100 * idle:.2f} %")
            print("Ctrl+C lifts the stylus and brings the arm back.\n")
            for k in range(1, args.count + 1):
                if can_go_back and not back_to_feed():
                    raise Lost
                arm.swipe = k
                swipe_once(arm, P, segs, args)
                done = k
                arm.hold(min(args.photo_delay, args.pause_s), rest_tag)
                note = ""
                if cam:
                    grey = shoot(str(k))
                    mask = changed(grey, prev, on_arm)
                    masks.append(mask)
                    fractions.append(float(mask.mean()))
                    prev = grey
                    note = f"   picture changed {100 * fractions[-1]:5.1f} %"
                print(f"Swipe {k:3d}/{args.count}{note}", flush=True)
                arm.hold(max(0.0, args.pause_s - args.photo_delay), rest_tag)
        except Stopped:
            print("\n■ Stopped: the stylus lifts off, the arm goes back.")
        except Lost:
            lost = True
            print(f"\n■ After {args.back_tries} taps on Back the iPhone still shows no feed. The arm goes back.")
        except camera_shot.CameraError as e:
            if arm.stop:  # Ctrl+C reaches the camera's ffmpeg too, so after a stop it is expected to be gone
                print("\n■ Stopped: the stylus lifts off, the arm goes back.")
            else:
                print(f"\n■ The camera failed: {e}\n  The arm goes back, the photos taken so far stay.")
        finally:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            if arm.contact:
                arm.move(arm.q + (P["hover_a"] - P["touch_a"]), 0.3, interruptible=False)
            elif photo_rest(P):   # the way home leaves the photo pose like every other way: up first (a park pose needs no lift)
                leave_rest(arm, P, TAG["glide"], interruptible=False)
            if reached_park:
                arm.move(P["park"], air_seconds(arm.q, P["park"], 0.0), interruptible=False)
            if float(np.abs(arm.q - arm.home).max()) > 0.5:
                print("Gliding back to the pose it started from ...")
                arm.move(arm.home, air_seconds(arm.q, arm.home, GLIDE_S), interruptible=False)
    finally:
        robot.disconnect()
        if cam is not None:
            cam.release()

    np.savez(out / "log.npz", data=np.asarray(arm.log, dtype=float),
             columns=["t", "swipe", "tag"] + [f"cmd_{j}" for j in JOINTS] + [f"meas_{j}" for j in JOINTS])
    summary = {
        "gesture": args.name, "taught": gesture["taught"], "p_gain": p_gain, "base_only": bool(base_only),
        "stroke_deg": np.round(stroke, 2).tolist(), "swipes_done": done, "cycle_s": round(cycle_s, 2),
        "photo_pose": on_arm, "returns": returns, "lost": lost,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
    }
    print(f"\n{done} of {args.count} swipes done.")
    if fractions:
        miss, floor, typical = judge(fractions, idle)
        suspects = [int(i) + 1 for i in np.nonzero(miss)[0]]
        box = screen_box([m for m, bad in zip(masks, miss) if not bad], shape, COARSE_SHRINK if on_arm else SHRINK)
        hits = len(fractions) - len(suspects)
        if typical < floor:
            print("The pictures hardly change: either the camera does not see the display, or hardly any swipe takes.")
        else:
            print(f"Picture changed after {hits} of {len(fractions)} swipes ({100 * hits / len(fractions):.0f} %)."
                  + (f" Suspected missed swipes: {', '.join(map(str, suspects))}." if suspects else ""))
            print("A changed picture does not yet mean that the feed scrolled properly (an accidental tap changes it too).")
        if box:
            print(f"Display in the picture: about {box[2] - box[0]} x {box[3] - box[1]} pixels.")
        share = {str(k + 1): (f, bool(bad)) for k, (f, bad) in enumerate(zip(fractions, miss))}  # by swipe number
        labels = [f"{kind}  {100 * share[kind][0]:.0f}%" if kind in share else kind for kind in kinds]
        contact_sheet(photos, labels, [kind in share and share[kind][1] for kind in kinds], box, out / "overview.jpg")
        print(f"Overview of all photos: {rel(out / 'overview.jpg')}")
        if restless:
            print(f"In {len(restless)} of {len(photos)} photos the picture did not stand still after {args.steady_s:g} s "
                  "(a video in the feed, or the arm still swings). The sharpest picture was taken each time.")
        summary.update(changed=np.round(fractions, 4).tolist(), idle_change=round(idle, 4), suspects=suspects,
                       screen_box=box, restless=restless)
    went_back = [r for r in returns if r["taps"]]
    if went_back:
        taps = sum(r["taps"] for r in went_back)
        print(f"Left the feed: {len(went_back)} times, {taps} {'tap' if taps == 1 else 'taps'} on Back"
              + (", the last time without success." if lost else "."))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    lines = tracking_report(arm.log)
    if lines:
        print("Measurements:")
        for line in lines:
            print(line)
    print(f"Log: {rel(out)}/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("teach", help="Teach the poses with the leader")
    t.add_argument("--name", default="swipe", help="Name of the gesture (default 'swipe')")
    t.add_argument("--p-gain", type=int, default=None, help="Stiffness of the motors (lerobot default 16)")
    t.add_argument("--only", nargs="+", choices=list(POSE_WORDS), metavar="POSE",
                   help="Teach only these poses again, the others stay: " + ", ".join(POSE_WORDS))
    t.set_defaults(func=teach)

    r = sub.add_parser("run", help="Play the gesture")
    r.add_argument("--name", default="swipe")
    r.add_argument("--count", type=int, default=5, help="Number of swipes (default 5)")
    r.add_argument("--press", type=float, default=1.0, help="Press: 1 = as taught, 1.2 = 20 %% deeper")
    r.add_argument("--length", type=float, default=1.0, help="Length of the swipe: 1 = as taught")
    r.add_argument("--drag-s", type=float, default=1.0, help="Duration of the swipe from hovering to the standstill at its end (s)")
    r.add_argument("--down-at", type=float, default=0.22, help="From this share of the swipe's time on the stylus is down (default 0.22)")
    r.add_argument("--up-at", type=float, default=0.80, help="Only --arc: from this share of its time on the stylus lifts off (default 0.80)")
    r.add_argument("--classic", action="store_true", help="Set down standing instead of in an arc; stopping and lifting off as usual")
    r.add_argument("--arc", action="store_true", help="The earlier arc: lifts off while the stylus still moves (the feed coasts on)")
    r.add_argument("--hold-s", type=float, default=0.3, help="Standstill at the end of the swipe before the stylus lifts off (s)")
    r.add_argument("--back-off", type=float, default=0.0,
                   help="Before lifting off, take back this many degrees against the direction of the swipe (on top of releasing the tension)")
    r.add_argument("--settle-s", type=float, default=0.1, help="Only --classic: pause after setting down (s)")
    r.add_argument("--down-s", type=float, default=0.25, help="Duration of setting down with --classic and in the tap on Back (s)")
    r.add_argument("--up-s", type=float, default=0.25, help="Duration of the lift-off with --classic and in the tap on Back (s)")
    r.add_argument("--approach-s", type=float, default=0.7, help="Minimum duration of the paths through the air, to the display and back (s)")
    r.add_argument("--pause-s", type=float, default=1.2, help="Waiting time between two swipes, in the photo or park pose (s)")
    r.add_argument("--photo-delay", type=float, default=0.6, help="Photo no earlier than this long after arriving there (s)")
    r.add_argument("--steady-s", type=float, default=1.5, help="Then wait at most this long for the picture to stand still (s)")
    r.add_argument("--tap-s", type=float, default=0.12, help="Back: the stylus sits on the Back arrow for this long (s)")
    r.add_argument("--back-tries", type=int, default=3, help="Back: at most this many taps, then the run ends")
    r.add_argument("--read-wait-s", type=float, default=12.0, help="Back: wait this long for the reading of a photo (s)")
    r.add_argument("--no-back", action="store_true", help="Do not use the Back gesture, even if it was taught")
    r.add_argument("--camera", nargs="?", const="", default=None, metavar="NAME",
                   help="After every swipe a photo with the USB camera (optional: part of the camera's name)")
    r.add_argument("--opencv", type=int, default=None, metavar="NUMBER", help="Fallback: photos through OpenCV camera NUMBER")
    r.add_argument("--size", default=None, help="Camera resolution (default: the camera's largest mode)")
    r.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270), help="Turn the photos clockwise")
    r.add_argument("--p-gain", type=int, default=None, help="Default: the value the gesture was taught with")
    r.add_argument("--full-pose", action="store_true", help="Drive all joints to the end pose even when only the base turns")
    r.add_argument("--yes", action="store_true", help="Start without asking")
    r.add_argument("--dry-run", action="store_true", help="Only show the plan, the arm stays off")
    r.set_defaults(func=run)

    args = p.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nCancelled.")


if __name__ == "__main__":
    main()
