"""Hardware-free test of tools/setup.py: the whole guided setup in the simulated world, from the first check to
the rehearsal. The arm, the camera and the phone are those of sim_world.py and test_feed.py; the tools run as they
are (bench.py and scroll.py in this process instead of in their own, with the options the simulated arm needs),
and the text recognition is the real one.

Also here: the parts the setup added to the tools (rig.py, swipe.long_profile, the bench's judgement of a long
swipe), each on its own.

Run:  <venv>/bin/python test_setup.py <repo>/tools <tmpdir>
"""

import builtins
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_feed as tf  # noqa: E402  (brings the simulated world, the page with its feed, and the tools)
from test_bench import CLOCK, SAG, TABLE, WORLD, bench, check, phone, sim, swipe, tap_map  # noqa: E402
import test_bench as tb  # noqa: E402

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
import rig  # noqa: E402
import scroll  # noqa: E402
import setup  # noqa: E402

sim.use_clock(setup)
# What the simulated arm needs to be told (its glass, its play and its speed are not those of the real one):
SIM = {"glass": ["--columns", "5", "--rows", "7", "--press", "0.2", "--deep", "0.45", "--firm", "0.3", "--check", "10", "--plumb-limit", "0.7"],
       "tune": ["--pool", "3", "--rounds", "1", "--taps", "3", "--final", "6"],
       "loop": ["--swipe-press", "0.15"]}
PORT_A, PORT_B = "/dev/tty.usbmodemA", "/dev/tty.usbmodemB"
setup.MARKS["register_px"] = 4.0   # the simulated camera comes back to the photo pose within 3 pixels, the real one within 1.5


class SimSetup(setup.Setup):
    """The setup with a scripted person and the tools run in this process."""

    def __init__(self, args, answers=()):
        super().__init__(args)
        self.answers, self.asked, self.ran, self.said_all = list(answers), [], [], []
        self.fail = None                    # a tool name: that tool "stops" with exit code 1

    def say(self, text=""):
        self.said_all.append(text)
        print(text, flush=True)

    def ask(self, text):
        self.asked.append(text)
        if "Unplug the USB cable of the FOLLOWER" in text:
            HARDWARE["ports"] = [PORT_B]
        elif "Plug it in again" in text:
            HARDWARE["ports"] = [PORT_A, PORT_B]
        if text.strip() == ">" or "diagonal" in text:
            return self.answers.pop(0) if self.answers else ""
        return ""

    def tool(self, argv):
        argv = self.command(argv)
        self.ran.append(" ".join(argv))
        name, rest = argv[0], argv[1:]
        if self.fail and self.fail in self.ran[-1]:
            return 1
        if (name, rest[0]) == ("swipe.py", "teach"):
            TABLE.place((255.0, 5.0), 4.0)
            sim.write_gesture(swipe)
            return 0
        if (name, rest[0]) == ("tap_map.py", "teach"):
            miss = np.random.default_rng(5).normal(0, 0.015, (9, 2))
            points = []
            for k in range(1, 10):
                cmd, uv = tb.ring_pose(k, TABLE, miss[k - 1])
                xy = PAGE.page_xy(uv)
                points.append({"cmd": np.round(cmd, 2).tolist(), "actual": np.round(cmd + SAG, 2).tolist(),
                               "page": [round(float(xy[0]), 1), round(float(xy[1]), 1)]})
            tap_map.save_raw("swipe", {"gesture": "swipe", "taught": "2026-11-30T23:29:29", "p_gain": 16, "points": points})
            return 0
        module = {"bench.py": bench, "scroll.py": scroll}[name]
        PAGE.feed = None                    # the real page builds its feed anew whenever a tool asks for it: so does this one
        if name == "scroll.py":             # "the X app": a timeline at its top
            link.show("feed", seed=9)
        old, sys.argv = sys.argv, [name, *rest, *(SIM.get(rest[0], []) if name == "bench.py" else [])]
        try:
            module.main()
            code = 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else int(bool(e.code))
            if e.code and not isinstance(e.code, int):
                print(e.code)
        finally:
            sys.argv = old
        CLOCK.now += 120
        return code


def options(*argv):
    return setup.build_parser().parse_args(["--yes", "--no-wait", "--port", "0", "--rehearsal-count", "3", *argv])


def quiet(fn):
    """Run fn and return (its result, what it printed)."""
    said, real = io.StringIO(), builtins.print

    def tee(*a, **k):
        if k.get("file") is None:
            said.write(" ".join(map(str, a)) + k.get("end", "\n"))
        real(*a, **k)

    builtins.print = tee
    try:
        return fn(), said.getvalue()
    finally:
        builtins.print = real


HARDWARE = {"ports": [PORT_A, PORT_B], "servos": 6, "calibrated": True, "photo": (720, 1280)}
setup.list_ports = lambda: list(HARDWARE["ports"])
setup.servo_report = lambda port: {"servos": HARDWARE["servos"], "volts": 12.1, "temp": 31}
setup.calibrated = lambda role: HARDWARE["calibrated"]
setup.camera_photo = lambda out: {"label": "Simulated camera", "width": HARDWARE["photo"][0], "height": HARDWARE["photo"][1], "sharpness": 100}

server = phone.Server(0)
PAGE = tf.FeedPage(server)
link = tb.SimLink(server, PAGE)
phone.Link = lambda port=0: link
WORLD.phone, WORLD.tick = PAGE, None
state_file = TMP / "gestures" / "setup.json"


def steps_done():
    return {k: v["passed"] for k, v in json.loads(state_file.read_text())["steps"].items()} if state_file.exists() else {}


# ----------------------------------------------------------------------------- the parts, each on its own
print("=== rig.py: one place for what belongs to a desk and a phone ===")
check(not rig.path().exists() and rig.phone() == rig.IPHONE_16_PRO and rig.rotate() == 90,
      "without a file the values are those of the iPhone 16 Pro, and the photo is turned by 90 degrees")
check(str(rig.path()).startswith(str(TMP)), "the tests read the rig of their own folder, never that of a real desk")
check(abs(rig.mm_per_pt([402, 874], diagonal_in=6.27) - 0.1657) < 0.0005 and abs(rig.mm_per_pt([402, 874], ppi=460, dpr=3) - 0.1657) < 0.0002
      and abs(rig.mm_per_pt([402, 874], width_mm=66.6) - 0.1657) < 0.0002,
      "millimetres per point from the diagonal, from pixels per inch, or from the width: the same for the iPhone 16 Pro")
rig.save({"phone": {"mm_per_pt": 0.2, "x_app": {"heart": 3}}})
check(rig.phone()["mm_per_pt"] == 0.2 and rig.phone()["x_app"]["heart"] == 3 and rig.phone()["x_app"]["row_first"] == 0.156
      and rig.phone()["screen_pt"] == [402, 874], "a file changes what it names and leaves the rest as it was")
rig.path().unlink()
check(tap_map.MM_PER_PT == 0.1657 and bench.MM_PER_PT == 0.1657, "the tools took their millimetres per point from there")

print("\n=== swipe.long_profile: the long swipe laid over the glass as it was felt ===")
flat = [(s, 0.60) for s in (1.0, 0.75, 0.5, 0.25, 0.0, -0.1, -0.2)]
prof = swipe.long_profile(flat, -0.3)
check([x for x, _ in prof] == [-0.3, -0.27, -0.15, -0.05, 1.0], f"flies in, comes down within a tenth of the stroke, eases, runs out: {prof}")
check(abs(prof[0][1] - 0.38) < 1e-6 and prof[0][1] == prof[1][1] and abs(prof[2][1] - 0.82) < 1e-6 and abs(prof[3][1] - 0.78) < 1e-6
      and abs(prof[4][1] - 0.76) < 1e-6, "0.22 of a lowering above the glass, then 0.22 below it, 0.18, and 0.16 at the end")
sloped = [(s, 0.60 - 0.2 * s) for s in (1.0, 0.5, 0.0, -0.1)]
prof = swipe.long_profile(sloped, -0.2)
check(abs(prof[2][1] - (0.60 + 0.2 * 0.05 + 0.22)) < 1e-6 and abs(prof[4][1] - (0.40 + 0.16)) < 1e-6, "on glass that is not level, the press follows it")
check(swipe.long_profile(flat, 0.2)[0][0] == 0.0, "it never sets out later than the taught start")
check(swipe.parse_profile(",".join(f"{x}:{v}" for x, v in swipe.long_profile(flat, -0.3))) == swipe.long_profile(flat, -0.3),
      "and it is a profile as bench.py classic --profile takes it")

print("\n=== bench: where a touch may begin, and when a long swipe is kept ===")
felt = [{"s": s, "y": 600.0 - 300.0 * s} for s in (1.0, 0.75, 0.5, 0.25, 0.0)]
got = bench.line_start(felt, floor=700.0, margin_pt=30.0)
check(abs(got["start"] - (-70.0 / 300.0)) < 1e-3 and got["pt_per_stroke"] == 300.0, f"the swipe may set out where it is still 30 points above the floor: {got['start']}")
check(bench.line_start(felt, floor=1000.0, margin_pt=30.0)["start"] == -bench.MAX_REACH, "but never further before the start than the line may be continued")
check(bench.line_start(felt, floor=600.0, margin_pt=30.0)["start"] == 0.0, "and not after the taught start")
row = {"start": [200, 690], "touches": 1, "opened": [], "side": False, "back_pt": 1.0, "dragged_pt": 400.0}
check(bench.long_faults([row] * 5, 720.0) == [], "five clean swipes are a long swipe to keep")
for change, word in (({"touches": 2}, "several touches"), ({"opened": ["detail"]}, "opened"), ({"side": True}, "sideways"),
                     ({"start": [200, 730]}, "below the height"), ({"back_pt": 12.0}, "wiped back")):
    faults = bench.long_faults([row] * 4 + [{**row, **change}], 720.0)
    check(len(faults) == 1 and word in faults[0], f"not kept: {faults[0] if faults else 'no fault found for ' + word}")
faults = bench.long_faults([{**row, "dragged_pt": 120.0}] * 5, 720.0)
check(len(faults) == 1 and "dragged only 120" in faults[0], f"not kept: {faults[0] if faults else 'no fault found for a short drag'}")
check("felt 2 of 2" in bench.long_faults([row] * 2, 720.0)[0] and "felt 4 of 5" in bench.long_faults([row] * 4 + [{"opened": []}], 720.0)[0],
      "nor with fewer than three swipes, or one the page did not feel")

# ----------------------------------------------------------------------------- the plan
print("\n=== setup.py --dry-run: the plan, and nothing else ===")
s = SimSetup(options("--dry-run"))
_, said = quiet(s.plan)
keys = [step.key for step in s.steps()]
check(keys == ["software", "arm", "camera", "page", "fix", "poses", "rings", "upright", "register", "map", "tune", "line", "long", "act", "rehearsal"],
      f"fifteen steps in order: {', '.join(keys)}")
check(all(f"[{k}]" in said for k in keys) and said.count("passes:") == len(keys) and "bench.py glass" in said and "scroll.py --count 3 --long --no-like" in said,
      "every step is named with what it runs and what counts as passed")
check(not s.ran and not s.asked and not state_file.exists(), "nothing was run, nobody was asked, nothing was noted")

# ----------------------------------------------------------------------------- the whole setup
print("\n=== the whole setup, from nothing ===")
s = SimSetup(options(), answers=["fixed", "app"])
code, said = quiet(s.run)
done = steps_done()
check(code == 0 and list(done) == keys and all(done.values()), f"all fifteen steps passed ({code}; {[k for k in keys if not done.get(k)] or 'none missing'})")
noted = json.loads(state_file.read_text())["steps"]
for key in keys:
    print(f"     {key:10s} {noted[key]['said']}" if key in noted else f"     {key:10s} -")
r = rig.stored()
check(r.get("follower_port") == PORT_A and r.get("leader_port") == PORT_B and any("FOLLOWER" in q for q in s.asked),
      "the follower is the port that vanished when its cable was pulled, the leader the other one")
check(r["phone"]["screen_pt"] == [402, 874] and r["phone"]["mm_per_pt"] == 0.1657 and r["phone"]["name"] == "iPhone 16 Pro" and not any("diagonal" in q for q in s.asked),
      "the page reported the screen of an iPhone 16 Pro: its millimetres are known, nobody is asked")
check(r.get("camera_rotate") == 0 and noted["upright"]["numbers"]["camera_rotate"] == 0,
      "the simulated camera delivers its picture upright: the words run to the right, the photo is turned by 0 degrees, and that is noted")
check((TMP / "gestures" / "swipe.photo.json").exists() and noted["register"]["numbers"]["rms_px"] <= setup.MARKS["register_px"],
      f"the photo registration is stored ({noted['register']['numbers']['rms_px']:.2f} pixels left)")
m = tap_map.TapMap.load("swipe")
check(m.normals is not None and m.data.get("display") and noted["map"]["numbers"]["check"]["reported"] >= 9,
      f"the map comes from the bench and holds the outline of the display ({noted['map']['said']})")
check(noted["tune"]["numbers"]["taps"] == 30 and noted["tune"]["numbers"]["reported"] >= 26, f"30 taps counted after the tuning: {noted['tune']['said']}")
line_file = json.loads(swipe.line_path("swipe").read_text())
auto, long = line_file["auto"], line_file["long"]
check(-bench.MAX_REACH <= auto["start"] < -0.1 and sum(q["s"] < -0.02 for q in line_file["felt"]) >= 2 and all(q["y"] <= auto["floor_y"] for q in line_file["felt"]),
      f"the line was felt before the taught start too, and nowhere below the height from which a touch may begin ({auto['floor_y']:.0f} points)")
check(abs(auto["floor_y"] - (874.0 - 20.0 / 0.1657)) < 12.0, f"that height is 2 cm above the lower edge of the display as the photo showed it: {auto['floor_y']:.0f}")
check(long["profile"][0][0] == auto["start"] and long["lift_back"] == 0.1 and long["measured"]["swipes"] == 5 and long["measured"]["start"][1] <= auto["floor_y"],
      f"the long swipe was kept: it sets out at {long['profile'][0][0]}, lands at page height {long['measured']['start'][1]:.0f}, "
      f"drags {long['measured']['dragged_pt']:.0f} points")
check(swipe.long_swipe("swipe")["profile"] == long["profile"], "scroll.py --long finds it")
act = noted["act"]["numbers"]
check(act["swipes"] == 12 and act["ends_in"] == "home" and act["likes_meant"] >= 2 and act["likes_on_page"] == act["likes_meant"] and act["unlikes_on_page"] == 0,
      f"the whole act on the copy of the feed: {noted['act']['said']}")
check(noted["rehearsal"]["numbers"]["swipes"] == 3 and not noted["rehearsal"]["numbers"]["lost"] and any("--long --no-like" in c for c in s.ran),
      "the rehearsal ran with the long swipe and without likes, to its end")
check(not [e for e in PAGE.feed.taps if e[0] in ("like", "unlike")] and PAGE.feed.swipes >= 3, f"in the app nothing was liked: {PAGE.feed.taps}")
check("look.py" in said and "x_app" in said, "and it says how to check what the arm saw in the app")
order = [c.split()[0] + " " + c.split()[1] for c in s.ran]
check(order == ["swipe.py teach", "tap_map.py teach", "bench.py upright", "bench.py register", "bench.py glass", "bench.py tune", "bench.py taps",
                "bench.py line", "bench.py classic", "bench.py loop", "scroll.py --count"], f"the tools ran in this order: {order}")
check("The setup is complete" in said and "Likes are real and public" in said, "it ends with what to run from here on, and the reminder about likes")

print("\n=== started again: nothing is done twice ===")
s = SimSetup(options())
code, said = quiet(s.run)
check(code == 0 and not s.ran and not s.asked and said.count("✔") == len(keys), "every step is ticked off from the notes, no tool runs")
_, said = quiet(SimSetup(options("--status")).status)
check(said.count("✔") == len(keys) and "likes arrived" in said, "--status lists them with their numbers")

print("\n=== a step that fails says what to do, and the setup stops there ===")
HARDWARE["servos"] = 5
s = SimSetup(options("--only", "arm"))
code, said = quiet(s.run)
check(code == 1 and "5 of 6 servos answer" in said and "Power supply on" in said and steps_done()["arm"] is False, "five of six servos: not passed, with advice")
check(steps_done()["map"] is True, "what was passed before stays noted")
HARDWARE["servos"] = 6
HARDWARE["calibrated"] = False
code, said = quiet(SimSetup(options("--only", "arm")).run)
check(code == 1 and "lerobot-calibrate --robot.type=so101_follower" in said and PORT_A in said, "an arm without a calibration: the command that makes one is named")
HARDWARE["calibrated"] = True
code, said = quiet(SimSetup(options("--only", "arm")).run)
check(code == 0 and steps_done()["arm"] is True, "with the cause removed, the step passes")
HARDWARE["photo"] = (640, 480)
code, said = quiet(SimSetup(options("--only", "camera")).run)
check(code == 1 and "smaller than 1280 x 720" in said, "a camera picture that is too small is not accepted")
HARDWARE["photo"] = (720, 1280)
quiet(SimSetup(options("--only", "camera")).run)
PAGE.visible = False
code, said = quiet(SimSetup(options("--only", "upright")).run)
check(code == 1 and "not in front" in said and not any("bench.py" in t for t in said.splitlines() if t.startswith("$")),
      "with the page not in front, no bench command is started at all")
PAGE.visible = True
PAGE.sync()

print("\n=== upright: a camera that is mounted sideways, or upside down ===")
import camera_shot  # noqa: E402
import cv2  # noqa: E402

real_grab = camera_shot.grab
for mounted, how, want in ((90, cv2.ROTATE_90_CLOCKWISE, 270), (180, cv2.ROTATE_180, 180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE, 90)):
    camera_shot.grab = lambda cam, rotate=0, how=how: cv2.rotate(cam.fresh(), how)
    code, said = quiet(lambda: SimSetup(options()).tool(["bench.py", "upright", "--port", "0"]))
    check(code == 0 and rig.rotate() == want, f"a picture that arrives turned by {mounted} degrees: turn it by {rig.rotate()} to stand upright")
camera_shot.grab = real_grab
rig.save({"camera_rotate": 0})

print("\n=== --from: this step again, and everything after it ===")
s = SimSetup(options("--from", "line"))
s.fail = "bench.py line"
code, said = quiet(s.run)
done = steps_done()
check(code == 1 and done.get("line") is False and all(k not in done for k in ("long", "act", "rehearsal")) and done["tune"] is True,
      "the steps from there on are forgotten, the ones before stay; the bench stopping fails the step")
check("the bench stopped" in said and "setup.py" in said, "and the advice names the way on")
s = SimSetup(options(), answers=["no"])
s.fail = "bench.py classic"
code, said = quiet(s.run)
check(code == 1 and steps_done().get("line") is True and steps_done().get("long") is False and "still needs a person" in said and "--store-long" in said,
      "a long swipe that is not clean is said plainly: this is the step that still needs a person, and how")

print("\n=== another phone ===")
other = {"w": 412.0, "h": 784.0, "sw": 412, "sh": 915, "dpr": 2.625, "standalone": False, "top": 0, "bottom": 0}
real_geometry = link.geometry
link.geometry = lambda: dict(other)
s = SimSetup(options("--only", "page"), answers=["6,7"])
code, said = quiet(s.run)
p = rig.phone()
check(code == 0 and any("diagonal" in q for q in s.asked) and p["screen_pt"] == [412, 915] and abs(p["mm_per_pt"] - 6.7 * 25.4 / (412 ** 2 + 915 ** 2) ** 0.5) < 1e-4,
      f"a screen of another size: the diagonal is asked for, and the millimetres per point follow ({p['mm_per_pt']})")
check(131.0 in p["page_top_pt"] and 60.0 in p["page_top_pt"] and "measured on an iPhone 16 Pro" in said and p["x_app"]["row_first"] == 0.156,
      "the page may begin lower on this screen; the X app's places stay those of the iPhone 16 Pro, and that is said")
s = SimSetup(options("--only", "page", "--width-mm", "68.0"))
code, said = quiet(s.run)
check(code == 0 and not s.asked and abs(rig.phone()["mm_per_pt"] - 68.0 / 412) < 1e-4, "given on the command line, nobody is asked")
link.geometry = real_geometry

print("\n" + ("ALL OK" if not check.failed else f"{check.failed} FAILED"))
sys.exit(1 if check.failed else 0)
