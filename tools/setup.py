"""Set up your own arm and your own phone: a guided first run, from nothing to a rehearsal in the real app.

    python tools/setup.py              # goes on where it stopped
    python tools/setup.py --dry-run    # only prints the plan: every step, what it runs, what counts as passed
    python tools/setup.py --status     # what is done so far, with its numbers
    python tools/setup.py --from map   # this step again, and everything after it
    python tools/setup.py --only tune  # this step alone

The setup measures nothing itself. It chains the tools that are here: every step says what it is for, runs the
tool, and checks the result against a pass mark. What has passed is noted in gestures/setup.json, so the next
start goes on from there; what belongs to your desk and your phone (serial ports, how the photo has to be
turned, the size of the screen) goes into gestures/rig.json, where the other tools read it. A step that fails
says what to do and ends the setup: fix it and start again.

Two terminals stay open beside this one: the test page for the phone (tools/phone.py serve) and, if this
terminal may not use the camera, the camera service (tools/camera_shot.py --serve).

This has run in the simulated tests (tests/test_setup.py). It has not yet run from beginning to end on a real
arm: the tools it chains have, each on its own, on the one rig they were built on.
"""

import argparse
import glob
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone  # noqa: E402
import rig  # noqa: E402

PY = "./venv_so101/bin/python"     # how commands are shown; they are run with the Python that runs this
P_GAIN = 16
# The pass marks, in one place. Where a number was measured on the rig these tools were built on, it is given.
MARKS = {
    "camera_px": 1280 * 720,       # a picture at least this large (the camera there: 1280 x 720)
    "rings_reported": 7,           # of the nine places shown, the page reported at least this many
    "lowering_deg": 0.8,           # hover and start differ by at least this much in a joint that lifts
    "register_px": 2.5,            # what is left after the photo registration, rms (there: 1.2)
    "map_reported": 0.9,           # share of the map's check taps that the page reported (there: 14 of 14, 24 of 24)
    "map_miss_mm": 2.0,            # ... and how far beside their aim they landed on average (there: 1.2 to 1.4)
    "taps_reported": 0.85,         # after tuning: share of taps reported (there: 11 of 12; a short tap is now and then not felt)
    "taps_clean": 0.7,             # ... share that were one short touch in place (there: 10 of 12)
    "taps_miss_mm": 2.0,           # ... mean distance from the aim (there: 1.2)
    "taps_held_s": 0.30,           # ... mean time on the glass (there: 0.10; from about 0.5 s it is a long press)
    "act_likes": 0.6,              # the whole act on the copy of the feed: share of the likes meant that arrived (there: 5 of 7)
}


@dataclass
class Result:
    passed: bool
    said: str                       # one line: what was found
    numbers: dict = field(default_factory=dict)
    advice: str = ""                # what to do if it did not pass


@dataclass
class Step:
    key: str
    title: str
    minutes: str                    # roughly how long, and who is needed
    explain: str                    # what it is for
    runs: list                      # the commands it runs, as they would be typed
    mark: str                       # what counts as passed
    fn: object
    moves: bool = False             # the arm moves: ask before it starts
    resets: bool = False            # run again, it makes every later step void


# ----------------------------------------------------------------------------- what touches hardware (the tests replace these)
def list_ports() -> list[str]:
    return sorted(glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))


def servo_report(port: str) -> dict:
    """How many of the six servos answer on this bus, the lowest voltage and the highest temperature. Reads only."""
    import scservo_sdk as scs

    handler, packet = scs.PortHandler(port), scs.PacketHandler(0)
    if not handler.openPort():
        return {"servos": 0, "error": "the port cannot be opened (in use by another program, or not plugged in)"}
    try:
        handler.setBaudRate(1_000_000)
        found, volts, temps = 0, [], []
        for servo in range(1, 7):
            _, result, _ = packet.ping(handler, servo)
            if result != scs.COMM_SUCCESS:
                continue
            found += 1
            for address, into in ((62, volts), (63, temps)):
                value, ok, _ = packet.read1ByteTxRx(handler, servo, address)
                if ok == scs.COMM_SUCCESS:
                    into.append(value)
        return {"servos": found, "volts": min(volts) / 10 if volts else None, "temp": max(temps) if temps else None}
    finally:
        handler.closePort()


def calibrated(role: str) -> bool:
    """Has LeRobot a calibration for the arm with the id "follower" or "leader"?"""
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

    where = {"follower": ("robots", "so_follower"), "leader": ("teleoperators", "so_leader")}[role]
    return (Path(HF_LEROBOT_CALIBRATION) / where[0] / where[1] / f"{role}.json").is_file()


def camera_photo(out: Path) -> dict:
    """One photo as the tools get it (through the camera service if it runs): where it was saved, and how large it is."""
    import camera_shot
    import cv2

    cam = camera_shot.open_camera()
    try:
        img = camera_shot.grab(cam)
    finally:
        cam.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return {"label": cam.label, "width": int(img.shape[1]), "height": int(img.shape[0]), "sharpness": round(camera_shot.sharpness(img))}


# ----------------------------------------------------------------------------- the setup
class Setup:
    def __init__(self, args):
        self.args = args
        self.name = args.name
        self.started = time.time()

    # -- where things are (asked every time: the tests move them)
    @property
    def gestures(self) -> Path:
        return rig.path().parent

    @property
    def outputs(self) -> Path:
        import swipe

        return swipe.OUT_DIR

    def state_path(self) -> Path:
        return self.gestures / "setup.json"

    def state(self) -> dict:
        try:
            return json.loads(self.state_path().read_text())
        except (OSError, ValueError):
            return {"steps": {}}

    def note(self, key: str, result: Result | None):
        state = self.state()
        if result is None:
            state["steps"].pop(key, None)
        else:
            state["steps"][key] = {"passed": result.passed, "at": datetime.now().isoformat(timespec="seconds"),
                                   "said": result.said, "numbers": result.numbers}
        self.gestures.mkdir(parents=True, exist_ok=True)
        self.state_path().write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n")

    # -- talking and running (the tests replace ask and tool)
    def say(self, text: str = ""):
        print(text, flush=True)

    def ask(self, text: str) -> str:
        try:
            return input(text).strip()
        except EOFError:
            return ""

    def command(self, argv: list[str]) -> list[str]:
        return [argv[0], *argv[1:], *(["--name", self.name] if self.name != "swipe" else [])]

    def shown(self, argv: list[str]) -> str:
        return f"{PY} tools/" + " ".join(self.command(argv))

    def tool(self, argv: list[str]) -> int:
        """Run one of the tools in this terminal and return its exit code. Ctrl+C goes to the tool, which lifts the
        stylus and parks the arm; the setup then ends."""
        argv = self.command(argv)
        self.say(f"\n$ {PY} tools/{' '.join(argv)}")
        proc = subprocess.Popen([sys.executable, str(HERE / argv[0]), *argv[1:]])
        while True:
            try:
                return proc.wait()
            except KeyboardInterrupt:
                self.say("\n(Ctrl+C: waiting for the tool to bring the arm back ...)")
                self.interrupted = True

    def newest(self, pattern: str, since: float, holding: str = "") -> Path | None:
        """The newest folder in outputs/ of this pattern that was made after `since` (and holds this file)."""
        found = [p for p in self.outputs.glob(pattern) if p.is_dir() and p.stat().st_mtime >= since - 2 and (not holding or (p / holding).exists())]
        return max(found, key=lambda p: p.stat().st_mtime) if found else None

    def wait_for(self, ready, what: str, seconds: float = 600.0) -> bool:
        if ready():
            return True
        if self.args.no_wait:
            return False
        self.say(f"  Waiting: {what} (Ctrl+C gives up)")
        t_end = time.time() + seconds
        try:
            while time.time() < t_end:
                if ready():
                    return True
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.say("")
        return False

    def link(self):
        return phone.Link(self.args.port)

    def page_ready(self) -> str:
        """"" if the test page is in front on the phone, else what is wrong."""
        link = self.link()
        if not link.running():
            return f"The server of the test page is not running. In a terminal of its own, and leave it running: {PY} tools/phone.py serve"
        if not link.visible():
            return ("The test page is not in front on the phone: open the address that phone.py serve prints (phone and Mac in the "
                    "same Wi-Fi) and keep the page in front.")
        return ""

    # -- the steps
    def software(self) -> Result:
        missing = []
        if sys.platform != "darwin":
            missing.append("macOS (the camera, the text recognition and the keychain are used through it)")
        if not (3, 10) <= sys.version_info[:2] <= (3, 13):
            missing.append(f"Python 3.12 (this is {sys.version_info[0]}.{sys.version_info[1]}; 3.14 breaks LeRobot's argument parser)")
        for module, package in (("numpy", "numpy"), ("cv2", "opencv-python-headless"), ("lerobot", "lerobot[feetech]==0.6.1"),
                                ("scservo_sdk", "lerobot[feetech]==0.6.1")):
            if importlib.util.find_spec(module) is None:
                missing.append(f"the Python package {package}")
        if shutil.which("ffmpeg") is None:
            missing.append("ffmpeg (brew install ffmpeg)")
        if not missing:
            try:
                import look

                look.binary()
            except Exception as e:   # LookError, or an import that fails
                missing.append(f"the Swift compiler for the text recognition (xcode-select --install): {str(e)[:120]}")
        if missing:
            return Result(False, "missing: " + "; ".join(missing),
                          advice=f"Install what is missing: python3.12 -m venv venv_so101 && {PY.replace('python', 'pip')} install -r requirements.txt, "
                                 "brew install ffmpeg, xcode-select --install. Then start the setup again with that Python.")
        return Result(True, f"Python {sys.version_info[0]}.{sys.version_info[1]}, LeRobot, ffmpeg and the text recognition are there")

    def find_ports(self) -> tuple[str, str] | str:
        """The ports of follower and leader, asking the person to unplug one if they are not known yet."""
        there = list_ports()
        follower, leader = rig.port("follower"), rig.port("leader")
        if follower in there and leader in there and follower != leader:
            return follower, leader
        if len(there) < 2:
            return (f"{len(there)} serial ports found ({', '.join(there) or 'none'}): both arms have to be plugged into this Mac "
                    "(USB) and switched on.")
        self.say(f"  Serial ports: {', '.join(there)}")
        self.ask("  Unplug the USB cable of the FOLLOWER (the arm that holds the stylus), then press Enter ... ")
        gone = [p for p in there if p not in list_ports()]
        if len(gone) != 1:
            return f"{len(gone)} ports disappeared, not one. Unplug only the follower's USB cable when asked."
        follower = gone[0]
        self.ask("  Plug it in again, then press Enter ... ")
        if not self.wait_for(lambda: follower in list_ports(), f"{follower} to come back", 20.0):
            return f"{follower} did not come back after it was plugged in again."
        others = [p for p in there if p != follower]
        if len(others) > 1:
            self.ask("  Now unplug the USB cable of the LEADER (the arm you move by hand), then press Enter ... ")
            gone = [p for p in others if p not in list_ports()]
            if len(gone) != 1:
                return f"{len(gone)} ports disappeared, not one. Unplug only the leader's USB cable when asked."
            self.ask("  Plug it in again, then press Enter ... ")
            others = gone
        rig.save({"follower_port": follower, "leader_port": others[0]})
        return follower, others[0]

    def arm(self) -> Result:
        found = self.find_ports()
        if isinstance(found, str):
            return Result(False, found, advice="Plug in both arms, switch on their power supplies, and start the setup again.")
        numbers, wrong = {"follower_port": found[0], "leader_port": found[1]}, []
        for role, port in zip(("follower", "leader"), found):
            report = servo_report(port)
            numbers[role] = report
            if report.get("servos") != 6:
                wrong.append(f"{report.get('servos', 0)} of 6 servos answer on the {role} ({port})"
                             + (f": {report['error']}" if report.get("error") else ""))
            elif not calibrated(role):
                wrong.append(f"LeRobot has no calibration for the {role}: lerobot-calibrate "
                             + (f"--robot.type=so101_follower --robot.port={port} --robot.id=follower" if role == "follower"
                                else f"--teleop.type=so101_leader --teleop.port={port} --teleop.id=leader"))
        if wrong:
            return Result(False, "; ".join(wrong), numbers,
                          "Power supply on, every servo cable seated? No other program on the port? The ports are noted in "
                          f"{rig.path().name}; delete the two entries there if they are wrong.")
        return Result(True, f"follower on {found[0]}, leader on {found[1]}, six servos answer on each, both are calibrated", numbers)

    def camera(self) -> Result:
        out = self.outputs / "setup" / "camera.jpg"
        try:
            got = camera_photo(out)
        except SystemExit as e:
            return Result(False, str(e).splitlines()[0],
                          advice="macOS grants the camera per application. Start the camera service in the Terminal app, allow the camera "
                                 f"when macOS asks, and leave it running: {PY} tools/camera_shot.py --serve")
        said = f"{got['label']}: {got['width']} x {got['height']}, sharpness {got['sharpness']} (saved as {out.name} in {out.parent})"
        if got["width"] * got["height"] < MARKS["camera_px"]:
            return Result(False, said, got, "The picture is smaller than 1280 x 720: the posts cannot be read from it. Another camera, or "
                                            "another mode (camera_shot.py --list shows what it has).")
        return Result(True, said, got)

    def page(self) -> Result:
        a = self.args
        if not self.wait_for(lambda: self.link().running(), f"for the test page's server. In a terminal of its own: {PY} tools/phone.py serve"):
            return Result(False, "the server of the test page is not running", advice=f"In a terminal of its own, and leave it running: {PY} tools/phone.py serve")
        self.say("  Open this address in the phone's browser (phone and Mac in the same Wi-Fi) and keep the page in front:")
        for address in phone.addresses(a.port):
            self.say(f"      {address}")
        self.say("  Better still: add it to the home screen and open it from there. Then it fills the screen as an app does.")

        def reported():
            g = self.link().geometry()
            return self.link().visible() and float(g.get("w") or 0) >= 200 and float(g.get("sw") or 0) >= 200
        if not self.wait_for(reported, "for the page to report from the phone"):
            return Result(False, "the page does not report from the phone", advice="Same Wi-Fi? The page in front, the phone unlocked? Then start again.")
        g = self.link().geometry()
        screen = [round(float(g["sw"])), round(float(g["sh"]))]
        profile = {"screen_pt": screen}
        same = screen == rig.IPHONE_16_PRO["screen_pt"]
        known = rig.stored().get("phone", {}).get("screen_pt") == screen and rig.stored()["phone"].get("mm_per_pt")
        if a.diagonal_in or a.ppi or a.width_mm:
            profile["mm_per_pt"] = round(rig.mm_per_pt(screen, a.diagonal_in, a.ppi, g.get("dpr"), a.width_mm), 5)
        elif same:
            profile["mm_per_pt"] = rig.IPHONE_16_PRO["mm_per_pt"]
        elif not known:
            answer = self.ask(f"  The screen is {screen[0]} x {screen[1]} points. Its diagonal in inches, from the spec sheet (for example 6.3): ")
            try:
                profile["mm_per_pt"] = round(rig.mm_per_pt(screen, diagonal_in=float(answer.replace(",", "."))), 5)
            except ValueError:
                return Result(False, "the size of the screen in millimetres is not known",
                              advice="Start again and give the diagonal, or pass it: --diagonal-in 6.3 (or --ppi 460, or --width-mm 66.6).")
        tops = [float(v) for v in rig.IPHONE_16_PRO["page_top_pt"]]
        room = max(0.0, screen[1] - float(g["h"]))          # what the browser and the system take of the screen's height
        for guess in (float(g.get("top") or 0.0), room, room / 2, *range(0, int(room) + 1, 30)):
            if 0.0 <= guess <= room + 1.0 and all(abs(guess - t) > 8.0 for t in tops):
                tops.append(round(guess, 1))
        profile["page_top_pt"] = tops
        profile["name"] = a.phone_name or ("iPhone 16 Pro" if same else rig.stored().get("phone", {}).get("name") or f"{screen[0]} x {screen[1]} points")
        rig.save({"phone": profile})
        numbers = {"page_pt": [g["w"], g["h"]], "screen_pt": screen, "dpr": g.get("dpr"), "standalone": bool(g.get("standalone")),
                   "mm_per_pt": rig.phone()["mm_per_pt"]}
        said = (f"the page reports {g['w']:g} x {g['h']:g} points on a screen of {screen[0]} x {screen[1]}"
                f" ({rig.phone()['mm_per_pt'] * screen[0]:.1f} mm wide); noted in {rig.path().name}")
        if not same:
            self.say("  Note: where the X app puts its buttons (x_app in gestures/rig.json) was measured on an iPhone 16 Pro. On this "
                     "phone that is checked in the last step.")
        return Result(True, said, numbers)

    def fix(self) -> Result:
        self.say("  From here on everything that is measured belongs to the place where the phone lies. Check, then type: fixed\n"
                 "    - the phone lies crosswise in front of the arm (then the swipe is a turn of the base joint alone), display up\n"
                 "    - it is taped to the table on all sides: a stylus that presses and moves drags a loose phone along\n"
                 "    - the stylus is tied firmly to the fixed jaw of the gripper, the camera sits on the gripper\n"
                 "    - on the phone: Auto-Lock \"Never\", Night Shift and True Tone off (a tinted display has no outline), brightness\n"
                 "      fixed, Do Not Disturb on")
        answer = self.ask("  > ")
        if answer.lower() != "fixed":
            return Result(False, "not confirmed", advice="Start again when the phone is taped down.")
        return Result(True, "the phone is fixed to the table")

    def poses(self) -> Result:
        import numpy as np
        import swipe

        self.say("  With the leader arm you show five poses, one after the other (the tool asks for each):\n"
                 "    park   the arm beside the phone\n"
                 "    hover  the stylus 1 cm above the lower third of the display, at least 2 cm above its lower edge\n"
                 "    start  straight down from there until the rubber tip sits on the glass\n"
                 "    end    dragged up the glass into the upper third\n"
                 "    photo  the camera above the phone, the whole display in the picture, the stylus tip 1 cm above the glass\n"
                 "  (back, the sixth one, can be skipped with x: the Back arrow is found in the photo.)")
        code = self.tool(["swipe.py", "teach"])
        path = swipe.GESTURES_DIR / f"{self.name}.json"
        if code or not path.exists():
            return Result(False, "the poses were not stored", advice="Run this step again and show every pose.")
        gesture = json.loads(path.read_text())
        missing = [k for k in ("park", "hover", "start", "end", "photo") if k not in gesture["poses"]]
        if missing:
            return Result(False, f"missing: {', '.join(missing)}", advice=f"Show it: {self.shown(['swipe.py', 'teach', '--only', *missing])}")
        cmd = {k: np.array(v["cmd"], dtype=float) for k, v in gesture["poses"].items()}
        lowering = float(np.abs((cmd["start"] - cmd["hover"])[swipe.LOAD]).max())
        numbers = {"p_gain": gesture["p_gain"], "lowering_deg": round(lowering, 2), "base_only": bool(swipe.is_base_swipe(cmd["end"] - cmd["start"]))}
        if gesture["p_gain"] != P_GAIN:
            return Result(False, f"taught with P gain {gesture['p_gain']}", numbers, f"Everything here was measured at P gain {P_GAIN}: teach again without --p-gain.")
        if lowering < MARKS["lowering_deg"]:
            return Result(False, f"hover and start lie almost at the same place ({lowering:.1f} degrees apart)", numbers,
                          f"The stylus would hardly lift off: {self.shown(['swipe.py', 'teach', '--only', 'hover', 'start'])}")
        return Result(True, f"five poses stored; the lowering is {lowering:.1f} degrees"
                            + ("" if numbers["base_only"] else "; several joints move during the swipe (steadier with the phone crosswise)"), numbers)

    def rings(self) -> Result:
        import numpy as np
        import tap_map

        self.say("  The page shows nine numbered rings. With the leader you set the stylus onto each, sitting on the glass as at\n"
                 "  START: straight from above, the wrist not twisted. You need not hit them: the page reports where the stylus is.")
        problem = self.page_ready()
        if problem:
            return Result(False, problem, advice="Then start the setup again.")
        code = self.tool(["tap_map.py", "teach", "--port", str(self.args.port)])
        try:
            points = tap_map.load_raw(self.name).get("points") or []
        except SystemExit:
            points = []
        shown = [p for p in points if p]
        if code or len(shown) != tap_map.POINTS:
            return Result(False, f"{len(shown)} of {tap_map.POINTS} places stored", advice="Run this step again and show all nine.")
        reported = sum(bool(p.get("page")) for p in shown)
        roll = np.array([p["cmd"][4] for p in shown])
        numbers = {"reported": reported, "wrist_spread_deg": round(float(roll.max() - roll.min()), 1)}
        if reported < MARKS["rings_reported"]:
            return Result(False, f"the page reported only {reported} of the nine touches", numbers,
                          "Is the page in front while you show the places, and does the stylus sit on the glass? Run this step again.")
        return Result(True, f"nine places stored, the page reported {reported} of them; the wrist turned by {numbers['wrist_spread_deg']:.0f} "
                            "degrees between them", numbers)

    def bench(self, argv: list[str]) -> tuple[int, dict, Path | None, str]:
        """Run a bench command: (exit code, its results.json, its folder, why it could not start)."""
        problem = self.page_ready()
        if problem:
            return 1, {}, None, problem
        t0 = time.time()
        code = self.tool(["bench.py", *argv, "--port", str(self.args.port)])
        folder = self.newest("bench_*", t0, "results.json")
        results = json.loads((folder / "results.json").read_text()) if folder else {}
        return code, results, folder, ""

    def stopped(self, code: int, results: dict, problem: str) -> Result | None:
        if problem:
            return Result(False, problem, advice="Then start the setup again.")
        if code:
            return Result(False, f"the bench stopped: {results.get('stopped') or 'see its output above'}",
                          advice="The bench stops rather than guess (the page not in front, a touch at the wrong time, a phone that "
                                 "moved, a warm servo). Remove the cause and run this step again.")
        return None

    def upright(self) -> Result:
        code, results, _, problem = self.bench(["upright"])
        failed = self.stopped(code, results, problem)
        if failed:
            failed.advice = "Is the whole display in the camera's picture at the photo pose, and sharp? Teach the photo pose again if not: " \
                            + self.shown(["swipe.py", "teach", "--only", "photo"])
            return failed
        return Result(True, f"the photo stands upright when it is turned by {rig.rotate()} degrees (noted in {rig.path().name})",
                      {"camera_rotate": rig.rotate()})

    def register(self) -> Result:
        import swipe

        code, results, _, problem = self.bench(["register"])
        failed = self.stopped(code, results, problem)
        if failed:
            return failed
        path = swipe.GESTURES_DIR / f"{self.name}.photo.json"
        rms = float(json.loads(path.read_text()).get("rms_px", 99.0)) if path.exists() else 99.0
        if rms > MARKS["register_px"]:
            return Result(False, f"{rms:.1f} pixels are left over", {"rms_px": rms},
                          "The dots were not found the same way in every photo. Light without reflections on the display, the whole "
                          "page in the picture? Then run this step again.")
        return Result(True, f"the photo registration leaves {rms:.1f} pixels", {"rms_px": rms})

    def map(self) -> Result:
        import tap_map

        code, results, _, problem = self.bench(["glass"])
        failed = self.stopped(code, results, problem)
        if failed:
            return failed
        data = tap_map.load_raw(self.name)
        check = data.get("check") or {}
        numbers = {"spots": len(data.get("samples") or []), "straight_down": len(data.get("pecks") or []), "check": check,
                   "display_seen": bool(data.get("display"))}
        if data.get("version") != 2 or not data.get("complete") or not check.get("taps"):
            return Result(False, "the map was not finished", numbers, "Run this step again.")
        share = check.get("reported", 0) / check["taps"]
        said = (f"{numbers['spots']} spots felt, {numbers['straight_down']} of them straight down; {check.get('reported', 0)} of "
                f"{check['taps']} check taps reported, {check.get('miss_mm', 0):.2f} mm beside their aim on average")
        if share < MARKS["map_reported"] or check.get("miss_mm", 99.0) > MARKS["map_miss_mm"]:
            return Result(False, said, numbers, "The map does not hold its places. Did the phone lie firmly (the bench says how far it "
                                                "crept)? Is the stylus tied firmly? Then run this step again.")
        if not numbers["display_seen"]:
            return Result(False, said + "; the outline of the display was not found in the photo", numbers,
                          "The whole display has to be in the camera's picture at the photo pose: teach the photo pose again, then go "
                          f"on from the registration: {PY} tools/setup.py --from upright")
        return Result(True, said, numbers)

    def tune(self) -> Result:
        code, results, _, problem = self.bench(["tune", "--apply"])
        failed = self.stopped(code, results, problem)
        if failed:
            return failed
        code, results, _, problem = self.bench(["taps", "--count", "30"])
        failed = self.stopped(code, results, problem)
        if failed:
            return failed
        import bench as the_bench

        rows = results.get("results", [])
        hits = [r["report"] for r in rows if r.get("report")]
        if not rows or not hits:
            return Result(False, "no tap was reported", advice="Run the map again: " + f"{PY} tools/setup.py --from map")
        clean = [r for r in hits if r["moved_pt"] < the_bench.DRAG_PT and r["held_s"] < the_bench.LONG_S and r["touches"] == 1]
        miss = [((r["report"]["x"] - r["aimed"][0]) ** 2 + (r["report"]["y"] - r["aimed"][1]) ** 2) ** 0.5 * the_bench.MM_PER_PT
                for r in rows if r.get("report")]
        numbers = {"taps": len(rows), "reported": len(hits), "clean": len(clean), "miss_mm": round(sum(miss) / len(miss), 2),
                   "held_s": round(sum(r["held_s"] for r in hits) / len(hits), 3)}
        said = (f"{numbers['reported']} of {numbers['taps']} taps reported, {numbers['clean']} a single short touch in place, "
                f"{numbers['miss_mm']:.2f} mm beside the aim, {numbers['held_s']:.2f} s on the glass")
        ok = (numbers["reported"] >= MARKS["taps_reported"] * numbers["taps"] and numbers["clean"] >= MARKS["taps_clean"] * numbers["taps"]
              and numbers["miss_mm"] <= MARKS["taps_miss_mm"] and numbers["held_s"] <= MARKS["taps_held_s"])
        if not ok:
            return Result(False, said, numbers,
                          "The tap is not clean yet. Run this step again (the tuning starts from what it found), or measure the map "
                          f"again if taps land far off: {PY} tools/setup.py --from map")
        return Result(True, said, numbers)

    def line(self) -> Result:
        import swipe

        code, results, _, problem = self.bench(["line", "--auto"])
        failed = self.stopped(code, results, problem)
        if failed:
            return failed
        path = swipe.line_path(self.name)
        data = json.loads(path.read_text()) if path.exists() else {}
        auto, felt = data.get("auto") or {}, data.get("felt") or []
        numbers = {"felt": len(felt), "before_the_start": sum(q["s"] < -0.02 for q in felt), **auto}
        if not auto or len(felt) < 5:
            return Result(False, f"the glass was felt at only {len(felt)} places of the swipe", numbers,
                          "Does the taught swipe touch the glass all the way (swipe.py run --count 3 shows it)? Teach start and end "
                          "again if not, then go on from the poses.")
        return Result(True, f"the glass was felt at {len(felt)} places; the long swipe may set out {-auto['start']:.2f} of the taught "
                            f"stroke before its start", numbers)

    def long(self) -> Result:
        import swipe

        t0 = datetime.now().isoformat(timespec="seconds")
        code, results, _, problem = self.bench(["classic", "--auto-long", "--store-long", "--repeat", "5"])
        if problem:
            return Result(False, problem, advice="Then start the setup again.")
        path = swipe.line_path(self.name)
        kept = (json.loads(path.read_text()) if path.exists() else {}).get("long") or {}
        if code or not kept or str(kept.get("stored", "")) < t0:
            return Result(False, "the long swipe laid out from the felt line was not clean on the copy of the feed (the bench says why, above)",
                          advice="This is the step that still needs a person on a new rig. Try it by hand with bench.py classic --profile ..., "
                                 "and add --store-long once every swipe is clean. The README says which numbers to turn: \"The long swipe\". "
                                 "Until then scroll.py --classic works without it.")
        measured = kept.get("measured") or {}
        return Result(True, f"kept: {measured.get('swipes')} swipes, each one touch, landing at page height "
                            f"{(measured.get('start') or [0, 0])[1]:.0f}, dragging the feed {measured.get('dragged_pt', 0):.0f} points",
                      {"profile": kept.get("profile"), **measured})

    def act(self) -> Result:
        problem = self.page_ready()
        if problem:
            return Result(False, problem, advice="Then start the setup again.")
        t0 = time.time()
        code = self.tool(["bench.py", "loop", "--long", "--count", "12", "--port", str(self.args.port)])
        folder = self.newest("swipe_test_*", t0, "bench.json")
        if folder is None:
            return Result(False, "the act did not run", advice="See the bench's output above, then run this step again.")
        s = json.loads((folder / "bench.json").read_text())
        numbers = {k: s.get(k) for k in ("swipes", "of", "likes_meant", "likes_on_page", "unlikes_on_page", "show_more", "returns", "ends_in", "sideways")}
        said = (f"{s['swipes']} of {s['of']} swipes, {s['likes_on_page']} of {s['likes_meant']} likes arrived, Show more "
                f"{s['show_more'] or 'not met'}, returns {s['returns'] or 'not needed'}, ends in {s['ends_in']}")
        ok = (not code and s["swipes"] == s["of"] and not s.get("lost") and s["ends_in"] == "home" and not s["unlikes_on_page"]
              and s["likes_meant"] >= 2 and s["likes_on_page"] >= MARKS["act_likes"] * s["likes_meant"] and "lost" not in (s["returns"] or []))
        if not ok:
            why = ("The arm found next to nothing to like on twelve screens of a feed that is full of it: the rows of buttons are not "
                   f"recognised in the photos. {PY} tools/look.py outputs/{folder.name}/000.jpg --mark outputs/setup/marked.jpg shows what is found."
                   if not code and s["likes_meant"] < 2 else
                   f"live_page.py --replay shows the run ({folder.name}). If likes miss, tune again ({PY} tools/setup.py --from tune); "
                   f"if swipes fail, the long swipe ({PY} tools/setup.py --from line).")
            return Result(False, said, numbers, why)
        return Result(True, said, numbers)

    def rehearsal(self) -> Result:
        count = str(self.args.rehearsal_count)
        self.say("  Now the real app. Nothing is liked in this step.\n"
                 f"    1. optional, in another terminal, to have the posts read (needs the Gemini key): {PY} tools/live_page.py --open\n"
                 "    2. on the phone: open the X app (set to English), the timeline in front, scrolled to its top\n"
                 "    3. type: app")
        if self.ask("  > ").lower() != "app":
            return Result(False, "not confirmed", advice="Start again when the X app is in front on the phone.")
        t0 = time.time()
        code = self.tool(["scroll.py", "--count", count, "--long", "--no-like", "--yes"])
        folder = self.newest("swipe_test_*", t0, "summary.json")
        s = json.loads((folder / "summary.json").read_text()) if folder else {}
        numbers = {"swipes": s.get("swipes_done"), "of": int(count), "lost": s.get("lost"), "expanded": s.get("expanded"), "folder": folder.name if folder else None}
        if code or not folder or s.get("swipes_done") != int(count) or s.get("lost"):
            return Result(False, f"{s.get('swipes_done', 0)} of {count} swipes" + (", lost on the way" if s.get("lost") else ""), numbers,
                          "Look at the photos of the run (overview.jpg in its folder). If the app closed, the swipe begins too low: teach "
                          "hover and start further up. If the feed did not move, compare with the copy of the feed: bench.py classic --long.")
        self.say(f"\n  Look at what the arm saw: {PY} tools/look.py outputs/{folder.name}/000.jpg --mark outputs/setup/marked.jpg\n"
                 "  The outline of the display, a line through every row of buttons and a cross on every heart should be drawn in. If rows\n"
                 "  are missing on your phone, the shares in gestures/rig.json (x_app) have to be measured anew: the README says how.")
        return Result(True, f"{count} of {count} swipes in the real app, never lost (photos in outputs/{folder.name}/)", numbers)

    # -- the plan
    def steps(self) -> list[Step]:
        b = lambda *argv: self.shown(["bench.py", *argv])   # noqa: E731
        return [
            Step("software", "What the tools need on this Mac", "a moment",
                 "Python with LeRobot, ffmpeg for the camera, the Swift compiler for the text recognition.",
                 [], "everything is installed and the text recognition builds", self.software),
            Step("arm", "The two arms", "2 minutes, you unplug a cable",
                 "Which serial port is the follower (it holds the stylus), which the leader (you move it by hand), and whether all "
                 "their servos answer.", [], "both ports are known, six servos answer on each, LeRobot has a calibration for both", self.arm),
            Step("camera", "The camera on the gripper", "a moment",
                 "One photo, taken the way the tools take theirs.", [f"{PY} tools/camera_shot.py"],
                 "a picture of at least 1280 x 720 arrives", self.camera),
            Step("page", "The test page on the phone", "2 minutes, you open a page on the phone",
                 "The phone shows a page from this Mac that reports every touch: that is what lets the arm measure itself. The page "
                 "also says how large the screen is.", [f"{PY} tools/phone.py serve   (in a terminal of its own)"],
                 "the page is in front on the phone and has reported its size; the phone's values are in gestures/rig.json", self.page),
            Step("fix", "Fix the phone to the table", "5 minutes, you tape",
                 "A map of the glass is a map of the table: the phone must not move after this.", [],
                 "you confirm that the phone is taped down", self.fix, resets=True),
            Step("poses", "Teach the poses of the swipe", "5 minutes, with the leader arm",
                 "Five poses shown once are all the arm is ever taught: every motion is a path between them.",
                 [self.shown(["swipe.py", "teach"])],
                 f"park, hover, start, end and photo are stored at P gain {P_GAIN}, and hover and start are at least "
                 f"{MARKS['lowering_deg']} degrees apart in a lifting joint", self.poses, moves=True, resets=True),
            Step("rings", "Show nine places on the glass", "5 minutes, with the leader arm",
                 "A first idea of where the glass is, for the arm to start feeling from.", [self.shown(["tap_map.py", "teach"])],
                 f"nine places are stored and the page reported at least {MARKS['rings_reported']} of them", self.rings, moves=True, resets=True),
            Step("upright", "Which way up is the photo?", "1 minute",
                 "The camera sits on the gripper however it was mounted. The copy of the feed is photographed, and the direction "
                 "in which its words run says how the picture has to be turned.", [b("upright")],
                 "the words in the photo run one way; how to turn the picture is noted as camera_rotate", self.upright, moves=True),
            Step("register", "How the photo moves with the arm", "3 minutes",
                 "The arm never stops at exactly the same angles. Photos of a dot pattern, taken with each joint a little off, tell "
                 "how many pixels that shifts the picture.", [b("register")],
                 f"at most {MARKS['register_px']} pixels are left over", self.register, moves=True),
            Step("map", "Feel the glass: the tap map", "15 minutes",
                 "The arm touches the page all over and the page says where. That is the map from a pixel of the photo to the pose "
                 "that puts the stylus there, felt twice: along the taught lowering and straight down.", [b("glass")],
                 f"the map is complete, at least {MARKS['map_reported']:.0%} of its check taps are reported, they land at most "
                 f"{MARKS['map_miss_mm']} mm beside their aim on average, and the outline of the display was seen", self.map, moves=True, resets=True),
            Step("tune", "Tune the tap", "15 minutes",
                 "How deep, how fast, how long on the glass, how fast up again: variants are driven and the page grades them. Then "
                 "30 taps are counted.", [b("tune", "--apply"), b("taps", "--count", "30")],
                 f"at least {MARKS['taps_reported']:.0%} of 30 taps reported, {MARKS['taps_clean']:.0%} a single short touch in place, at most "
                 f"{MARKS['taps_miss_mm']} mm beside the aim and {MARKS['taps_held_s']} s on the glass on average", self.tune, moves=True),
            Step("line", "Feel the glass along the swipe", "3 minutes",
                 "At which press the stylus meets the glass, place by place along the taught stroke, and before its start as far "
                 "down as a touch may begin on this phone (a stroke from the very bottom closes the app).", [b("line", "--auto")],
                 "the glass is felt at five places or more, and the place where the long swipe may set out is noted", self.line, moves=True),
            Step("long", "The long swipe", "3 minutes",
                 "Laid over the felt line: the stylus flies in from below, lands while it moves and lifts without wiping back. Five "
                 "swipes on the copy of the feed decide whether it is kept.", [b("classic", "--auto-long", "--store-long", "--repeat", "5")],
                 "every swipe is felt as one touch, sets out straight, opens nothing, begins no lower than a touch may, wipes back less "
                 "than 6 points and drags the feed at least 250", self.long, moves=True),
            Step("act", "The whole act on the copy of the feed", "6 minutes",
                 "Swipe, photo, Back, Show more, like: everything the arm will do in the app, on a page that says what really happened.",
                 [b("loop", "--long", "--count", "12")],
                 f"12 of 12 swipes, the page ends in its timeline, at least two posts are found worth a like, at least {MARKS['act_likes']:.0%} of "
                 "the likes arrive and none is taken back",
                 self.act, moves=True),
            Step("rehearsal", "The first rehearsal in the real app", "2 minutes, you open the app",
                 "The same act in the X app, without likes.", [self.shown(["scroll.py", "--count", str(self.args.rehearsal_count), "--long", "--no-like"])],
                 f"{self.args.rehearsal_count} of {self.args.rehearsal_count} swipes, and the arm never loses the feed", self.rehearsal, moves=True),
        ]

    def plan(self):
        self.say("The setup, step by step. Nothing is run now.\n")
        for n, step in enumerate(self.steps(), 1):
            self.say(f"{n:2d}. {step.title}  [{step.key}]  ({step.minutes})")
            self.say(f"    {step.explain}")
            for command in step.runs:
                self.say(f"    runs:   {command}")
            self.say(f"    passes: {step.mark}\n")
        self.say(f"What has passed is noted in {self.state_path()}; your desk and phone in {rig.path()}.")

    def status(self):
        done = self.state()["steps"]
        for n, step in enumerate(self.steps(), 1):
            entry = done.get(step.key)
            sign = "✔" if entry and entry["passed"] else "✘" if entry else "·"
            self.say(f" {sign} {n:2d}. {step.title}  [{step.key}]" + (f"  {entry['at'].replace('T', ' ')}: {entry['said']}" if entry else ""))

    def run(self) -> int:
        a = self.args
        steps = self.steps()
        keys = [s.key for s in steps]
        for wanted in (a.start, a.only):
            if wanted and wanted not in keys:
                raise SystemExit(f"There is no step '{wanted}'. The steps: {', '.join(keys)}")
        if a.start:
            for key in keys[keys.index(a.start):]:
                self.note(key, None)
        self.interrupted = False
        for n, step in enumerate(steps, 1):
            if a.only and step.key != a.only:
                continue
            entry = self.state()["steps"].get(step.key)
            if entry and entry["passed"] and not a.only:
                self.say(f"✔ {n:2d}. {step.title}: {entry['said']}")
                continue
            self.say(f"\n── Step {n} of {len(steps)}: {step.title}  ({step.minutes})")
            self.say(f"  {step.explain}")
            self.say(f"  Passes if {step.mark}.")
            if step.moves and not a.yes:
                if self.ask("  Enter = go (the arm will move: is its way clear?), s = stop here ... ").lower() == "s":
                    return 0
            result = step.fn()
            self.note(step.key, result)
            if result.passed and step.resets and not a.only:
                for key in keys[keys.index(step.key) + 1:]:     # what was measured after an earlier run of this step no longer holds
                    self.note(key, None)
            if self.interrupted:
                self.say("\nStopped. Start the setup again to go on from this step.")
                return 1
            if not result.passed:
                self.say(f"\n✘ {step.title}: {result.said}\n  {result.advice}\n  Then: {PY} tools/setup.py")
                return 1
            self.say(f"\n✔ {step.title}: {result.said}")
        if not a.only:
            self.say("\nThe setup is complete. From here on:\n"
                     f"    {PY} tools/live_page.py --open                    # terminal 1: reads the photos, shows the page\n"
                     f"    {PY} tools/scroll.py --count 10 --long --no-like  # terminal 2: the arm\n"
                     "Likes are real and public: without --no-like the arm only hovers over the hearts it would tap, and only\n"
                     "--like --max-likes 3 taps them. After the phone was moved: " + f"{PY} tools/setup.py --from map")
        return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="Only print the plan: every step, what it runs, what counts as passed")
    p.add_argument("--status", action="store_true", help="What is done so far, with its numbers")
    p.add_argument("--from", dest="start", metavar="STEP", help="Do this step again, and everything after it")
    p.add_argument("--only", metavar="STEP", help="Do this step alone")
    p.add_argument("--yes", action="store_true", help="Do not ask before the arm moves (what only a person can do is still asked)")
    p.add_argument("--no-wait", action="store_true", help="Do not wait for the page or the server: fail at once if they are not there")
    p.add_argument("--name", default="swipe", help="Name of the gesture (default 'swipe')")
    p.add_argument("--port", type=int, default=phone.PORT, help="Port of the test page's server")
    p.add_argument("--phone-name", default="", help="What to call the phone in gestures/rig.json")
    p.add_argument("--diagonal-in", type=float, default=None, help="The display's diagonal in inches (a phone other than the iPhone 16 Pro)")
    p.add_argument("--ppi", type=float, default=None, help="... or its pixels per inch")
    p.add_argument("--width-mm", type=float, default=None, help="... or the width of the lit display in millimetres")
    p.add_argument("--rehearsal-count", type=int, default=5, help="Swipes of the rehearsal in the real app (default 5)")
    return p


def main():
    args = build_parser().parse_args()
    setup = Setup(args)
    if args.dry_run:
        return setup.plan()
    if args.status:
        return setup.status()
    try:
        code = setup.run()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Start the setup again to go on.") from None
    raise SystemExit(code)


if __name__ == "__main__":
    main()
