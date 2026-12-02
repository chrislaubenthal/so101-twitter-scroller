"""Hardware-free test of tools/tap_map.py in the simulated world of sim_world.py.

Run:  <venv>/bin/python test_tap.py <repo>/tools <tmpdir>
"""

import builtins
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_world as sim  # noqa: E402
from sim_world import CLOCK, GLASS, TABLE, WORLD, check  # noqa: E402

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
swipe, tap_map, camera_shot = sim.install(TOOLS, TMP, fake_clock=False)

RINGS = [(fx, fy) for fy in sim.RING_V for fx in sim.RING_U]
HUMAN = np.random.default_rng(5).normal(0, 0.02, (9, 2))       # the human misses each ring by a few millimetres


def ring_pose(k: int, depth: float = 1.5) -> np.ndarray:
    """The command the human shows for ring k (1..9): tip on the glass, pressed `depth` mm "into" it."""
    uv = np.array(RINGS[k - 1]) + HUMAN[k - 1]
    return sim.command_for([*TABLE.to_table(uv), GLASS - depth])


def args(**kw):
    base = dict(name="swipe", port=8767, camera="", opencv=None, size=None, photo_delay=0.6, steady_s=1.5,
                approach_s=0.7, down_s=0.25, up_s=0.25, tap_s=0.12, yes=True, rotate=90, only=None,
                count=6, seed=3, learn=False, at=None, text=None, heart=None, back=False, dry=False)
    base.update(kw)
    return SimpleNamespace(**base)


def teach(poses: dict, **kw):
    """Run tap_map.teach with a human who shows `poses` (ring number -> command) and presses Enter."""
    real_input, asked = builtins.input, []

    def fake_input(prompt=""):
        print(prompt, end="")
        for k, pose in poses.items():
            if f" RING {k}  " in prompt:
                asked.append(k)
                WORLD.leader = pose.copy()
                time.sleep(2.6 if len(asked) == 1 else 0.9)   # the first pose also waits out the soft start
        return ""

    builtins.input = fake_input
    try:
        tap_map.teach(args(**kw))
    finally:
        builtins.input = real_input
    return json.loads(tap_map.map_path("swipe").read_text()), asked


def true_place(pixel) -> np.ndarray:
    """Where on the table (mm) a pixel of the photo looks."""
    return TABLE.to_table(WORLD.cam.pixel_to_display(pixel))


def test_teach():
    print("\n=== teach: nine rings ===")
    WORLD.phone = sim.PagePhone()
    sim.write_gesture(swipe)
    try:
        tap_map.TapMap.load("swipe")
        check(False, "a map that was never shown must not load")
    except SystemExit as e:
        check("tap_map.py teach" in str(e), "no map yet: says how to make one")
    data, asked = teach({k: ring_pose(k) for k in range(1, 10)})
    check(asked == list(range(1, 10)), f"asked for the nine rings in order: {asked}")
    err = max(np.abs(np.array(data["points"][k - 1]["cmd"]) - ring_pose(k)).max() for k in range(1, 10))
    check(err < 0.25, f"stored commands match what the leader showed (max error {err:.2f} deg)")
    check(all(p["page"] is not None for p in data["points"]), "every point came with a touch report from the phone")
    check("samples" not in data, "freshly shown points carry no measurement")
    try:
        tap_map.TapMap.load("swipe")
        check(False, "a map that is not measured must not load")
    except SystemExit as e:
        check("calibrate" in str(e), "shown but not measured: says to calibrate")

    print("\n=== teach: a ring where the stylus does not touch ===")
    WORLD.phone = sim.PagePhone()
    high = sim.command_for([*TABLE.to_table(RINGS[4]), GLASS + 3.0])
    real_print, said = builtins.print, []
    builtins.print = lambda *a, **k: (said.append(" ".join(map(str, a))), real_print(*a, **k))[1]
    try:
        data2, asked = teach({5: high}, only=[5])
    finally:
        builtins.print = real_print
    check(asked == [5, 5], f"asked twice for the ring that reported no touch: {asked}")
    check(any("reports no touch" in s for s in said), "says that the phone reports no touch")
    check(data2["points"][4]["page"] is None and data2["points"][0] == data["points"][0], "--only replaced ring 5 and kept the rest")
    data3, _ = teach({5: ring_pose(5)}, only=[5])
    check(data3["points"][4]["page"] is not None, "ring 5 shown again, now with a touch")
    return data3


def test_calibrate():
    print("\n=== calibrate ===")
    sim.use_clock(swipe, tap_map)
    WORLD.phone = sim.PagePhone()
    t0 = CLOCK.now
    tap_map.calibrate(args())
    f = WORLD.follower
    data = json.loads(tap_map.map_path("swipe").read_text())
    check(len(data["samples"]) == 9, f"nine points measured ({len(data['samples'])})")
    check(len(f.contacts) == 9, f"nine contacts with the glass, none by accident ({len(f.contacts)})")
    check(all(c["seconds"] < 0.5 and c["travel"] < 1.5 for c in f.contacts),
          f"every contact is a tap: at most {max(c['seconds'] for c in f.contacts):.2f} s, sliding at most {max(c['travel'] for c in f.contacts):.1f} mm")
    worst = 0.0
    for sample, contact in zip(data["samples"], f.contacts):
        worst = max(worst, float(np.linalg.norm(true_place(sample["pixel"]) - TABLE.to_table(contact["uv"]))))
    check(worst < 1.2, f"the measured pixel is where the stylus landed (worst {worst:.2f} mm, the camera is up to 3 px off)")
    check(abs(data["px_per_mm"] - 5.7) < 0.6, f"scale from the dot's size: {data['px_per_mm']:.2f} px/mm")
    check(data["display"] is not None, "display outline found in the photo of the white page")
    check(data["rotate"] == 90 and data["size"] == [720, 1280], "rotation and photo size stored")
    check(not f.connected and WORLD.cam.released, "arm and camera released")
    check(np.abs(f.torque_off_pose - (f.sent[0] + sim.SAG)).max() < 1.5, "arm back where it was found")
    run = sorted(swipe.OUT_DIR.glob("tap_map_*"))[-1]
    check(len(list(run.glob("0*.jpg"))) == 10 and (run / "map.jpg").exists(), "ten photos and the overview saved")
    print(f"     ({CLOCK.now - t0:.0f} s of simulated time)")
    m = tap_map.TapMap.load("swipe")
    acc = m.accuracy()
    check(acc["mm"] < 2.0, f"scatter of the points around the map: {acc['mm']:.2f} mm sideways, {100 * acc['depth']:.0f} % in depth")
    return m


def test_check(m):
    print("\n=== check: taps on spots that were never shown ===")
    WORLD.phone = sim.PagePhone()
    n0 = len(json.loads(tap_map.map_path("swipe").read_text())["samples"])
    tap_map.check(args(count=8, seed=11))
    f = WORLD.follower
    check(len(f.contacts) == 8, f"eight taps ({len(f.contacts)})")
    # the truth, independent of the tool: where each tap really landed against where its target pixel looks
    rng = np.random.default_rng(11)
    targets = []
    while len(targets) < 8:
        w = rng.dirichlet(np.ones(3))
        xy = w @ m.pixels[rng.choice(len(m.pixels), 3, replace=False)]
        if all(np.linalg.norm(xy - t) > 6 * m.px_per_mm for t in targets):
            targets.append(xy)
    errors = [float(np.linalg.norm(true_place(t) - TABLE.to_table(c["uv"]))) for t, c in zip(targets, f.contacts)]
    check(max(errors) < 2.0, f"true error of the eight taps: mean {np.mean(errors):.2f} mm, max {max(errors):.2f} mm")
    depth = [GLASS - c["deepest"] for c in f.contacts]
    check(min(depth) > 0.3 and max(depth) < 3.5, f"pressed {min(depth):.1f} to {max(depth):.1f} mm into the glass (taught: 1.5)")
    check(len(json.loads(tap_map.map_path("swipe").read_text())["samples"]) == n0, "without --learn the map stays as it was")

    print("\n=== check --learn ===")
    WORLD.phone = sim.PagePhone()
    tap_map.check(args(count=6, seed=4, learn=True))
    data = json.loads(tap_map.map_path("swipe").read_text())
    check(len(data["samples"]) == n0 + 6, f"six more measured points in the map ({len(data['samples'])})")
    m2 = tap_map.TapMap.load("swipe")
    check(m2.accuracy()["mm"] < 1.5, f"scatter with 15 points: {m2.accuracy()['mm']:.2f} mm")
    return m2


def test_tap(m):
    print("\n=== tap --at ===")
    WORLD.phone = sim.PagePhone()
    target = m.pixels[[0, 4, 8]].mean(axis=0) + (25, -40)
    tap_map.tap_once(args(at=f"{target[0]:.0f},{target[1]:.0f}"))
    f = WORLD.follower
    check(len(f.contacts) == 1, "one tap")
    err = float(np.linalg.norm(true_place(np.round(target)) - TABLE.to_table(f.contacts[0]["uv"])))
    check(err < 2.0, f"landed {err:.2f} mm from the pixel that was asked for")
    run = sorted(swipe.OUT_DIR.glob("tap_test_*"))[-1]
    check(all((run / n).exists() for n in ("before.jpg", "target.jpg", "after.jpg")), "photos before and after, and the target drawn in")

    print("\n=== tap --at --dry ===")
    WORLD.phone = sim.PagePhone()
    tap_map.tap_once(args(at=f"{target[0]:.0f},{target[1]:.0f}", dry=True))
    f = WORLD.follower
    check(len(f.contacts) == 0, "--dry: the stylus never touches")
    over = min(float(np.linalg.norm(sim.fk(q + sim.SAG)[:2] - true_place(np.round(target)))) for q in f.sent)
    low = min(sim.fk(q + sim.SAG)[2] for q in f.sent) - GLASS
    check(over < 3.0 and 4.0 < low < 16.0, f"--dry: hovers {low:.1f} mm above the glass, {over:.1f} mm from the target")

    print("\n=== tap outside the measured area ===")
    WORLD.phone = sim.PagePhone()
    tap_map.tap_once(args(at="690,1250"))
    check(len(WORLD.follower.contacts) == 0, "a target outside the map is not tapped")
    check(m.covers(m.pixels[4]) and not m.covers((690, 1250)), "covers(): centre yes, corner of the photo no")
    try:
        tap_map.tap_once(args())
        check(False, "tap without a target must refuse")
    except SystemExit as e:
        check("exactly one target" in str(e), "tap without a target refuses")


def test_failures(points):
    print("\n=== calibrate: one ring shown too high, one in a dead corner of the screen ===")
    data = json.loads(tap_map.map_path("swipe").read_text())
    data["points"][2]["cmd"] = np.round(sim.command_for([*TABLE.to_table(np.array(RINGS[2]) + HUMAN[2]), GLASS + 0.8]), 2).tolist()
    data.pop("samples", None)
    tap_map.save_raw("swipe", data)
    WORLD.phone = sim.PagePhone()
    WORLD.phone.dead_zone = (0.3, 0.75, 0.7, 1.0)      # ring 8: the phone registers nothing there
    tap_map.calibrate(args())
    data = json.loads(tap_map.map_path("swipe").read_text())
    sources = [s["source"] for s in data["samples"]]
    check(len(sources) == 8 and not any(s.startswith("ring 8") for s in sources), f"eight points measured, ring 8 left out: {sources}")
    check(any(s.startswith("ring 3 +") for s in sources), "ring 3 touched only when driven deeper, and is stored that deep")
    deep = next(s for s in data["samples"] if s["source"].startswith("ring 3"))
    check(sim.fk(np.array(deep["cmd"]) + sim.SAG)[2] < GLASS, "the stored pose for ring 3 really reaches the glass")
    m = tap_map.TapMap.load("swipe")
    check(m.accuracy() is not None, "a map from eight points still works")

    print("\n=== calibrate: too few points ===")
    WORLD.phone = sim.PagePhone()
    WORLD.phone.dead_zone = (0.0, 0.3, 1.0, 1.0)       # only the top row registers
    try:
        tap_map.calibrate(args())
        check(False, "three points must not make a map")
    except SystemExit as e:
        check("not enough" in str(e) and "--only" in str(e), "three points: refuses and names the rings to show again")
    check(not WORLD.follower.connected, "arm released after the refusal")

    print("\n=== the gesture changes after the map was measured ===")
    data["points"] = points
    tap_map.save_raw("swipe", data)
    gesture = json.loads((swipe.GESTURES_DIR / "swipe.json").read_text())
    moved = json.loads(json.dumps(gesture))
    moved["poses"]["photo"]["cmd"][1] += 2.0
    (swipe.GESTURES_DIR / "swipe.json").write_text(json.dumps(moved))
    try:
        tap_map.TapMap.load("swipe")
        check(False, "a map for another photo pose must not load")
    except SystemExit as e:
        check("photo pose" in str(e) and "calibrate" in str(e), "photo pose shown again: the map is refused, with the way out")
    (swipe.GESTURES_DIR / "swipe.json").write_text(json.dumps(gesture))


def test_stop():
    print("\n=== Ctrl+C in the middle of a tap ===")
    WORLD.phone = sim.PagePhone()
    data = json.loads(tap_map.map_path("swipe").read_text())
    data.pop("samples", None)
    tap_map.save_raw("swipe", data)
    WORLD.stop_at = 520
    try:
        tap_map.calibrate(args())
    except SystemExit:
        pass
    finally:
        WORLD.stop_at = None
    f = WORLD.follower
    check(not f.connected, "arm switched off after Ctrl+C")
    check(np.abs(f.torque_off_pose - (f.sent[0] + sim.SAG)).max() < 1.5, "arm back where it was found")
    check(sim.fk(f.sent[-1] + sim.SAG)[2] > GLASS + 20, "stylus well above the glass at the end")
    check("samples" not in json.loads(tap_map.map_path("swipe").read_text()), "a broken-off measurement stores nothing")


if __name__ == "__main__":
    points = test_teach()["points"]
    m = test_calibrate()
    m = test_check(m)
    test_tap(m)
    test_failures(points)
    test_stop()
    print("\n" + ("ALL OK" if not check.failed else f"{check.failed} FAILED"))
    sys.exit(1 if check.failed else 0)
