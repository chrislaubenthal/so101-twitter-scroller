"""Hardware-free test of "the phone lies somewhere else": tap_map.py extend and scroll.py --follow.

Run:  <venv>/bin/python test_free.py <repo>/tools <tmpdir>
"""

import builtins
import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_feed  # noqa: E402
import sim_world as sim  # noqa: E402
from sim_world import CLOCK, GLASS, TABLE, WORLD, check  # noqa: E402

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
swipe, tap_map, camera_shot = sim.install(TOOLS, TMP)
import scroll  # noqa: E402

sim.use_clock(scroll)
HOME = ((255.0, 5.0), 4.0)
AWAY = ((247.0, 23.0), 11.0)       # 2 cm away and turned by 7 degrees, still wholly in the camera's view
HOT = {"jonasbuilds", "felixstern", "NilsArvidCo", "tbecker", "adali"}


def args(**kw):
    base = dict(name="swipe", count=5, like=False, max_likes=3, threshold=0.8, no_expand=False, probe_s=1.2, back_tries=3,
                read_wait_s=12.0, rotate=None, press=1.0, length=1.0, drag_s=1.0, down_at=0.22, up_at=0.80, classic=False, arc=False, back_off=0.0, swipe_press=0.15,
                hold_s=0.35, settle_s=0.1, full_pose=False, down_s=0.25, up_s=0.25, tap_s=0.12, approach_s=0.7,
                photo_delay=0.6, steady_s=1.5, camera="", opencv=None, size=None, yes=True, port=8767,
                follow=False, swipe_from=0.72, swipe_to=0.30, at=None, text=None, heart=None, back=False, dry=False,
                seed=3, learn=False)
    base.update(kw)
    return SimpleNamespace(**base)


def quiet(func, *a):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        func(*a)
    return out.getvalue()


def act(**kw):
    phone = WORLD.phone = sim_feed.FeedPhone()
    WORLD.tick = sim_feed.Reader(swipe.OUT_DIR).tick
    said = io.StringIO()
    real_print = builtins.print

    def tee(*a, **k):
        real_print(*a, **k)
        if k.get("file") is None:
            said.write(" ".join(map(str, a)) + k.get("end", "\n"))

    builtins.print = tee
    try:
        scroll.run(args(**kw))
    finally:
        builtins.print = real_print
        WORLD.tick = None
    CLOCK.now += 120
    return phone, WORLD.follower, sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1], said.getvalue()


def handles(phone, what):
    return [phone.posts[i].handle for kind, i in phone.taps if kind == what]


print("\n=== the map is measured where the phone usually lies ===")
TABLE.place(*HOME)
WORLD.phone = sim.PagePhone()
sim.write_gesture(swipe)
sim.write_points(tap_map)
quiet(tap_map.calibrate, args(rotate=90))
m = tap_map.TapMap.load("swipe")
check(len(m.pixels) == 9, "nine spots measured at home")

print("\n=== --follow at home: the swipe is laid onto the display, not replayed ===")
phone, f, folder, said = act(count=4, follow=True)
check(phone.swipes == 4 and phone.scroll > 600, f"four swipes scrolled the feed by {phone.scroll:.0f} points")
swipes = [c for c in f.contacts if c["travel"] >= 5]
mid = np.array([(c["uv"][0] + c["end"][0]) / 2 for c in swipes])
check(np.abs(mid - 0.5).max() < 0.06, f"down the middle of the display (u between {mid.min():.2f} and {mid.max():.2f})")
depth = [GLASS - c["deepest"] for c in swipes]
check(0.3 < min(depth) and max(depth) < 3.5, f"pressed {min(depth):.1f} to {max(depth):.1f} mm into the glass along the stroke")
check(not any(k.startswith("opened") or k == "another button" for k, _ in phone.taps) and handles(phone, "show more"),
      "no tap went astray, «Show more» was tapped")

print("\n=== a map that covers only the upper left of the display ===")
whole = json.loads(tap_map.map_path("swipe").read_text())
tap_map.save_raw("swipe", {**whole, "samples": [s for s in whole["samples"] if s["source"] in ("ring 1", "ring 2", "ring 4", "ring 5")]})
phone, f, folder, said = act(count=3, follow=True)
check("not lie completely on measured ground" in said and "tap_map.py extend" in said, "--follow refuses to swipe off measured ground, and says how to measure it")
check(phone.swipes == 0 and not f.connected, "nothing was swiped, the arm is switched off")
check(json.loads((folder / "summary.json").read_text())["lost"], "the run is noted as ended early")
tap_map.save_raw("swipe", whole)

print("\n=== the phone is moved 2 cm and turned 7 degrees ===")
TABLE.place(*AWAY)
m = tap_map.TapMap.load("swipe")
heart_low = WORLD.cam.display_to_pixel((0.5, 0.9))
check(not m.covers(heart_low), "the lower part of the moved display is off the map")

print("\n=== extend: the arm measures the map where the phone lies now ===")
WORLD.phone = sim.PagePhone()
said = quiet(tap_map.extend, args())
print("    " + said.strip().replace("\n", "\n    "))
m2 = tap_map.TapMap.load("swipe")
added = len(m2.pixels) - 9
check(added >= 4, f"{added} new spots measured, the map now has {len(m2.pixels)}")
f = WORLD.follower
check(len(f.contacts) >= added and all(c["travel"] < 2.5 and c["seconds"] < 0.5 for c in f.contacts), f"every contact was a tap ({len(f.contacts)})")
new_spots = [s for s in m2.data["samples"] if s["source"].startswith("extend")]
worst = max(min(float(np.linalg.norm(WORLD.cam.pixel_to_table(s["pixel"]) - TABLE.to_table(c["uv"]))) for c in f.contacts)
            for s in new_spots)   # every stored spot against the contact nearest to it
check(worst < 1.2, f"each new spot is where the stylus really landed (worst {worst:.2f} mm)")
check("no whole dot" in said, "a dot half hidden by the stylus is not taken as a measurement, and it says so")
check(m2.accuracy()["mm"] < 2.0, f"scatter of the larger map: {m2.accuracy()['mm']:.2f} mm")
n_before = len(tap_map.TapMap.load("swipe").pixels)
said = quiet(tap_map.extend, args())
check(len(tap_map.TapMap.load("swipe").pixels) == n_before and ("already measured here" in said or "No new sample point" in said),
      "extending a second time in the same place adds nothing (only the hidden spot is tried again)")

print("\n=== taps at the new place ===")
WORLD.phone = sim.PagePhone()
errors = []
for uv in ((0.2, 0.25), (0.5, 0.5), (0.8, 0.7), (0.3, 0.8)):
    xy = WORLD.cam.display_to_pixel(uv)
    quiet(tap_map.tap_once, args(at=f"{xy[0]:.0f},{xy[1]:.0f}"))
    c = WORLD.follower.contacts
    check(len(c) == 1, f"one tap at display {uv}")
    if c:
        errors.append(float(np.linalg.norm(TABLE.to_table(c[0]["uv"]) - TABLE.to_table(uv))))
check(errors and max(errors) < 2.0, f"taps land {np.mean(errors):.2f} mm off on average, {max(errors):.2f} mm at worst")

print("\n=== --follow at the new place ===")
phone, f, folder, said = act(count=5, follow=True)
check(phone.swipes == 5 and phone.scroll > 800, f"five swipes scrolled the feed by {phone.scroll:.0f} points")
swipes = [c for c in f.contacts if c["travel"] >= 5]
mid = np.array([(c["uv"][0] + c["end"][0]) / 2 for c in swipes])
check(np.abs(mid - 0.5).max() < 0.08, f"down the middle of the moved display (u between {mid.min():.2f} and {mid.max():.2f})")
probes = [n["handle"] for n in json.loads((folder / "actions.json").read_text())["likes"]]
check(len(probes) >= 2 and set(probes) <= HOT, f"probes point at interesting posts: {probes}")
check(handles(phone, "show more") != [] and not any(k.startswith("opened by") or k == "another button" or k == "opened" for k, _ in phone.taps),
      f"«Show more» tapped, no tap went astray: {[k for k, _ in phone.taps]}")

print("\n=== real likes at the new place ===")
phone, f, folder, said = act(count=5, follow=True, like=True, max_likes=2)
liked = handles(phone, "like")
check(len(liked) == 2 and set(liked) <= HOT and "unlike" not in [k for k, _ in phone.taps], f"two likes on interesting posts: {liked}")

print("\n=== back at home, the map still works there ===")
TABLE.place(*HOME)
phone, f, folder, said = act(count=3, follow=True)
check(phone.swipes == 3 and not any(k.startswith("opened by") or k == "opened" for k, _ in phone.taps), "three swipes and no stray tap at home with the larger map")

print("\n" + ("ALL OK" if not check.failed else f"{check.failed} FAILED"))
sys.exit(1 if check.failed else 0)
