"""Hardware-free test of tools/bench.py (and of the map it writes, used by scroll.py): the simulated arm, a
phone whose page reports touches through the real phone server, a camera whose picture moves with the arm.

The ring poses are taught with another wrist angle than the swipe, as on the real arm: the taught lowering
is then not straight down at those poses, and a tap pressed along it skates across the glass.

Run:  <venv>/bin/python test_bench.py <repo>/tools <tmpdir>
"""

import builtins
import contextlib
import io
import json
import sys
import threading
import time as real_time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_feed  # noqa: E402
import sim_world as sim  # noqa: E402
from sim_world import CLOCK, GLASS, SAG, TABLE, WORLD, check  # noqa: E402

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
swipe, tap_map, camera_shot = sim.install(TOOLS, TMP)
import bench  # noqa: E402
import pattern  # noqa: E402
import phone  # noqa: E402
import scroll  # noqa: E402

sim.use_clock(bench, phone, scroll)
sim.STICK_MM = 0.0      # a tip that skates freely: the bench measures the skating and finds straight down from it
_sleep = sim.Clock.sleep


def sleep_and_yield(self, seconds):     # simulated time, but the listener threads get a moment of real time
    if threading.current_thread() is threading.main_thread():
        _sleep(self, seconds)           # only the arm's thread moves the simulated clock: a watcher that waits does not make time pass
    real_time.sleep(0.0002)


sim.Clock.sleep = sleep_and_yield

W, PAGE_H, TOP_PT, SCREEN_H = 402.0, 714.0, 59.0, 874.0   # the page as Safari shows it: below the status bar, above its own bar
RING_PITCH = 132.0                                        # the wrist as it was held when the rings were shown
J_TRUE = np.array([[2.9, -22.6], [1.4, 2.1], [12.0, 1.9], [24.9, 3.8], [0.1, 0.2]])   # px per degree, as measured on the arm


class SimPage:
    """The page on the simulated phone: canvas scenes, reporting through the real server logic."""

    def __init__(self, server):
        self.server = server
        self.scene, self.serial, self.args, self.cleared = "rings", 0, {}, -1
        self.pending, self.touching, self.last = [], False, None
        self.visible, self.deaf = True, None      # deaf: (x0, y0, x1, y1) page area that registers nothing
        self.syncs = 0
        self.lock = threading.RLock()

    def page_xy(self, uv):
        return np.array([uv[0] * W, uv[1] * SCREEN_H - TOP_PT])

    def report(self, k, xy):
        self.pending.append({"k": k, "x": float(xy[0]), "y": float(xy[1]), "t": sim.now() * 1000.0})
        self.last = xy
        self.sync()

    def down(self, uv):
        xy = self.page_xy(uv)
        ok = 0 <= xy[0] <= W and 0 <= xy[1] <= PAGE_H
        if ok and self.deaf and self.deaf[0] <= xy[0] <= self.deaf[2] and self.deaf[1] <= xy[1] <= self.deaf[3]:
            ok = False
        self.touching = ok
        if ok:
            self.report("down", xy)

    def move(self, uv):
        if self.touching:
            self.report("move", self.page_xy(uv))

    def up(self, seconds, travel):
        if self.touching:
            self.report("up", self.last)
        self.touching = False

    def view(self):
        if self.scene != "grid":
            return {}
        return {"dots": [[round(fx * W), round(fy * PAGE_H)] for fy in self.args["ys"] for fx in self.args["xs"]], "r": self.args["r"]}

    def sync(self):
        with self.lock:
            self.sync_now()

    def sync_now(self):
        self.syncs += 1
        events, self.pending = self.pending, []
        answer = self.server.sync({"sent": sim.now() * 1000.0, "scene": self.scene, "serial": self.serial, "cleared": self.cleared,
                                   "visible": self.visible, "view": self.view(), "events": events,
                                   "geometry": {"w": W, "h": PAGE_H, "sw": 414, "sh": 896, "dpr": 3, "standalone": False, "top": 0, "bottom": 0}})
        if answer["want"]["serial"] != self.serial:
            self.scene, self.args, self.serial = answer["want"]["scene"], answer["want"]["args"], answer["want"]["serial"]
        self.cleared = answer["clear"]

    def draw(self):
        w, h = sim.CANVAS
        img = np.full((h, w, 3), 255, np.uint8)
        cv2.rectangle(img, (150, int((TOP_PT + PAGE_H + 20) * 2)), (w - 150, int((TOP_PT + PAGE_H + 64) * 2)), (120, 120, 120), -1)   # Safari's bar
        cv2.ellipse(img, (w // 2, 60), (120, 34), 0, 0, 360, (20, 20, 20), -1)                                                     # the island
        if self.scene == "grid":
            for x, y in self.view()["dots"]:
                cv2.circle(img, (int(x * 2), int((y + TOP_PT) * 2)), int(self.args["r"] * 2), (0, 0, 0), -1, cv2.LINE_AA)
        return img


class SimLink(phone.Link):
    """The tools' line to the phone server, without a network: the same calls, answered by the server object."""

    def __init__(self, server, page):
        super().__init__(0)
        self.server, self.page, self.dead = server, page, False

    def _call(self, path, body=None, timeout=5.0):
        if self.dead:
            raise phone.NoPhone("dead")
        url = urlparse(path)
        query = parse_qs(url.query)
        if self.page.visible is not None:
            self.page.sync()                       # the page calls all the time
        if url.path == "/state":
            return self.server.state()
        if url.path == "/events":
            real_time.sleep(0.0002)
            return self.server.events_after(int(query["after"][0]), 0.0)
        if url.path == "/layout":
            return self.server.layout or {}
        if url.path == "/want":
            answer = self.server.set_want(body["scene"], body.get("args") or {})
            self.page.sync()
            self.page.sync()
            return answer
        if url.path == "/clear":
            answer = {"clear": self.server.clear()}
            self.page.sync()
            return answer
        raise AssertionError(path)


class MovingCam(sim.FakeCam):
    """The picture moves with the arm: by J_TRUE pixels per degree that a joint is off the taught photo pose."""

    def fresh(self, timeout=3.0):
        f = WORLD.follower
        true_cmd = WORLD.photo_cmd
        off = f.pos[:5] - (true_cmd[:5] + SAG[:5])
        if np.abs(f.goal[:5] - true_cmd[:5]).max() < 6.0:
            WORLD.photo_cmd = f.goal.copy()        # near enough: the phone is in view
        try:
            img = super().fresh(timeout)
        finally:
            WORLD.photo_cmd = true_cmd
        dx, dy = off @ J_TRUE
        if abs(dx) + abs(dy) > 0.01:
            img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), sim.PHOTO_SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return img


camera_shot.open_camera = lambda name=None, size=None, opencv=None, direct=False: MovingCam()


def ring_pose(k, table, miss=(0.0, 0.0), depth=3.0):
    uv = np.array([(0.08, 0.5, 0.92)[(k - 1) % 3], (0.15, 0.5, 0.82)[(k - 1) // 3]]) + miss
    return sim.command_for([*table.to_table(uv), GLASS - depth], pitch=RING_PITCH), uv


def bench_args(command, **kw):
    base = dict(command=command, name="swipe", port=0, approach_s=0.7, up_s=0.25, photo_delay=0.3, rotate=90, seed=1,
                step=0.8, columns=5, rows=7, reach_pt=75.0, skip_pt=22.0, press=0.2, deep=0.45, firm=0.3, check=10,
                swipe_from=0.72, swipe_to=0.30, swipe_press=0.15, drag_s=1.0, down_at=0.22, hold_s=0.3, back_off=0.0, add=False,
                repeat=3, single=False, coast_s=1.6, count=5, no_expand=False, again=False, rings=[5], speed=1.2,
                limit=0.25, late=0.12, first_limit=0.05, start=-1.0, resume=None,
                plumb_limit=0.7, no_plumb=False, like_tries=1, sway=0.0)
    base.update(kw)
    return SimpleNamespace(**base)


def run(fn, args):
    said = io.StringIO()
    real_print = builtins.print

    def tee(*a, **k):
        real_print(*a, **k)
        if k.get("file") is None:
            said.write(" ".join(map(str, a)) + k.get("end", "\n"))

    builtins.print = tee
    try:
        stopped = fn(args)
    finally:
        builtins.print = real_print
    CLOCK.now += 120
    return stopped, said.getvalue()


def setup():
    server = phone.Server(0)
    page = SimPage(server)
    link = SimLink(server, page)
    phone.Link = lambda port=0: link
    WORLD.phone = page
    WORLD.tick = None
    return server, page, link


def teach(page):
    """The gesture and nine rings, shown with the phone in one place; then the phone is moved a little."""
    TABLE.place((255.0, 5.0), 4.0)
    sim.write_gesture(swipe)
    miss = np.random.default_rng(5).normal(0, 0.015, (9, 2))
    points = []
    for k in range(1, 10):
        cmd, uv = ring_pose(k, TABLE, miss[k - 1])
        xy = page.page_xy(uv)
        points.append({"cmd": np.round(cmd, 2).tolist(), "actual": np.round(cmd + SAG, 2).tolist(), "page": [round(float(xy[0]), 1), round(float(xy[1]), 1)]})
    tap_map.save_raw("swipe", {"gesture": "swipe", "taught": "2026-11-30T23:29:29", "p_gain": 16, "points": points})
    TABLE.place((258.0, 1.0), 6.5)        # 5 mm away and 2.5 degrees turned: nobody puts a phone back exactly


def page_to_table(page, xy):
    return TABLE.to_table(np.array([xy[0] / W, (xy[1] + TOP_PT) / SCREEN_H]))


def main():
    server, page, link = setup()
    teach(page)
    gesture = swipe.load_gesture("swipe")
    P = tap_map.paths(gesture)

    print("\n=== the taught lowering is not straight down at the ring poses ===")
    centre, _ = ring_pose(5, TABLE)
    a, b = sim.fk(centre + SAG - 0.5 * P["down"]), sim.fk(centre + SAG + 0.5 * P["down"])
    drift = np.hypot(*(b - a)[:2]) / abs((b - a)[2])
    check(drift > 0.3, f"per millimetre down, the tip travels {drift:.2f} mm sideways (the real arm: about 1)")

    print("\n=== register: how the photo moves with the arm ===")
    stopped, said = run(bench.register, bench_args("register"))
    reg_file = swipe.GESTURES_DIR / "swipe.photo.json"
    check(stopped is None and reg_file.exists(), "the measurement ran through and was stored")
    reg = pattern.Registration.load(json.loads(reg_file.read_text()))
    centre_px = np.array([[420.0, 600.0]])
    got = np.array([reg.shift(centre_px, reg.target + np.eye(5)[j])[0] for j in range(5)])
    worst = np.abs(got - J_TRUE).max()
    check(worst < 3.0, f"pixels per degree found for every joint (largest error {worst:.2f} px/deg; base {got[0].round(1)}, wrist {got[3].round(1)})")
    back = reg.to_reference(reg.from_reference(centre_px, reg.target + [0.3, -0.2, 0.25, 0.1, 0.0]), reg.target + [0.3, -0.2, 0.25, 0.1, 0.0])
    check(np.abs(back - centre_px).max() < 0.05, "to the reference and back gives the same pixel")

    print("\n=== glass: the map, measured through the page's reports ===")
    stopped, said = run(bench.glass, bench_args("glass"))
    check(stopped is None, f"the measurement ran through ({stopped})")
    check("Tap map saved" in said, "the map was written")
    m = tap_map.TapMap.load("swipe", gesture)
    check(m.normals is not None and m.data.get("version") == 2 and len(m.pixels) >= 25, f"a map from the bench, with the direction of every tap: {len(m.pixels)} spots")
    chk = m.data["check"]
    check(chk["reported"] == chk["taps"] and chk["miss_mm"] < 0.6 and chk["worst_mm"] < 1.5,
          f"its own check: {chk['reported']} of {chk['taps']} taps reported, off by {chk['miss_mm']} mm on average, {chk['worst_mm']} at worst")
    check(chk["clean"] == chk["reported"] and chk["slip_mm"] < 0.4, f"pressed on, the tip holds its place: {chk['clean']} of {chk['reported']} are taps to the phone, {chk['slip_mm']} mm of sliding")
    check(m.taps is not m and len(m.taps.pixels) >= 25, f"and a second set of spots, felt straight down, for taps: {len(m.taps.pixels)}")
    m_swipe, m = m, m.taps
    check(0.05 < m.firm < 0.5 and m.lift == 0.75 and m.speed == 1.2, f"a tap presses to {m.firm:+.2f} of the lowering beyond first contact, from {m.lift} above, at {m.speed} per second: as the glass was felt")
    felt = [r for r in json.loads((sorted(swipe.OUT_DIR.glob("bench_*"))[-1] / "results.json").read_text())["results"] if r.get("phase") == 1]
    slides = np.array([r["slide"] for r in felt if r.get("slide")])
    check(len(slides) == 0 or np.hypot(*slides.mean(axis=0)) > 15, f"the skating: measured at {len(slides)} spots (a tip that holds its place gives none)")

    print("\n=== where: how far the phone lies from where the map was measured, and which way ===")
    home_centre, home_turn = np.array([258.0, 1.0]), 6.5

    def offset_of():
        """What the newest run wrote down (two runs within one second share a folder; the later one's file stands)."""
        rows = json.loads((sorted(swipe.OUT_DIR.glob("bench_*"))[-1] / "results.json").read_text())["results"]
        return [r for r in rows if "offset_mm" in r][-1]

    CLOCK.now += 60
    stopped, said = run(bench.where, bench_args("where", store=False))
    off = offset_of()
    check(stopped is None and np.hypot(*off["offset_mm"]) < 0.3 and "lies where the map was measured" in said,
          f"the phone as it lay: {np.hypot(*off['offset_mm']):.2f} mm, no push asked for")
    TABLE.place(home_centre + 3.0 * TABLE.eu - 2.0 * TABLE.ev, home_turn)      # 3 mm towards its right edge, 2 mm towards its top edge
    CLOCK.now += 60
    stopped, said = run(bench.where, bench_args("where", store=False))
    off = offset_of()
    check(stopped is None and abs(off["offset_mm"][0] - 3.0) < 0.3 and abs(off["offset_mm"][1] + 2.0) < 0.3,
          f"moved 3 mm to its right and 2 mm to its top: measured {off['offset_mm'][0]:+.2f} and {off['offset_mm'][1]:+.2f} mm (towards the bottom counts positive)")
    seen_line = [ln for ln in said.splitlines() if "Seen from the phone itself" in ln][0]
    push_line = [ln for ln in said.splitlines() if "To make up for it" in ln][0]
    check("the right side of the display" in seen_line and "its top edge" in seen_line, f"said from the phone's own view:{seen_line}")
    check("the left side of the display" in push_line and "its bottom edge" in push_line, f"and the push back goes the other way:{push_line}")
    TABLE.place(home_centre, home_turn + 1.0)
    CLOCK.now += 60
    stopped, said = run(bench.where, bench_args("where", store=False))
    off = offset_of()
    check(stopped is None and abs(abs(off["turn_deg"]) - 1.0) < 0.2 and np.hypot(*off["offset_mm"]) < 0.4,
          f"turned by one degree about its centre: measured {off['turn_deg']:+.2f} degrees, {np.hypot(*off['offset_mm']):.2f} mm")
    TABLE.place(home_centre, home_turn)
    CLOCK.now += 60

    print("\n=== the map in use: taps aimed at pixels of a photo ===")
    pagemap = pattern.PageMap.load(m.data["page"])
    session = tap_map.Session(gesture, P, SimpleNamespace(yes=True, name="swipe", approach_s=0.7))
    errors, slips, held = [], [], []
    with contextlib.redirect_stdout(io.StringIO()), session as arm:
        f = WORLD.follower
        session.to_rest()
        rng = np.random.default_rng(3)
        for _ in range(12):
            xy = rng.uniform([30, 30], [372, 670])
            pixel = pagemap.to_pixel(xy)[0]
            n0 = len(f.contacts)
            tap_map.tap(arm, P, m.pose(pixel), SimpleNamespace(approach_s=0.7, down_s=0.25, up_s=0.25, tap_s=0.12),
                        normal=m.normal(pixel), deep=m.firm, lift=m.lift, speed=m.speed)
            if len(f.contacts) == n0:
                errors.append(99.0)
                continue
            c = f.contacts[-1]
            errors.append(float(np.hypot(*(TABLE.to_table(c["uv"]) - page_to_table(page, xy)))))
            slips.append(c["travel"])
            held.append(c["seconds"])
    check(max(errors) < 1.2, f"twelve taps through the map land {np.mean(errors):.2f} mm off on average, {max(errors):.2f} at worst")
    check(max(slips) < 0.6 and max(held) < 0.8, f"they slide {max(slips):.2f} mm at most and last {max(held):.2f} s: taps, not drags")
    with contextlib.redirect_stdout(io.StringIO()), tap_map.Session(gesture, P, SimpleNamespace(yes=True, name="swipe", approach_s=0.7)) as arm:
        f = WORLD.follower
        pixel = pagemap.to_pixel([200, 350])[0]
        n0 = len(f.contacts)
        tap_map.tap(arm, P, m_swipe.pose(pixel), SimpleNamespace(approach_s=0.7, down_s=0.25, up_s=0.25, tap_s=0.12), deep=0.3, lift=m_swipe.lift, speed=m_swipe.speed)
        old = f.contacts[-1]["travel"] if len(f.contacts) > n0 else 0.0
    check(old > 1.0, f"(the same tap along the taught lowering slides {old:.1f} mm)")

    print("\n=== guards ===")
    # a touch while the stylus should be in the air stops the run at once
    def poke(bench_obj):
        bench_obj.to_photo()
        page.touching = True
        page.report("down", np.array([200.0, 300.0]))      # something touches the glass while the arm hovers in the photo pose
        for _ in range(100):
            bench_obj.arm.hold(0.1, swipe.TAG["photo"])
        return "not stopped"

    b = bench.Bench(bench_args("where"))
    result = {}
    stopped = b.run(lambda: result.setdefault("r", poke(b)))
    check(stopped is not None and "in the air" in stopped and "r" not in result, f"a touch in the air stops the arm: {stopped}")
    CLOCK.now += 60
    page.touching = False
    # the page leaves the screen
    b = bench.Bench(bench_args("where"))

    def lose(bench_obj):
        page.visible = False
        for _ in range(100):
            bench_obj.arm.hold(0.1, swipe.TAG["photo"])

    stopped = b.run(lambda: lose(b))
    page.visible = True
    check(stopped is not None and "no longer in front" in stopped, f"the page gone from the screen stops the arm: {stopped}")
    CLOCK.now += 60
    # the phone is moved during the measurement
    moved = {"n": 0}
    real_probe = bench.Bench.probe

    def probe_and_move(self, *a, **k):
        moved["n"] += 1
        if moved["n"] == 14:
            TABLE.place((258.0 + 30.0, 1.0 + 25.0), 6.5)   # somebody shoves the phone four centimetres
        return real_probe(self, *a, **k)

    bench.Bench.probe = probe_and_move
    before = (swipe.GESTURES_DIR / "swipe.tapmap.json").read_text()
    stopped, said = run(bench.glass, bench_args("glass"))
    bench.Bench.probe = real_probe
    TABLE.place((258.0, 1.0), 6.5)
    check(stopped is not None and ("no longer lies where it lay" in stopped or "does not fit" in stopped or "o glass felt" in stopped or "outside" in stopped),
          f"a phone shoved away during the measurement stops it: {stopped}")
    check((swipe.GESTURES_DIR / "swipe.tapmap.json").read_text() == before, "and the map on disk stays the earlier one")
    # a deaf spot is skipped, not pressed harder
    page.deaf = (40, 470, 150, 610)
    stopped, said = run(bench.glass, bench_args("glass", check=4))
    page.deaf = None
    check(stopped is None and said.count("nothing felt") + said.count("not reported") >= 1,
          f"where the glass does not answer, the spot is left out ({said.count('nothing felt')} probes, {said.count('not reported')} taps without an answer)")
    m = tap_map.TapMap.load("swipe", gesture)
    check(len(m.pixels) >= 20, f"and the map is made of the rest: {len(m.pixels)} spots")

    print("\n=== tune: the tap tries variants of itself and the page grades them ===")
    stopped, said = run(bench.glass, bench_args("glass", check=4))     # a clean map to tune on
    before = json.loads(tap_map.map_path("swipe").read_text()).get("peck")
    stopped, said = run(bench.tune, bench_args("tune", pool=3, rounds=2, taps=2, final=3, margin=0.08, apply=False))
    check(stopped is None and "Comparison tap by tap" in said, "tuning ran through: two rounds and the comparison with what the map had")
    check(said.count("grade ") >= 3 + 4 + 2, "every variant got its grade")
    check(json.loads(tap_map.map_path("swipe").read_text()).get("peck") == before, "without --apply the map stays as it was")

    print("\n=== the bench's map under scroll.py, on the simulated X app ===")
    stopped, said = run(bench.glass, bench_args("glass", check=4))     # a clean map again
    m = tap_map.TapMap.load("swipe", gesture)
    feed = WORLD.phone = sim_feed.FeedPhone()
    WORLD.tick = sim_feed.Reader(swipe.OUT_DIR).tick
    sargs = scroll.build_parser().parse_args(["--count", "6", "--like", "--max-likes", "3", "--yes"])
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        scroll.run(sargs)
    WORLD.tick = None
    out = sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1]
    summary = json.loads((out / "summary.json").read_text())
    acts = json.loads((out / "actions.json").read_text())
    text = said.getvalue()
    check(summary["swipes_done"] == 6 and not summary["lost"], f"six swipes over the map, laid onto the display ({feed.swipes} scrolled the feed, to {feed.scroll:.0f} points)")
    check("follows the display" in text and "as measured" in text, "it says so: the swipe follows the display, taps go as they were measured")
    likes = [n for n in acts["likes"] if n["mode"] == "like"]
    hit = [feed.posts[i].handle for kind, i in feed.taps if kind == "like"]
    check(len(likes) >= 1 and len(hit) == len(likes) and all(n.get("confirmed") for n in likes), f"likes landed on the hearts: {hit}")
    check(not any(kind == "open" for kind, _ in feed.taps), "no tap opened a post by accident")
    strokes = [c for c in WORLD.follower.contacts if c["travel"] > 20]
    check(len(strokes) >= 6 and all(c["seconds"] > 0.6 for c in strokes[-6:]), f"the swipes drag {np.mean([c['travel'] for c in strokes[-6:]]):.0f} mm over the glass")

    print("\n=== an opened post that has hidden its bar: pull it down, then tap Back ===")
    feed = WORLD.phone = sim_feed.FeedPhone()
    feed.hide_bar_on_open, feed.tap_swipes = True, {2}
    WORLD.tick = sim_feed.Reader(swipe.OUT_DIR).tick
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        scroll.run(scroll.build_parser().parse_args(["--count", "4", "--yes"]))
    WORLD.tick = None
    out = sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1]
    summary, text = json.loads((out / "summary.json").read_text()), said.getvalue()
    kinds = [k for k, _ in feed.taps]
    check("is hidden" in text, "a post opened (its \"Show more\" leads to its page), and its bar is seen to be missing")
    check("tapped where the hidden arrow would be" not in kinds, "nothing is tapped where the arrow is not")
    check("pulled down" in kinds and "back" in kinds and kinds.index("pulled down") < kinds.index("back") and feed.opened is None,
          f"pulled down first, then Back: {kinds}")
    check(not summary["lost"] and summary["swipes_done"] == 4 and "reveal" in summary["kinds"], f"the run goes on to its end ({summary['kinds']})")

    print("\n" + ("ALL OK" if not check.failed else f"{check.failed} FAILED"))
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
