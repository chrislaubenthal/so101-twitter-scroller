"""Hardware-free test of tools/scroll.py: the whole act in the simulated world, with the real text recognition.

Run:  <venv>/bin/python test_scroll.py <repo>/tools <tmpdir>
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
from sim_world import CLOCK, GLASS, WORLD, check  # noqa: E402

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
swipe, tap_map, camera_shot = sim.install(TOOLS, TMP)
import scroll  # noqa: E402

sim.use_clock(scroll)
HOT = {"jonasbuilds", "felixstern", "NilsArvidCo", "tbecker", "adali"}   # interest 0.8 and more, no ad


def args(**kw):
    base = dict(name="swipe", count=6, like=False, max_likes=3, threshold=0.8, no_expand=False, probe_s=1.2, back_tries=3,
                read_wait_s=12.0, rotate=None, press=1.0, length=1.0, drag_s=1.0, down_at=0.22, up_at=0.80, classic=False, arc=False, back_off=0.0, swipe_press=0.15,
                hold_s=0.35, settle_s=0.1, full_pose=False, down_s=0.25, up_s=0.25, tap_s=0.12, approach_s=0.7,
                photo_delay=0.6, steady_s=1.5, camera="", opencv=None, size=None, yes=True, port=8767,
                follow=False, swipe_from=0.72, swipe_to=0.30)
    base.update(kw)
    return SimpleNamespace(**base)


def act(reader=True, **kw):
    """One run of scroll.py. Returns (phone, follower, run folder, what was printed)."""
    phone = WORLD.phone = kw.pop("phone", None) or sim_feed.FeedPhone()
    for key in ("tap_swipes", "back_fails", "like_misses"):
        if key in kw:
            setattr(phone, key, kw.pop(key))
    WORLD.tick = sim_feed.Reader(swipe.OUT_DIR, **kw.pop("read", {})).tick if reader else None
    said = io.StringIO()
    real_print = builtins.print

    def tee(*a, **k):
        real_print(*a, **k)
        if k.get("file") is None:
            said.write(" ".join(map(str, a)) + k.get("end", "\n"))

    builtins.print = tee
    t0 = CLOCK.now
    try:
        scroll.run(args(**kw))
    finally:
        builtins.print = real_print
        WORLD.tick = None
    folder = sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1]
    real_print(f"     ({CLOCK.now - t0:.0f} s of simulated time, {len(list(folder.glob('[0-9]*.jpg')))} photos)")
    CLOCK.now += 120                                   # the next run gets a folder of its own
    return phone, WORLD.follower, folder, said.getvalue()


def handles(phone, what):
    return [phone.posts[i].handle for kind, i in phone.taps if kind == what]


def load(folder, name):
    return json.loads((folder / name).read_text())


def prepare():
    print("\n=== a measured tap map (nine rings, calibrate in the simulated world) ===")
    WORLD.phone = sim.PagePhone()
    sim.write_gesture(swipe)
    try:
        scroll.run(args())
        check(False, "scroll.py without a tap map must refuse")
    except SystemExit as e:
        check("tap_map.py teach" in str(e) and WORLD.follower is None, "no tap map: refuses before the arm is switched on")
    sim.write_points(tap_map)
    with contextlib.redirect_stdout(io.StringIO()):
        tap_map.calibrate(SimpleNamespace(**{**vars(args()), "rotate": 90}))
    m = tap_map.TapMap.load("swipe")
    check(len(m.pixels) == 9, f"nine points measured; scatter {m.accuracy()['mm']:.2f} mm")
    try:
        scroll.run(args(rotate=0))
        check(False, "another rotation than the map's must refuse")
    except SystemExit as e:
        check("--rotate 90" in str(e), "another rotation than the map's: refuses")


def test_rehearsal():
    print("\n=== rehearsal: six swipes, nothing is liked ===")
    phone, f, folder, said = act(count=6)
    taps = [kind for kind, _ in phone.taps]
    check(phone.swipes == 6, f"six swipes scrolled the feed ({phone.swipes}), to {phone.scroll:.0f} points")
    check("like" not in taps and "unlike" not in taps, f"no heart was touched: {sorted(set(taps))}")
    acts = load(folder, "actions.json")
    probes = [n["handle"] for n in acts["likes"]]
    check(all(n["mode"] == "probe" for n in acts["likes"]) and len(probes) >= 3 and set(probes) <= HOT,
          f"probes only, and only for interesting posts: {probes}")
    check(len(probes) == len(set(probes)), "no post probed twice")
    check(handles(phone, "show more") == ["jonasbuilds", "felixstern"], f"both «Show more» tapped, each once: {handles(phone, 'show more')}")
    check(phone.posts[1].expanded, "the first one unfolded in place")
    check([e["result"] for e in acts["expanded"]] == ["expanded", "opened"], f"results noted: {[e['result'] for e in acts['expanded']]}")
    check(handles(phone, "back") == ["felixstern"] and phone.opened is None, "the long post opened, was photographed, and Back closed it")
    check(not any(k.startswith("opened") or k == "another button" or k.startswith("nothing") for k in taps),
          f"no tap went astray: {taps}")
    summary = load(folder, "summary.json")
    check(summary["swipes_done"] == 6 and summary["probes"] == len(probes) and summary["likes"] == 0 and not summary["lost"], "summary.json agrees")
    check(load(folder, "status.json")["state"] == "over", "status.json ends with 'over'")
    check("Rehearsal" in said and "Expanded." in said and "Back in the feed." in said, "says what it does")
    check(not f.connected and WORLD.cam.released, "arm and camera released")
    # the hover over a heart: over the glass, never on it
    hover = [sim.fk(q + sim.SAG) for q in f.sent]
    check(len([c for c in f.contacts if c["travel"] < 2.5]) == len([k for k in taps]), "every tap contact is accounted for by the phone")
    return folder


def test_likes():
    print("\n=== real likes, at most two ===")
    phone = sim_feed.FeedPhone()
    next(p for p in phone.posts if p.handle == "felixstern").liked = True     # interesting, but liked already
    phone, f, folder, said = act(count=7, like=True, max_likes=2, phone=phone)
    liked = handles(phone, "like")
    check(len(liked) == 2 and set(liked) <= HOT, f"two likes, both on interesting posts: {liked}")
    check("unlike" not in [k for k, _ in phone.taps], "no like was taken back")
    check("felixstern" not in liked and "already liked" in said, "the post that was liked already was left alone, and it says so")
    acts = load(folder, "actions.json")
    real = [n for n in acts["likes"] if n["mode"] == "like"]
    check([n["handle"] for n in real] == liked and all(n["confirmed"] for n in real), "both likes noted and confirmed by the pink heart")
    check("Limit of" in said and len(real) == 2, "the cap of two is announced and kept")
    check(not any(k.startswith("opened") or k == "another button" for k, _ in phone.taps), "no tap went astray")
    for n in real:   # the note must point at the reading it was decided on
        reading = load(folder, f"{n['photo']:03d}.json")
        check(reading["posts"][n["index"]]["handle"] == n["handle"], f"like of @{n['handle']}: photo and index point at that post")
    sys.path.insert(0, str(TOOLS))
    import read_feed
    readings = [load(folder, p.name) for p in sorted(folder.glob("[0-9][0-9][0-9].json"))]
    posts = read_feed.merge(readings, acts)
    marked = [p["handle"] for p in posts if p["liked"] == "like"]
    check(sorted(marked) == sorted(liked), f"the merged list marks exactly the liked posts: {marked}")
    full = next(p for p in posts if p["handle"] == "jonasbuilds")
    check("calibration routine" in full["text"], "the unfolded post is in the list with its full text")

    print("\n=== a second run with real likes: what was liked before is left alone ===")
    phone2, f, folder, said = act(count=7, like=True, max_likes=2)       # a fresh phone: its hearts are grey again
    again = handles(phone2, "like")
    check(len(again) == 2 and not set(again) & set(liked) and set(again) <= HOT,
          f"two other interesting posts are liked ({again}), the two from the run before are not tapped again")
    remembered = [e["handle"] for e in load(swipe.OUT_DIR, "liked.json")]
    check(remembered == liked + again, f"outputs/liked.json remembers all four: {remembered}")
    phone3, f, folder, said = act(count=4, max_likes=2)                  # a rehearsal may point at them again
    check(len(load(folder, "actions.json")["likes"]) >= 1 and "like" not in [k for k, _ in phone3.taps], "a rehearsal still points at posts that were liked before")


def test_accident():
    print("\n=== swipe 2 lands as a tap and opens a post ===")
    phone, f, folder, said = act(count=4, tap_swipes={2})
    check(handles(phone, "opened by a swipe") != [] and phone.opened is None, "the post was opened by the swipe and closed again")
    check("A post is open" in said and "Back in the feed." in said, "noticed on this computer, without waiting for the reading")
    acts = load(folder, "actions.json")
    check(any(r["result"] == "feed" and r["taps"] == 1 for r in acts["returns"]), "one tap on Back, noted")
    check(phone.swipes == 4, "all four swipes were driven")

    print("\n=== Back is swallowed twice, then works ===")
    phone, f, folder, said = act(count=3, tap_swipes={1}, back_fails=2)
    check(phone.opened is None and [k for k, _ in phone.taps].count("back swallowed") == 2, "third tap on Back closed the post")

    print("\n=== Back never works ===")
    phone, f, folder, said = act(count=3, tap_swipes={1}, back_fails=9)
    summary = load(folder, "summary.json")
    check(summary["lost"] and summary["swipes_done"] == 1, "the run ends after three taps on Back")
    check("still shows no feed" in said and not f.connected, "says so, and the arm is switched off")
    check(np.abs(f.torque_off_pose - (f.sent[0] + sim.SAG)).max() < 1.5, "arm back where it was found")


def test_like_miss():
    print("\n=== a tap on a heart opens the post instead ===")
    (swipe.OUT_DIR / "liked.json").unlink(missing_ok=True)     # a clean slate: nothing liked before
    phone, f, folder, said = act(count=3, like=True, like_misses=1)
    acts = load(folder, "actions.json")
    first = acts["likes"][0]
    check(first["mode"] == "like" and first["confirmed"] is False, "the first like is noted as not confirmed")
    check("opened the post instead of liking it" in said and phone.opened is None, "noticed, and Back closed the post")
    missed = first["handle"]
    check(missed not in [e["handle"] for e in load(swipe.OUT_DIR, "liked.json")] if (swipe.OUT_DIR / "liked.json").exists() else True,
          f"the post that was not liked (@{missed}) is not remembered as liked")


def test_no_reader():
    print("\n=== nobody reads the photos ===")
    phone, f, folder, said = act(count=4, reader=False)
    check("Nobody reads the photos" in said, "says that nobody is reading, and what to start")
    check(load(folder, "actions.json")["likes"] == [], "without readings no likes and no probes")
    check(handles(phone, "show more") != [], "«Show more» still works: it is decided on this computer")
    check(phone.swipes == 4, "all four swipes were driven")


def test_feed_only():
    print("\n=== --feed-only: with nobody watching, a swipe needs a screen that is plainly the feed ===")
    reader = {"says": None}
    lone = SimpleNamespace(unsure=scroll.UNSURE_MAX, reading=lambda wait=True: reader["says"])   # what plainly_feed uses of a run

    def plain(rows=(), opened=False, side=False, long_text=False):
        return scroll.Run.plainly_feed(lone, SimpleNamespace(opened=opened, rows=list(rows), side=side, long_text=long_text))

    check(not plain(), "the first screen of a run needs proof: no row of buttons and no reading, so no swipe")
    check(plain(rows=["a row"]) and lone.unsure == 0, "a row of buttons found on this computer is proof")
    check(plain() and not plain(), "after proof, one screen without it passes (a tall picture fills it); the second in a row does not")
    reader["says"] = {"screen": "feed", "posts": []}
    check(plain() and lone.unsure == 0, "the reader calling the photo a feed is proof as well")
    reader["says"] = {"screen": "other", "posts": []}
    check(plain() and not plain(), "a reading that says the photo shows something else is no proof")
    check(not plain(rows=["a row"], opened=True), "an opened post is never the feed, whatever else is found on it")
    check(plain(long_text=True) and lone.unsure == 0, "one long post filling the screen under the feed's «+» button is proof, whatever the reader calls it")
    check(not plain(rows=["a row"], side=True), "with the menu from the left edge open the screen is never the feed")

    def feed_with_picture(tall):
        post = sim_feed.post
        return sim_feed.FeedPhone([post("Ada Li", "adali", "4h", "Short one, to begin with.", 0.1),
                                   post("Lena Fischer", "lenaf", "5h", "A very tall picture.", 0.1, media=tall)]
                                  + [post(f"Filler {i}", f"filler{i}", f"{i}h", f"Filler post number {i}, nothing in particular.", 0.05)
                                     for i in range(1, 30)])

    def rows_seen(said):
        return ["no button row" not in line for line in said.splitlines() if line.startswith("Photo")]

    phone, f, folder, said = act(count=3, feed_only=True, reader=False, phone=feed_with_picture(1030))
    summary = load(folder, "summary.json")
    check(rows_seen(said)[:3] == [True, False, True] and summary["swipes_done"] == 3 and not summary["lost"],
          f"a picture one screen tall: that screen shows no row of buttons, the run swipes on once and goes on to its end ({rows_seen(said)})")
    phone, f, folder, said = act(count=5, feed_only=True, reader=False, phone=feed_with_picture(1500))
    summary = load(folder, "summary.json")
    check(rows_seen(said) == [True, False, False] and summary["swipes_done"] == 2 and summary["lost"] and phone.swipes == 2,
          f"a picture two screens tall: after the second screen without proof the run ends, two swipes driven ({rows_seen(said)})")
    check("--feed-only" in said and "no feed that can be recognised" in said and not f.connected, "it says why, and the arm is switched off")
    page = sim.PagePhone()
    phone, f, folder, said = act(count=3, feed_only=True, reader=False, phone=page)
    summary = load(folder, "summary.json")
    check(summary["swipes_done"] == 0 and summary["lost"] and page.touches == [] and "--feed-only" in said,
          "another page than the feed in front: not one swipe, the glass is never touched")
    phone, f, folder, said = act(count=3, feed_only=True)
    check(load(folder, "summary.json")["swipes_done"] == 3 and phone.swipes == 3, "on the feed itself, with the reader alongside, nothing changes")


def test_stop():
    print("\n=== Ctrl+C in the middle ===")
    WORLD.stop_at = 900
    try:
        phone, f, folder, said = act(count=6)
    finally:
        WORLD.stop_at = None
    check("Stopped" in said and not f.connected, "stopped, arm switched off")
    check(np.abs(f.torque_off_pose - (f.sent[0] + sim.SAG)).max() < 1.5, "arm back where it was found")
    check((folder / "summary.json").exists(), "summary.json written, so the reader knows the run is over")


if __name__ == "__main__":
    prepare()
    test_rehearsal()
    test_likes()
    test_accident()
    test_like_miss()
    test_no_reader()
    test_feed_only()
    test_stop()
    print("\n" + ("ALL OK" if not check.failed else f"{check.failed} FAILED"))
    sys.exit(1 if check.failed else 0)
