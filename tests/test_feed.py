"""Hardware-free test of bench.py swipes and bench.py loop: the page shows a feed (the simulated X app of
sim_feed.py, full screen), reports its touches, its scrolling, what its buttons did and where everything is.

Run:  <venv>/bin/python test_feed.py <repo>/tools <tmpdir>
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bench as tb  # noqa: E402
from test_bench import WORLD, bench, check, phone, sim, sim_feed, swipe, tap_map  # noqa: E402

tb.PAGE_H, tb.TOP_PT = 874.0, 0.0        # the page fills the screen, as when it is opened from the home screen
DEBUG = False


class FeedPage(tb.SimPage):
    """The page, with a feed scene: the simulated X app, reporting the way tools/phone_page.html does."""

    def __init__(self, server):
        super().__init__(server)
        self.feed, self.dirty, self.seen_taps = None, True, 0

    def act(self, what, **more):
        self.pending.append({"k": "act", "what": what, "t": sim.now() * 1000.0, **more})

    def down(self, uv):
        with self.lock:
            return self._down(uv)

    def _down(self, uv):
        if self.scene != "feed":
            return super().down(uv)
        self.touching = True
        self.pending.append({"k": "scroll", "y": self.feed.scroll, "on": "home", "t": sim.now() * 1000.0})
        self.feed.down(uv)
        self.report("down", self.page_xy(uv))

    def move(self, uv):
        with self.lock:
            return self._move(uv)

    def _move(self, uv):
        if self.scene != "feed":
            return super().move(uv)
        self.feed.move(uv)
        self.report("move", self.page_xy(uv))

    def up(self, seconds, travel):
        with self.lock:
            return self._up(seconds, travel)

    def _up(self, seconds, travel):
        if self.scene != "feed":
            return super().up(seconds, travel)
        feed = self.feed
        was = feed.opened
        if DEBUG and travel < 5.0:
            print(f"     [touch ends: {seconds:.2f} s, slid {travel:.2f} mm, at {None if feed.touch0 is None else (feed.touch0 * [402, 874]).round(0)}]")
        feed.up(seconds, travel)
        self.pending.append({"k": "scroll", "y": feed.scroll, "on": "home", "t": sim.now() * 1000.0})
        for kind, i in feed.taps[self.seen_taps:]:
            if kind in ("like", "unlike"):
                self.act(kind, post=i)
            elif kind == "back":
                self.act("back", to="home")
            elif kind == "show more":
                self.act("detail" if feed.opened is not None else "expand", post=i)
            elif feed.opened is not None and was is None:
                self.act("detail", post=i)
            else:
                self.act("tap", on="nothing")
        self.seen_taps = len(feed.taps)
        self.dirty = True
        self.report("up", self.last)
        self.touching = False

    def layout(self):
        feed = self.feed
        out = {"t": sim.now() * 1000.0, "moving": False, "w": tb.W, "h": tb.PAGE_H, "y": feed.scroll, "posts": []}
        if feed.opened is not None:
            p = feed.posts[feed.opened]
            return {**out, "screen": "detail", "open": feed.opened, "bar": True, "back": [14, 62, 50, 94],
                    "post": {"id": feed.opened, "name": p.author, "handle": p.handle, "text": p.text, "topic": "?", "interest": p.interest,
                             "liked": p.liked, "like": None}}
        top = feed.top
        for i, p in enumerate(feed.posts):
            if p.bottom < top or p.top > top + tb.PAGE_H:
                continue
            lines, clipped = feed.lines_of(p)
            shown = " ".join(lines) + ("..." if clipped else "")
            hx0, hy0, hx1, hy1 = p.heart
            out["posts"].append({"id": i, "box": [0, p.top - top, tb.W, p.bottom - top], "name": p.author, "handle": p.handle, "age": p.age,
                                 "text": p.text, "shown": shown, "topic": "?", "interest": 0.0 if p.ad else p.interest, "ad": p.ad,
                                 "long": bool(p.clip), "opens": p.opens, "expanded": p.expanded, "liked": p.liked,
                                 "media": "image" if p.media else "none", "text_box": [62, p.top - top + 32, 386, p.top - top + 32 + 20 * len(lines)],
                                 "more": [p.more[0], p.more[1] - top, p.more[2], p.more[3] - top] if p.more else None, "media_box": None,
                                 "acts": {"like": [hx0 + 6, hy0 + 6 - top, hx0 + 24, hy1 - 6 - top]}})
        return {**out, "screen": "home", "open": None, "bar": False, "top": 54.0}

    def sync_now(self):
        self.syncs += 1
        events, self.pending = self.pending, []
        body = {"sent": sim.now() * 1000.0, "scene": self.scene, "serial": self.serial, "cleared": self.cleared, "visible": self.visible,
                "view": self.view(), "events": events,
                "geometry": {"w": tb.W, "h": tb.PAGE_H, "sw": 402, "sh": 874, "dpr": 3, "standalone": True, "top": 0, "bottom": 0}}
        if self.scene == "feed" and self.dirty:
            body["layout"], self.dirty = self.layout(), False
        answer = self.server.sync(body)
        if answer["want"]["serial"] != self.serial:
            fresh = (answer["want"]["scene"], answer["want"]["args"]) != (self.scene, self.args)
            self.scene, self.args, self.serial = answer["want"]["scene"], answer["want"]["args"], answer["want"]["serial"]
            if self.scene == "feed" and (fresh or self.feed is None):
                self.feed, self.seen_taps, self.dirty = sim_feed.FeedPhone(), 0, True
        self.cleared = answer["clear"]

    def draw(self):
        return self.feed.draw() if self.scene == "feed" else super().draw()


def main():
    server = phone.Server(0)
    page = FeedPage(server)
    link = tb.SimLink(server, page)
    phone.Link = lambda port=0: link
    WORLD.phone, WORLD.tick = page, None
    tb.teach(page)
    gesture = swipe.load_gesture("swipe")

    print("\n=== the map, measured on a page that fills the screen ===")
    stopped, said = tb.run(bench.glass, tb.bench_args("glass", check=6))
    m = tap_map.TapMap.load("swipe", gesture)
    check(stopped is None and m.normals is not None and m.data["page"]["geometry"]["h"] == 874.0, f"measured: {len(m.pixels)} spots ({stopped})")

    print("\n=== swipes: variants on the feed, measured by the page ===")
    stopped, said = tb.run(bench.swipes, tb.bench_args("swipes", repeat=2))
    out = sorted(swipe.OUT_DIR.glob("bench_*"))[-1]
    rows = json.loads((out / "results.json").read_text())["results"]
    check(stopped is None and len(rows) == 26, f"thirteen variants, two swipes each: {len(rows)} swipes ({stopped})")
    felt = [r for r in rows if r["touched"]]
    light = [r for r in rows if r["variant"].get("swipe_press", 0) < 0]
    dragged = np.array([r["dragged_pt"] for r in felt])
    check(len(felt) == len(rows) - len(light) and not any(r["touched"] for r in light) and dragged.min() > 200,
          f"every swipe was felt and scrolled the feed, {dragged.min():.0f} to {dragged.max():.0f} points; the variant lighter than first contact was not (this arm has no play)")
    check(all(not r["opened"] for r in rows), "none of them opened a post")
    check((out / "best.json").exists() and "Calmest" in said, "the calmest variant is named and stored")
    check(page.feed.swipes == len(felt) and page.feed.opened is None, f"the feed counted the same ({page.feed.swipes}) and still shows its timeline")
    slow = [r for r in rows if r["variant"].get("drag_s") == 1.5]
    check(slow and all(r["contact_s"] > 1.2 for r in slow), f"a variant changes what it says: drag_s 1.5 keeps the stylus down {slow[0]['contact_s']:.2f} s")

    print("\n=== classic: the taught swipe, measured on the copy of the feed ===")
    link.show("feed", seed=4)
    stopped, said = tb.run(bench.classic, tb.bench_args(
        "classic", press=1.0, press_start=None, reach=0.0, land_at=None, land_press=0.6, lift_back=0.1, no_relax=False, down_s=0.25,
        settle_s=0.1, sweep=None, profile=None, land_from_line=None, offset=None, long=False, plumb=None, plumb_from=0.0, higher=0.0, repeat=2, coast_s=1.2))
    check(stopped is None and "felt 2/2" in said, "the taught swipe (bench.py classic) is driven on the copy of the feed and felt both times")
    stopped, said = tb.run(bench.classic, tb.bench_args(
        "classic", press=0.4, press_start=None, reach=0.0, land_at=None, land_press=0.6, lift_back=0.1, no_relax=False, down_s=0.25,
        settle_s=0.1, sweep=None, profile="-0.3:0.0,-0.2:0.0,-0.05:1.0,1:1.0", land_from_line=None, offset=None, long=False, plumb=None, plumb_from=0.0, higher=0.0, repeat=2,
        coast_s=1.2))
    check(stopped is None and "felt 2/2" in said, "... and with a press profile that flies in from before the taught start")

    print("\n=== swipes: a swipe that opens a post is noticed, and the feed is brought back ===")
    link.show("feed", seed=5)             # a fresh feed, at its top
    page.feed.tap_swipes = {2}
    stopped, said = tb.run(bench.swipes, tb.bench_args("swipes", repeat=3, single=True, seed=5))
    out = sorted(swipe.OUT_DIR.glob("bench_*"))[-1]
    rows = json.loads((out / "results.json").read_text())["results"]
    check(stopped is None and [bool(r["opened"]) for r in rows] == [False, True, False], f"the second swipe opened a post: {[r['opened'] for r in rows]}")
    check(page.feed.opened is None and ("back", ) in [(k,) for k, _ in page.feed.taps], "the bench tapped Back where the page said the arrow is")
    check("opened 1" in said and "Calmest" not in said, "the tally says so, and no variant with an opened post is called the calmest")

    print("\n=== loop: the whole act, the page standing in for the reader ===")
    link.show("feed", seed=2)             # a fresh feed
    stopped, said = tb.run(bench.loop, tb.bench_args("loop", count=6))
    out = sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1]
    summary = json.loads((out / "bench.json").read_text())
    feed = page.feed
    check(stopped is None and summary["swipes"] == 6 and summary["photos"] >= 7, f"six swipes, {summary['photos']} photos ({stopped})")
    liked = [feed.posts[i].handle for kind, i in feed.taps if kind == "like"]
    print("     taps on the feed:", feed.taps)
    check(summary["likes_meant"] >= 2 and summary["likes_on_page"] == summary["likes_meant"] == len(liked) and summary["unlikes_on_page"] == 0,
          f"likes: {summary['likes_meant']} meant, {summary['likes_on_page']} arrived on the page ({liked}), none taken back")
    check(all(feed.posts[i].interest >= 0.8 and not feed.posts[i].ad for kind, i in feed.taps if kind == "like"), "only posts the reading called interesting")
    check(summary["ends_in"] == "home" and summary["scrolled_pt"] > 1000, f"it ends in the timeline, {summary['scrolled_pt']:.0f} points further down")
    check(len(list(out.glob("[0-9][0-9][0-9].json"))) == summary["photos"], "every photo got its reading from the page")
    check(not (swipe.OUT_DIR / "liked.json").exists() and (out / "liked.json").exists(), "these likes stay out of the record of real likes")
    check("Log:" in said and "Likes:" in said, "the tally is printed")

    print("\n=== loop, a rough one: swipes that open posts, a Back that is swallowed, a heart that opens the post, hidden bars ===")
    link.show("feed", seed=7)
    feed = page.feed
    feed.tap_swipes, feed.back_fails, feed.like_misses, feed.hide_bar_on_open = {3, 9}, 1, 1, True
    stopped, said = tb.run(bench.loop, tb.bench_args("loop", count=16, seed=7))
    out = sorted(swipe.OUT_DIR.glob("swipe_test_*"))[-1]
    summary = json.loads((out / "bench.json").read_text())
    kinds = [k for k, _ in feed.taps]
    print("     what the feed saw:", kinds)
    check(stopped is None and summary["swipes"] == 16 and summary["ends_in"] == "home", f"sixteen swipes, and it ends in the timeline ({stopped}; {summary['returns']})")
    check(kinds.count("opened by a swipe") >= 1 and "opened instead of liked" in kinds and "back swallowed" in kinds, "all the mishaps happened")
    check(kinds.count("back") >= 3 and "tapped where the hidden arrow would be" not in kinds and kinds.count("pulled down") >= 3,
          f"every opened post was pulled down and left again ({kinds.count('pulled down')} pulls, {kinds.count('back')} taps on Back)")
    check(summary["unlikes_on_page"] == 0 and summary["likes_on_page"] >= 3, f"{summary['likes_on_page']} likes arrived, none was taken back")

    print("\n=== night: everything in a row ===")
    link.show("feed", seed=3)
    stopped, said = tb.run(bench.night, tb.bench_args("night", count=3, repeat=1, check=4))
    check(stopped is None and all(t in said for t in ("=== Photo registration ===", "=== Tap map ===", "=== Swipe ===", "=== The whole act ===")),
          f"register, glass, swipes, loop ran through ({stopped})")
    stopped, said = tb.run(bench.night, tb.bench_args("night", count=2, repeat=1, check=4, single=True))
    check(stopped is None and "Photo registration: already measured" in said, "the second night skips the photo pose measurement")

    print("\n" + ("ALL OK" if not check.failed else f"{check.failed} FAILED"))
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
