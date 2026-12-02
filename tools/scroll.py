"""The whole act: the arm scrolls the feed, looks at every screen, and does what a reader would do.

After every swipe the arm returns to the photo pose and a photo is taken. Then, in this order:

    1. Back        A post was opened by accident (the swipe landed as a tap): tap the Back arrow.
    2. Show more   A post is shortened: tap "Show more" and photograph the full text. If that opens
                   the post instead (long posts do), photograph it there and go back.
    3. Wait        for the reading of the newest photo (read_feed.py --watch or live_page.py runs
                   alongside and writes NNN.json: the posts, and how interesting each one is).
    4. Like        Posts at or above --threshold get a like. Without --like this is a rehearsal:
                   the stylus only hovers over the heart.
    5. Swipe       on to the next screen.

Steps 1 and 2 are decided on this computer within a fraction of a second (look.py); only the
judgement of what is interesting waits for the cloud model. Every tap goes through the tap map
(tap_map.py), so the arm can reach whatever the camera sees.

Before every photo the arm comes into the photo pose the same way (the base joint from one side, the
others steered onto their measured angles): left to itself it stops up to three degrees off, depending
on where it came from, and the camera on it then sees everything 5 mm displaced.

An opened post that has been scrolled hides its title bar, and the Back arrow with it. Then the arm
pulls the page down a little first, which brings the bar back.

With a map measured on the test bench (bench.py glass) the map also knows which joint motion is
straight down at every spot. Taps then press firmly without sliding, and the swipe is laid onto the
display where the camera sees it: from --swipe-from to --swipe-to down the middle of the screen,
landing while it moves, stopping, letting go of the tension, lifting straight up. With an older map
the swipe is the taught gesture, or with --follow the earlier arc over the map (tap_map.py extend
measures more ground for it).

Likes are real and public. They need --like, and stop after --max-likes. A second tap on a heart
takes the like back, so a heart that is already pink is never tapped, and neither is a post this
tool has liked before, in this run or an earlier one (outputs/liked.json). Ads are never liked.

Usage:
    python tools/live_page.py --open                    # in a second terminal: reads the photos, shows the page
    python tools/scroll.py --count 10 --rotate 90       # rehearsal: hovers over the hearts
    python tools/scroll.py --count 10 --rotate 90 --like --max-likes 3
    python tools/scroll.py --count 10 --follow          # older map: the phone may lie anywhere on measured ground
    python tools/bench.py loop                          # the same act on the copy of the feed, counted

Beside the photos the run leaves actions.json (what the arm did: likes, "Show more", returns) and
status.json (what it is doing right now); the live page shows both.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_shot  # noqa: E402
import look  # noqa: E402
import read_feed  # noqa: E402
import swipe  # noqa: E402
import tap_map  # noqa: E402
from swipe import HOVER_S, TAG, air_seconds, rel  # noqa: E402

ROW_SHIFT = 0.03   # a row counts as the same row in the next photo if it has moved less than this (share of the display)
GREY_SHARE = 0.05  # a heart with less pink than this is plainly not liked: --like-tries may tap it once more
SKATES_FROM = 0.15 # the tip is on the glass from this much of the lowering before the mapped pose (the phone reports it later)
STILL_PX = 14.0    # a line of text found again within this many photo pixels stands where it stood
STILL_SHARE = 0.6  # this share of the lines found again in place: the swipe did not move the feed
HIGHER = 0.21      # the second try of a swipe that moved nothing lands this much of the taught stroke later: some 2 cm higher
BACK_MARGIN_MM = 9.0   # the Back arrow sits in the corner of the display, where a map may end a few millimetres short: without
#                        that tap an opened post ends the run, so it is trusted a little further outside than other taps
UNSURE_MAX = 1     # --feed-only: so many screens in a row may be swiped on without plain proof that they are the feed
LOWEST_TAP = 0.86  # no tap lower on the display than this share of its height (the bottom 2 cm of an iPhone 16 Pro): there lies
#                    the bar with Home, Search, ..., which takes a touch even while scrolling has hidden it. On 2 December 2026 a
#                    "Show more" at 0.92 was tapped, the app changed to the Search tab, and the arm cannot come back from
#                    there (Home is in that bar). A link that low is tapped one swipe later, when it stands higher.
REVEAL_FROM, REVEAL_TO = 0.40, 0.56   # the short pull down that brings a hidden title bar back (shares of the display height)


def liked_file() -> Path:
    return swipe.OUT_DIR / "liked.json"


def liked_before() -> list[str]:
    """The posts that earlier runs have liked, by identity."""
    try:
        return [str(entry["key"]) for entry in json.loads(liked_file().read_text())]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def remember_like(key: str, post: dict) -> None:
    try:
        entries = json.loads(liked_file().read_text())
    except (OSError, ValueError):
        entries = []
    entries.append({"key": key, "handle": post.get("handle", ""), "time": datetime.now().isoformat(timespec="seconds")})
    write_json(liked_file(), entries)


def taught_swipe(a) -> bool:
    """Is the swipe to be the gesture shown with the leader, whatever map there is?"""
    return bool(getattr(a, "taught", False) or getattr(a, "classic", False) or getattr(a, "arc", False) or getattr(a, "long", False))


class Astray(Exception):
    """The display is not (wholly) on measured ground, or cannot be made out: there is nowhere to swipe."""


def write_json(path: Path, data) -> None:
    """Write in one step, so that a reader (the live page) never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def who(post: dict) -> str:
    return f"@{post['handle']}" if post.get("handle") else post.get("author") or "?"


def identity(post: dict) -> str:
    """What tells this post from every other one, however it was read this time."""
    return look.norm(f"{post.get('handle') or post.get('author') or ''} {post.get('text') or post.get('quoted_text') or ''}")[:70]


def known(key: str, seen: list[str], level: float = 0.75) -> bool:
    return any(look.alike(key, other) >= level for other in seen)


def too_low(display, xy) -> bool:
    """Does this pixel of a photo lie in the strip at the bottom of the display that is never tapped (LOWEST_TAP)?"""
    return display is not None and float(display.uv(*xy)[1]) > LOWEST_TAP


def stood_still(before: look.View, after: look.View) -> bool:
    """Did a swipe leave the feed where it was? Judged by the text: lines that are found again, word for word, in the
    same place. (A gallery that took the swipe for itself changes its picture, not the text around it; a swipe that
    scrolled moves every line.)"""
    old = [line for line in before.lines if len(look.norm(line.text)) >= 6]
    new = [line for line in after.lines if len(look.norm(line.text)) >= 6]
    if len(old) < 4 or len(new) < 4:
        return False
    again = sum(any(float(np.abs(a.centre - b.centre).max()) < STILL_PX and look.alike(look.norm(a.text), look.norm(b.text)) >= 0.8
                    for b in new) for a in old)
    return again >= STILL_SHARE * len(old)


def drive_stroke(arm, P: dict, m, a, start, end) -> None:
    """Drag the stylus over the glass from pixel `start` to pixel `end` of the map, from the photo pose and back.

    The stylus lands moving, slows to a full stop at the end, stands, lets go of the tension that the drag
    wound into the arm, and lifts straight up. (Landing standing still is a tap; lifting while it moves, or
    springing forward as it lifts, flings the feed on.)
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    press, lift = a.swipe_press, m.lift
    # The lowering is slanted: while the stylus presses on after landing, its tip skates across the glass, some 40
    # points, and mostly across the swipe. The app takes a touch that sets out sideways for a sideways swipe (its
    # side menu) and does not scroll. --sway moves the aim against that skating while the stylus presses: 1 would
    # cancel it if the arm did exactly as told. (How much it takes on the arm: bench.py swipes.)
    sway = float(getattr(a, "sway", 0.0))
    across = np.zeros(2)
    if sway and m.skate_px is not None and np.hypot(*(end - start)):
        along = (end - start) / np.hypot(*(end - start))
        across = m.skate_px - (m.skate_px @ along) * along

    def pose_at(u: float):   # along the glass as the map knows it, coming down during the first part of the way
        down = swipe.smoothstep(u / a.down_at)
        depth = press * down - lift * (1.0 - down)
        xy = start + swipe.glide(u) * (end - start) - sway * max(0.0, depth + SKATES_FROM) * across
        return m.pose(xy) + depth * m.normal(xy)

    above = pose_at(0.0)
    tap_map.cross(arm, P, above, a, TAG["approach"])
    arm.hold(HOVER_S, TAG["hover"])
    arm.contact = True
    arm.follow(pose_at, a.drag_s, lambda u: TAG["set_down"] if u < a.down_at else TAG["drag"])
    arm.hold(a.hold_s, TAG["hold"])
    arm.move(swipe.relaxed(arm, m.pose(end) - m.pose(start), a.back_off), swipe.RELAX_S, TAG["hold"])
    arm.move(arm.q - (press + lift) * m.rise(end, end - start), a.up_s, TAG["lift"])   # up, and not on along the swipe
    arm.contact = False
    tap_map.cross(arm, P, P["rest"], a, TAG["return"])


class Run:
    """One run of the act: the arm, the camera, the map, and what has happened so far."""

    def __init__(self, args, gesture, P, the_map, cam, arm, out: Path):
        self.a, self.gesture, self.P, self.map, self.cam, self.arm, self.out = args, gesture, P, the_map, cam, arm, out
        self.segs = swipe.cycle(P, args)
        self.again = None                    # the long swipe once more, landing higher up: for a swipe that moved nothing
        if getattr(args, "profile", None):
            a2 = argparse.Namespace(**vars(args))
            a2.profile = swipe.higher(args.profile, HIGHER)
            a2.reach, a2.press_start = -a2.profile[0][0], a2.profile[0][1]
            P2, _, _ = swipe.build_path(gesture, a2.press, a2.length, a2.full_pose, reach=a2.reach, press_start=a2.press_start,
                                        offset=getattr(a2, "offset", None))
            self.again = ({**P, **{k: P2[k] for k in ("hover_a", "touch_a", "touch_b", "hover_b", "stroke")}}, a2)
        self.photos: list[Path] = []
        self.kinds: list[str] = []
        self.display = (look.Display(np.array(the_map.data["display"], dtype=float), sure=False)
                        if the_map.data.get("display") else None)
        self.actions = {"likes": [], "expanded": [], "returns": []}
        self.tried_links: list[str] = []     # "Show more" links that were tapped, by the words before them
        self.handled: list[str] = liked_before() if args.like else []   # posts that were liked (also by earlier runs),
        #                                      probed, or found liked already. A rehearsal may point at them again.
        self.whole: list[dict] = []          # posts as they were read when they were on screen in full
        self.likes = 0
        self.retries = 0                     # swipes driven a second time because the first moved nothing
        self.unread = 0                      # photos in a row that nobody read
        self.unsure = UNSURE_MAX             # --feed-only: screens in a row without proof of the feed (the first one needs proof)
        self.capped = False
        self.pose = getattr(arm, "photo_pose", None)   # how the arm comes into the photo pose, and what is left over

    # ------------------------------------------------------------------ seeing
    def status(self, state: str, text: str):
        write_json(self.out / "status.json", {"state": state, "text": text, "photo": len(self.photos) - 1,
                                              "time": datetime.now().isoformat(timespec="seconds")})

    def see(self, kind: str) -> look.View:
        """A photo from the photo pose, saved as the next NNN.jpg, and what this computer makes of it."""
        import cv2

        if self.pose is not None:
            self.pose.enter(self.arm, self.a)   # the same way into the photo pose before every photo: the same view
        self.arm.hold(self.a.photo_delay, TAG["photo"])
        img, _ = swipe.steady_photo(self.cam, self.map.rotate, self.a.steady_s, lambda: self.arm.stop)
        if self.arm.stop:
            raise swipe.Stopped
        path = self.out / f"{len(self.photos):03d}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.photos.append(path)
        self.kinds.append(kind)
        view = look.look(img, path, self.display)
        if view.display is not None and view.display.sure:
            self.display = view.display
        parts = ["an opened post" if view.opened else "the menu from the left edge" if view.side else "feed" if view.rows
                 else "feed, one long post fills the screen" if view.long_text else "no button row recognised"]
        if view.rows and not view.opened:
            parts.append(f"{len(view.rows)} {'button row' if len(view.rows) == 1 else 'button rows'}")
        if view.links:
            parts.append("«Show more»")
        if view.display is None:
            parts.append("display not recognised")
        print(f"Photo {len(self.photos) - 1:03d} ({kind}): " + " · ".join(parts) + f"   [{view.seconds:.1f} s]", flush=True)
        return view

    def reading(self, wait: bool = True) -> dict | None:
        """What the reader made of the newest photo: its NNN.json, or None if it has not come (in time)."""
        path = self.photos[-1].with_suffix(".json")
        limit = self.a.read_wait_s if self.unread < 2 else 1.0   # nobody reading: do not stand around at every screen
        waited = 0.0
        while wait and not path.exists() and waited < limit:
            self.arm.hold(0.25, TAG["photo"])
            waited += 0.25
        try:
            answer = json.loads(path.read_text())
        except (OSError, ValueError):
            answer = None
        if wait:
            self.unread = 0 if answer is not None else self.unread + 1
            if self.unread == 2:
                print("  Nobody reads the photos: live_page.py or read_feed.py --watch has to run in a second terminal.\n"
                      "  Without a reading there are no likes; Back and «Show more» carry on.", flush=True)
        return answer

    # ------------------------------------------------------------------ acting
    def ref(self, xy) -> np.ndarray:
        """A pixel of the newest photo in the pixels the map was measured in (the photo pose is never met exactly)."""
        return np.asarray(xy, dtype=float) if self.pose is None else self.pose.to_reference(xy)

    def reach(self, xy, margin_mm: float = tap_map.MARGIN_MM) -> bool:
        """May this pixel of the newest photo be tapped: is it on ground that was measured for tapping (or at most
        margin_mm beside it), and above the bar at the bottom of the screen?"""
        return not too_low(self.display, xy) and self.map.taps.covers(self.ref(xy), margin_mm)

    def tap(self, xy, dry: bool = False):
        at, m = self.ref(xy), self.map.taps
        tap_map.tap(self.arm, self.P, m.pose(at), self.a, dry=dry, dry_s=self.a.probe_s, normal=m.normal(at), deep=m.firm,
                    lift=m.lift_at(at), speed=m.speed, rest_s=m.rest_s, up_s=m.up_s)

    def go_back(self, view: look.View, why: str) -> look.View:
        """Tap the Back arrow until the screen is no opened post any more (with the menu from the left edge open: tap
        beside it). Raises swipe.Lost if that does not help."""
        first = len(self.photos) - 1
        for taps in range(1, self.a.back_tries + 1):
            if view.opened and self.display is not None and self.map.normals is not None and look.title_bar(view.lines, self.display) is None:
                # scrolled down, an opened post hides its bar, and with it the arrow: a short pull down brings it back
                print(f"  {why}: the bar with the Back arrow is hidden, pulling the post down a little ...", flush=True)
                self.status("back", "Bringing the Back arrow back")
                try:
                    self.stroke(view, REVEAL_FROM, REVEAL_TO)
                except Astray:
                    pass
                else:
                    view = self.see("reveal")
                    if not view.opened and not view.side and self.left_post(view):   # the pull itself can close some screens
                        self.actions["returns"].append({"photo": first, "taps": taps - 1, "result": "feed"})
                        self.save()
                        return view
            target = look.back_arrow(view.lines, self.display).xy if self.display is not None else None
            beside = self.display.at(*look.SIDE_CLOSE) if view.side and self.display is not None else None
            if view.side:
                # The menu from the left edge is open. Where the Back arrow would be, it shows the owner's picture,
                # which leads to the profile: the menu closes with a tap on the feed that stays in view beside it.
                if beside is None or not self.reach(beside):
                    print(f"  {why}: the menu from the left edge is open, but the spot beside it on the right lies outside the "
                          "tap map (or the display is not recognised). No tap on Back here.", flush=True)
                    break
                self.status("back", "Closing the menu")
                print(f"  {why}: the menu from the left edge is open, tapping beside it on the right at ({beside[0]:.0f}, {beside[1]:.0f}) "
                      f"({taps}/{self.a.back_tries}) ...", flush=True)
                self.tap(beside)
            elif target is not None and self.reach(target, BACK_MARGIN_MM):
                self.status("back", "Back to the feed")
                print(f"  {why}: tapping Back at ({target[0]:.0f}, {target[1]:.0f}) ({taps}/{self.a.back_tries}) ...", flush=True)
                self.tap(target)
            elif "back_touch" in self.P:  # the Back pose that was taught for swipe.py
                self.status("back", "Back to the feed")
                print(f"  {why}: tapping the taught Back pose ({taps}/{self.a.back_tries}) ...", flush=True)
                tap_map.tap(self.arm, self.P, self.P["back_touch"], self.a)
            else:
                print("  The Back arrow lies outside the tap map (or the display is not recognised), and no "
                      "Back pose has been taught.", flush=True)
                break
            view = self.see("back")
            if not view.opened and not view.side and self.left_post(view):
                self.actions["returns"].append({"photo": first, "taps": taps, "result": "feed"})
                self.save()
                print("  Back in the feed.", flush=True)
                return view
        self.actions["returns"].append({"photo": first, "taps": self.a.back_tries, "result": "lost"})
        self.save()
        raise swipe.Lost

    def left_post(self, view: look.View) -> bool:
        """After a tap on Back: does the reader agree that this is the feed again? (No reader: believe the local look.)"""
        answer = self.reading()
        return answer is None or answer.get("screen") != "other" or view.long_text

    def plainly_feed(self, view: look.View) -> bool:
        """For a run that nobody watches (--feed-only): is this screen plainly the feed, so that a swipe is in order?

        Proof is a row of buttons under a post, found on this computer, or the text of one long post filling the
        screen under the feed's "+" button (look.View.long_text), or the reader calling the photo a feed.
        A tall picture can fill a whole screen while the reader is late: UNSURE_MAX screens in a row pass without
        proof, the next one ends the run. The first screen of a run always needs proof.
        """
        if view.opened or view.side:
            return False
        answer = self.reading(wait=False)
        if view.rows or view.long_text or (answer is not None and answer.get("screen") != "other"):
            self.unsure = 0
            return True
        self.unsure += 1
        return self.unsure <= UNSURE_MAX

    def expand(self, view: look.View) -> look.View:
        """Tap the first "Show more" that has not been tried yet, and photograph what it reveals."""
        for link in view.links:
            if known(link.key, self.tried_links):
                continue
            if too_low(self.display, link.xy):
                print(f"  «Show more» at ({link.xy[0]:.0f}, {link.xy[1]:.0f}) lies in the bottom 2 cm of the display (the bar with "
                      "Home and Search sits there): only after the next swipe.", flush=True)
                continue
            if not self.reach(link.xy):
                continue
            self.tried_links.append(link.key)
            before = len(self.photos) - 1
            self.status("show more", "Expanding a long post")
            print(f"  «Show more» at ({link.xy[0]:.0f}, {link.xy[1]:.0f}): tapping ...", flush=True)
            self.tap(link.xy)
            view = self.see("show more")
            again = next((l for l in view.links if look.alike(l.key, link.key) >= 0.75), None)
            if again is not None and not view.opened and self.reach(again.xy):
                # A tap from the bench map is short and light, so that the phone sees one touch and not two; about one
                # in ten is not felt at all. Nothing has changed: once more, at the link as this photo shows it.
                print("  The text has not changed: the tap was probably not felt, once more ...", flush=True)
                self.tap(again.xy)
                view = self.see("show more")
            if view.opened:  # a long post opens as a page of its own: its full text is in this photo
                result = "opened"
                print("  The post has opened; its full text is photographed.", flush=True)
                view = self.go_back(view, "After «Show more»")
            else:
                still = any(look.alike(l.key, link.key) >= 0.75 for l in view.links)
                result = "nothing" if still else "expanded"
                print("  The text has not changed." if still else "  Expanded.", flush=True)
            self.actions["expanded"].append({"photo": before, "after": len(self.photos) - 1, "result": result})
            self.save()
            return view
        return view

    def recall(self, post: dict) -> dict | None:
        """This post as it was read when it was on screen in full, or None if it never was.

        One swipe later the same post is cut off at the top: no author, half its text, and a judgement
        made on that half. It must not pass for a new post, or it would be liked a second time, and the
        second tap on a heart takes the like back.
        """
        for seen in reversed(self.whole[-40:]):
            if read_feed.same_post(seen, post):
                return seen
        if post.get("cut", "none") != "none":
            return None
        self.whole.append(post)
        return post

    def like(self, view: look.View, answer: dict) -> look.View:
        """Like (or, in rehearsal, point at) the posts of this screen that the reader found interesting."""
        a = self.a
        posts = answer.get("posts", [])
        owned = look.own_rows(view.rows, posts)
        full = [self.recall(post) for post in posts]   # every post of this screen, also those without a row in reach
        for index, row in sorted(owned.items(), key=lambda item: item[1].v):
            post = full[index]
            if post is None:
                continue  # only ever seen cut off: not enough to like it on
            key = identity(post)
            if post.get("ad") or post.get("interest", 0.0) < a.threshold or known(key, self.handled):
                continue
            label = f"{who(post)} (interest {post['interest']:.2f}: {post.get('reason', '')})"
            if row.liked:
                self.handled.append(key)
                print(f"  ♥ {label}: already liked, no tap.", flush=True)
                continue
            if not self.reach(row.heart):
                where = "in the bottom 2 cm of the display" if too_low(self.display, row.heart) else "outside the tap map"
                print(f"  ♥ {label}: the heart lies {where}, perhaps after the next swipe.", flush=True)
                continue
            if a.like and self.likes >= a.max_likes:
                if not self.capped:
                    print(f"  Limit of {a.max_likes} likes reached: from now on the arm only reads.", flush=True)
                self.capped = True
                continue
            self.handled.append(key)
            note = {"photo": len(self.photos) - 1, "index": index, "mode": "like" if a.like else "probe",
                    "author": post.get("author", ""), "handle": post.get("handle", ""), "interest": post.get("interest", 0.0),
                    "reason": post.get("reason", ""), "time": datetime.now().isoformat(timespec="seconds")}
            if not a.like:
                self.status("probe", f"Would like: {who(post)}")
                print(f"  ♥ Rehearsal: {label}. The stylus hovers over the heart at ({row.heart[0]:.0f}, {row.heart[1]:.0f}).", flush=True)
                self.tap(row.heart, dry=True)
                self.actions["likes"].append(note)
                self.save()
                continue
            self.status("like", f"Liked: {who(post)}")
            print(f"  ♥ Like: {label}. Tapping the heart at ({row.heart[0]:.0f}, {row.heart[1]:.0f}) ...", flush=True)
            self.tap(row.heart)
            self.likes += 1
            after = self.see("like")
            if after.opened:
                note["confirmed"] = False
                print("  The tap opened the post instead of liking it.", flush=True)
                self.actions["likes"].append(note)
                self.save()
                return self.go_back(after, "After the like")  # the rows of this screen are stale now: on to the next
            remember_like(key, post)  # whatever the heart looks like now: a later screen never taps this post again
            tries = max(1, getattr(a, "like_tries", 1))
            for attempt in range(1, tries + 1):
                same = min(after.rows, key=lambda r: abs(r.v - row.v), default=None)
                same = same if same is not None and abs(same.v - row.v) < ROW_SHIFT else None
                note["confirmed"] = bool(same is not None and same.liked)
                note["pink"] = None if same is None else round(same.pink, 2)
                note["taps"] = attempt
                print("  The heart is pink: liked." if note["confirmed"] else
                      "  The heart has not turned pink" + (f" (share of pink {100 * same.pink:.0f} %)." if same else " (the row can no longer be found)."),
                      flush=True)
                # --like-tries: once more, but only onto a heart that is plainly still grey and still where it was.
                # (A second tap on a heart that did turn pink would take the like back.)
                if note["confirmed"] or attempt == tries or same is None or same.pink > GREY_SHARE or not self.reach(same.heart):
                    break
                print(f"  Once more on the heart at ({same.heart[0]:.0f}, {same.heart[1]:.0f}) ({attempt + 1}/{tries}) ...", flush=True)
                self.tap(same.heart)
                after = self.see("like")
                if after.opened:
                    note["confirmed"] = False
                    print("  The tap opened the post instead of liking it.", flush=True)
                    self.actions["likes"].append(note)
                    self.save()
                    return self.go_back(after, "After the like")
            self.actions["likes"].append(note)
            self.save()
            view = after
        return view

    def save(self):
        write_json(self.out / "actions.json", self.actions)

    def stroke(self, view: look.View, v_from: float, v_to: float):
        """Drag the stylus along the middle of the display, from one height to another (shares of its height from the top).

        Over the map, so wherever the camera sees the display: lands moving, slows to a full stop, stands, lets go
        of the tension that the drag wound into the arm, lifts straight up.
        """
        a, arm, P, m = self.a, self.arm, self.P, self.map
        display = view.display or self.display
        if display is None:
            raise Astray("The display cannot be recognised in the photo.")
        start, end = self.ref(display.at(0.5, v_from)), self.ref(display.at(0.5, v_to))
        end = start + a.length * (end - start)
        if not (m.covers(start) and m.covers(end)):
            raise Astray("The display does not lie completely on measured ground. Measure again: "
                         "./venv_so101/bin/python tools/bench.py glass")
        drive_stroke(arm, P, m, a, start, end)

    def swipe(self, view: look.View, again: bool = False):
        """One swipe. With a map from the test bench: laid onto the display as this photo shows it, unless the taught
        gesture is asked for (--taught, --classic, --arc, --long). With an older map: the taught gesture, or with
        --follow the earlier arc over the map. `again`: the second try after a swipe that moved nothing: the long swipe
        lands higher up, away from whatever took the first one for itself."""
        a, arm, P = self.a, self.arm, self.P
        if again and self.again is not None:
            P2, a2 = self.again
            swipe.swipe_once(arm, P2, swipe.cycle(P2, a2), a2)
            return
        if self.map.normals is not None and not taught_swipe(a):
            return self.stroke(view, a.swipe_from, a.swipe_to)
        if not a.follow or taught_swipe(a):
            swipe.swipe_once(arm, P, self.segs, a)
            return
        display = view.display or self.display
        if display is None:
            raise Astray("The display cannot be recognised in the photo.")
        start, end = self.ref(display.at(0.5, a.swipe_from)), self.ref(display.at(0.5, a.swipe_to))
        end = start + a.length * (end - start)
        if not (self.map.covers(start) and self.map.covers(end)):
            raise Astray("The display does not lie completely on measured ground. Extend the map there: "
                         "./venv_so101/bin/python tools/tap_map.py extend")

        def pose_at(u: float):  # along the glass from start to end, as the map knows it; lowered only in the middle
            on_glass = self.map.pose(start + swipe.glide(u) * (end - start))
            return on_glass - (1.0 - a.press * swipe.dip(u, a.down_at, a.up_at)) * P["down"]

        def tag_at(u: float) -> int:
            return TAG["set_down"] if u < a.down_at else TAG["lift"] if u > a.up_at else TAG["drag"]

        above = pose_at(0.0)
        tap_map.cross(arm, P, above, a, TAG["approach"])
        arm.hold(HOVER_S, TAG["hover"])
        arm.contact = True
        arm.follow(pose_at, a.drag_s, tag_at)
        arm.contact = False
        tap_map.cross(arm, P, P["rest"], a, TAG["return"])

    def after_swipe(self, before: look.View, label: str) -> look.View:
        """The photo after a swipe. If the swipe moved nothing (the text stands where it stood: a sideways gallery
        took it, or it never touched), it is driven once more, landing higher up, and photographed again."""
        after = self.see(label)
        if stood_still(before, after) and not after.opened:
            print("  The swipe has not moved the feed (the rows stand where they stood)"
                  + (": second try, set down about 2 cm higher." if self.again else ": again."), flush=True)
            self.status("swipe", "Swiping again, set down higher")
            self.swipe(after, again=True)
            self.retries += 1
            after = self.see(f"{label} again")
        return after

    # ------------------------------------------------------------------ one screen
    def attend(self, view: look.View) -> look.View:
        """Everything that happens between two swipes."""
        if view.opened:
            view = self.go_back(view, "A post is open")
        elif view.side:
            view = self.go_back(view, "No feed")
        if not self.a.no_expand:
            view = self.expand(view)
        self.status("wait", "Waiting for the analysis")
        answer = self.reading()
        if answer is not None and answer.get("screen") == "other" and not view.opened:
            if view.long_text:
                # The text of one long post fills the screen, and to the reader that looks like an opened post. A tap
                # on Back would land in the text and open the post for real.
                print("  The reading sees no feed, but the feed's «+» button is in view and the text stands in the column "
                      "of a feed post: one long post fills the screen. No tap on Back.", flush=True)
            else:
                # something this computer did not recognise (a profile, a menu, a picture): the reader says it is no feed
                view = self.go_back(view, "The reading sees no feed")
                answer = self.reading(wait=False)
        if answer is not None and answer.get("screen") != "other":
            hot = [p for p in answer.get("posts", []) if not p.get("ad") and p.get("interest", 0.0) >= self.a.threshold
                   and p.get("cut", "none") == "none"]
            print(f"  Read: {len(answer.get('posts', []))} posts"
                  + (", interesting: " + ", ".join(f"{who(p)} {p['interest']:.2f}" for p in hot) if hot else ""), flush=True)
            if not getattr(self.a, "no_like", False):
                view = self.like(view, answer)
        return view


def prepare(args, gesture: dict) -> dict:
    """The poses of a run: what tap_map needs, and the swipe as the options ask for it (also for bench.py loop)."""
    if getattr(args, "long", False):   # the taught swipe in its long form: where to press how hard was measured on the bench
        found = swipe.long_swipe(args.name)
        args.classic, args.profile = True, [tuple(q) for q in found["profile"]]
        args.reach, args.press_start, args.press = -args.profile[0][0], args.profile[0][1], args.profile[-1][1]
        if getattr(args, "lift_back", None) is None:
            args.lift_back = found.get("lift_back")
        args.offset = found.get("offset")
        args.plumb, args.plumb_from = found.get("plumb"), found.get("plumb_from", 0.0)
    P = tap_map.paths(gesture)
    reach = float(getattr(args, "reach", 0.0) or 0.0)
    swipe_P, _, _ = swipe.build_path(gesture, args.press, args.length, args.full_pose, reach=reach,
                                     press_start=getattr(args, "press_start", None), offset=getattr(args, "offset", None))
    P.update({k: swipe_P[k] for k in ("hover_a", "touch_a", "touch_b", "hover_b", "stroke", "back_touch", "back_hover")
              if k in swipe_P})
    return P


def run(args):
    gesture = swipe.load_gesture(args.name)
    P = prepare(args, gesture)
    reach = float(getattr(args, "reach", 0.0) or 0.0)
    if not 0.0 < args.down_at < args.up_at < 1.0:
        raise SystemExit("--down-at and --up-at must lie between 0 and 1, --down-at before --up-at.")
    the_map = tap_map.TapMap.load(args.name, gesture)
    if args.rotate is not None and args.rotate != the_map.rotate:
        raise SystemExit(f"The tap map was measured with --rotate {the_map.rotate}. With another rotation its pixels "
                         "are wrong.")
    look.binary()  # build the text recognition now, not in the middle of the first screen
    print(f"\nGesture '{args.name}', taught {gesture['taught'].replace('T', ' ')}, P gain {gesture['p_gain']}"
          + (f", press x{args.press:g}" if args.press != 1 else "") + (f", length x{args.length:g}" if args.length != 1 else ""))
    for line in the_map.describe():
        print(line)
    print("Likes: left out (--no-like)." if getattr(args, "no_like", False) else
          f"Likes: {'real, at most ' + str(args.max_likes) if args.like else 'rehearsal (the stylus only hovers over the heart)'}, "
          f"from interest {args.threshold:g}.")
    if taught_swipe(args):
        print("Swipe: the taught gesture" + (", long form: flies in and lands on the glass while moving (--long)" if getattr(args, "long", False)
                                             else ", set down standing (--classic)" if args.classic else ", the earlier arc (--arc)" if args.arc else "")
              + (f", begins {reach:g} of its length earlier" if reach else "")
              + (f", lifts off taking back {args.lift_back:g}" if getattr(args, "lift_back", None) is not None else "")
              + ". It is fixed to the table: the iPhone must lie where it lay when the gesture was taught.")
    elif args.follow or the_map.normals is not None:
        print(f"Swipe: follows the display, down its middle from {args.swipe_from:g} to {args.swipe_to:g} of its height.")
    if the_map.normals is not None:
        t = the_map.taps
        print(f"Taps: as measured, {'straight down, ' if t is not the_map else ''}{t.firm:g} of the lowering beyond the first contact "
              "(map from the bench).")
    print("The reading runs alongside: live_page.py or read_feed.py --watch has to run in a second terminal.")
    cam = tap_map.open_camera(args)
    out = swipe.OUT_DIR / f"swipe_test_{datetime.now():%Y%m%d_%H%M%S}"
    run_, done, lost = None, 0, False
    try:
        session = tap_map.Session(gesture, P, args)
        with session as arm:
            out.mkdir(parents=True, exist_ok=True)
            run_ = Run(args, gesture, P, the_map, cam, arm, out)
            run_.save()
            session.to_rest()
            print("Ctrl+C lifts the stylus and brings the arm back.\n")
            try:
                view = run_.see("before")
                for k in range(args.count + 1):
                    view = run_.attend(view)
                    if k == args.count:
                        break
                    if getattr(args, "feed_only", False) and not run_.plainly_feed(view):
                        raise Astray("This photo shows no feed that can be recognised (no row of buttons found, and no reading "
                                     "that calls it a feed). With nobody watching, it is not swiped on (--feed-only).")
                    arm.swipe = k + 1
                    run_.status("swipe", "Swiping on")
                    run_.swipe(view)
                    done = k + 1
                    view = run_.after_swipe(view, str(k + 1))
            except swipe.Lost:
                lost = True
                print(f"\n■ After {args.back_tries} taps on Back the iPhone still shows no feed. The arm goes back.")
            except Astray as e:
                lost = True
                print(f"\n■ {e}\n  The arm goes back.")
    except look.LookError as e:
        print(f"\n■ {e}")
    finally:
        cam.release()
    if run_ is None:
        return
    arm = run_.arm
    np.savez(out / "log.npz", data=np.asarray(arm.log, dtype=float),
             columns=["t", "swipe", "tag"] + [f"cmd_{j}" for j in swipe.JOINTS] + [f"meas_{j}" for j in swipe.JOINTS])
    acts = run_.actions
    liked = [n for n in acts["likes"] if n["mode"] == "like"]
    write_json(out / "summary.json", {
        "tool": "scroll", "gesture": args.name, "taught": gesture["taught"], "p_gain": gesture["p_gain"],
        "swipes_done": done, "photo_pose": True, "lost": lost, "kinds": run_.kinds,
        "likes": len(liked), "likes_confirmed": sum(bool(n.get("confirmed")) for n in liked),
        "probes": len(acts["likes"]) - len(liked), "expanded": len(acts["expanded"]), "returns": acts["returns"],
        "args": {k: v for k, v in vars(args).items() if k != "func"},
    })
    run_.status("over", "Done")
    print(f"\n{done} of {args.count} swipes done, {len(run_.photos)} photos."
          + (f" {run_.retries} times a swipe did not move the feed and was repeated, set down higher." if run_.retries else ""))
    if acts["expanded"]:
        results = [e["result"] for e in acts["expanded"]]
        print(f"«Show more»: tapped {len(results)} times, {results.count('expanded')} expanded, "
              f"{results.count('opened')} opened as a post, {results.count('nothing')} without effect.")
    if acts["returns"]:
        print(f"Back to the feed: {len(acts['returns'])} times" + (", the last time without success." if lost else "."))
    if liked:
        print(f"Likes: {len(liked)}, {sum(bool(n.get('confirmed')) for n in liked)} of them confirmed by the pink heart.")
    probes = len(acts["likes"]) - len(liked)
    if probes:
        print(f"Rehearsed likes (only shown): {probes}. With --like the arm really taps.")
    if run_.photos:
        swipe.contact_sheet(run_.photos, run_.kinds, [False] * len(run_.photos), None, out / "overview.jpg")
        print(f"Overview of all photos: {rel(out / 'overview.jpg')}")
    lines = swipe.tracking_report(arm.log)
    if lines:
        print("Measurements:")
        for line in lines:
            print(line)
    print(f"Log: {rel(out)}/")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="swipe", help="Name of the gesture (default 'swipe')")
    p.add_argument("--count", type=int, default=5, help="Number of swipes (default 5)")
    p.add_argument("--like", action="store_true", help="Really like. Without this option the stylus only hovers over the heart")
    p.add_argument("--no-like", action="store_true", help="Leave the hearts out altogether: neither tap them nor hover over them in rehearsal")
    p.add_argument("--max-likes", type=int, default=3, help="At most this many likes per run (default 3)")
    p.add_argument("--like-tries", type=int, default=1,
                   help="A heart is tapped at most this often if it is clearly not pink afterwards (default 1: never a second time)")
    p.add_argument("--threshold", type=float, default=0.8, help="Posts at or above this interest (0 to 1) are liked (default 0.8)")
    p.add_argument("--no-expand", action="store_true", help="Do not tap «Show more»")
    p.add_argument("--feed-only", action="store_true",
                   help="For runs that nobody watches: swipe only if the photo plainly shows the feed (a row of buttons found, or "
                        "the reading says feed). Otherwise the run ends instead of swiping on on a screen it does not know")
    p.add_argument("--probe-s", type=float, default=1.2, help="Rehearsal: the stylus hovers over the heart for this long (s)")
    p.add_argument("--back-tries", type=int, default=3, help="At most this many taps on Back, then the run ends")
    p.add_argument("--read-wait-s", type=float, default=12.0, help="Wait this long for the reading of a photo (s)")
    p.add_argument("--rotate", type=int, default=None, choices=(0, 90, 180, 270),
                   help="Rotation of the photos (default: the one the tap map was measured with)")
    p.add_argument("--follow", action="store_true",
                   help="The swipe follows the display where the camera sees it (through the tap map) instead of the taught gesture")
    p.add_argument("--swipe-from", type=float, default=0.72, help="--follow: start of the swipe, as a share of the display's height from the top (default 0.72)")
    p.add_argument("--swipe-to", type=float, default=0.30, help="--follow: end of the swipe (default 0.30)")
    g = p.add_argument_group("Swipe (as in swipe.py run)")
    g.add_argument("--press", type=float, default=1.0, help="Press: 1 = as taught")
    g.add_argument("--length", type=float, default=1.0, help="Length of the swipe: 1 = as taught")
    g.add_argument("--drag-s", type=float, default=1.0, help="Duration of the swipe arc (s)")
    g.add_argument("--down-at", type=float, default=0.22, help="Arc: from this share of its time on the stylus is down")
    g.add_argument("--up-at", type=float, default=0.80, help="Arc: from this share of its time on the stylus lifts off")
    g.add_argument("--taught", action="store_true",
                   help="Drive the swipe as taught with the leader, even if the map comes from the bench (otherwise it then follows the display)")
    g.add_argument("--classic", action="store_true", help="Taught gesture, set down standing instead of in an arc (implies --taught)")
    g.add_argument("--long", action="store_true",
                   help="Taught gesture in its long form: the stylus flies in from below, lands on the glass while moving, about 2 cm above "
                        "the lower edge of the display, and lifts off at the end without wiping back. Measured on the bench (bench.py line)")
    g.add_argument("--arc", action="store_true",
                   help="Taught gesture, the earlier arc: lifts off while the stylus still moves (implies --taught)")
    g.add_argument("--reach", type=float, default=0.0,
                   help="Taught gesture: the swipe begins this much of its length earlier, that is, lower on the display "
                        "(0.15 = about 1.2 cm lower). It ends where it was taught to end")
    g.add_argument("--press-start", type=float, default=None,
                   help="Taught gesture: press at the start of the swipe, if it differs from --press (which then holds at the end). "
                        "More press at the start makes the stylus touch down earlier")
    g.add_argument("--lift-back", type=float, default=None,
                   help="Taught gesture: when lifting off, take back this much of the swipe per lowering, so that the stylus does not wipe "
                        "across the glass while it leaves it (about 0.1 by the numbers; not given: the earlier rule)")
    g.add_argument("--no-relax", action="store_true", help="Do not release the tension before lifting off")
    g.add_argument("--hold-s", type=float, default=0.3, help="Standstill at the end of the swipe before the stylus lifts off (s)")
    g.add_argument("--back-off", type=float, default=0.0, help="Before lifting off, take back this many degrees against the direction of the swipe")
    g.add_argument("--swipe-press", type=float, default=0.3,
                   help="Swipe over the map: this much deeper than the surface that was felt (share of the lowering, default 0.3). "
                        "Measured on the bench: below 0.15 the iPhone loses the stylus in mid-stroke, and it takes every flicker for a tap")
    g.add_argument("--sway", type=float, default=0.0,
                   help="Swipe over the map: hold this strongly against the sideways skating at touch-down (0 = not at all, 1 = all of it by the numbers)")
    g.add_argument("--settle-s", type=float, default=0.1, help="Only --classic: pause after setting down (s)")
    g.add_argument("--full-pose", action="store_true", help="Drive all joints to the end pose even when only the base turns")
    t = p.add_argument_group("Tap, paths and camera")
    t.add_argument("--down-s", type=float, default=0.25, help="Duration of the lowering in a tap (s)")
    t.add_argument("--up-s", type=float, default=0.25, help="Duration of the lift-off in a tap (s)")
    t.add_argument("--tap-s", type=float, default=0.12, help="The stylus rests on the glass this long in a tap (s)")
    t.add_argument("--approach-s", type=float, default=0.7, help="Minimum duration of the paths through the air (s)")
    t.add_argument("--photo-delay", type=float, default=0.6, help="Photo no earlier than this long after arriving in the photo pose (s)")
    t.add_argument("--steady-s", type=float, default=1.5, help="Then wait at most this long for the picture to stand still (s)")
    t.add_argument("--camera", default="", metavar="NAME", help="Part of the camera's name (default: the USB camera)")
    t.add_argument("--opencv", type=int, default=None, metavar="NUMBER", help="Fallback: photos through OpenCV camera NUMBER")
    t.add_argument("--size", default=None, help="Camera resolution (default: the camera's largest mode)")
    p.add_argument("--yes", action="store_true", help="Start without asking")
    return p


def main():
    args = build_parser().parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nCancelled.")
    except (camera_shot.CameraError, tap_map.NoMap, look.LookError) as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
