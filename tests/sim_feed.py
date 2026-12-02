"""A phone that shows something like the X app, for sim_world.py: a feed that scrolls, posts that open, "Show more"
that expands, hearts that turn pink. And a stand-in for the program that reads the photos.

Everything is laid out in points (402 x 874, an iPhone 16 Pro) and drawn at 2 pixels per point.
"""

import json
import textwrap
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sim_world as sim
from sim_world import CLOCK, WORLD

W, H = 402, 874
S = 2                                   # pixels per point
TEXT_X = 62.7                           # left edge of the text column (and of the reply button)
PITCH = 67.5                            # from one button of the row to the next
INK, GREY, BLUE, PINK, LINE = (15, 20, 25), (83, 100, 113), (29, 155, 240), (249, 24, 128), (239, 243, 244)
MM_PER_PT = 66.6 / 402


def font(size: float, bold: bool = False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", round(size * S))


F_BODY, F_BOLD, F_SMALL, F_BIG, F_TITLE = font(15), font(15, True), font(13), font(17), font(17, True)


def width(text: str, f) -> float:
    return f.getlength(text) / S


def wrap(text: str, f, room: float) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if width(trial, f) <= room or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


def post(author, handle, age, text, interest=0.1, reason="", **kw):
    return SimpleNamespace(author=author, handle=handle, age=age, text=text, interest=interest, reason=reason,
                           ad=kw.get("ad", False), media=kw.get("media", 0), counts=kw.get("counts", ("12", "34", "567", "8,9K")),
                           clip=kw.get("clip", 0), opens=kw.get("opens", False), expanded=False, liked=kw.get("liked", False),
                           top=0.0, bottom=0.0, more=None, heart=None, buttons=[])


def default_posts():
    return [
        post("Mara Okafor", "maraokafor", "3h", "Hot take: most dashboards are just anxiety with a colour scheme, and nobody has "
             "ever made a better decision because a gauge turned amber.", 0.15, "an opinion, none of the interests given"),
        post("Jonas Weber", "jonasbuilds", "2h", "The robot arm finally stopped dropping the stylus. Turns out cable ties beat "
             "tape every single time. Next up: closed loop control on the gripper with a cheap load cell, a write up of the "
             "servo tuning, and a parts list for anyone who wants to build the same arm at home for under two hundred "
             "dollars. I will also publish the firmware and the calibration routine so nobody has to guess the offsets.",
             0.93, "matches the interests given: something to build", clip=4, counts=("66", "516", "28K", "497K")),
        post("Northrack", "Northrack", "", "Building racks at scale: a conversation about power, cooling and cabling for the next "
             "generation of clusters.", 0.0, "an ad", ad=True, media=150),
        post("Priya Raman", "priyaraman", "22h", "Reminder that the best architecture diagram is the one your newest teammate can "
             "redraw from memory after a week.", 0.35, "advice, at the edge of the interests given"),
        post("Felix Stern", "felixstern", "9h", "Compounding is not a formula, it is a temperament. The investors I admire most "
             "did very little, for a very long time, and were comfortable looking wrong for years. The hard part of investing "
             "is not finding the idea, it is sitting still with it while everybody else is busy. A short thread on what that "
             "looked like in three real portfolios, what it cost in bad years, and why almost nobody can stand it.",
             0.88, "matches the interests given, with substance", clip=4, opens=True, counts=("72", "172K", "69K", "1,7M")),
        post("Lena Fischer", "lenaf", "5h", "Weekend plan: bread, a long walk, no screens. Wish me luck.", 0.05, "private, none of the interests given"),
        post("Nils Arvid", "NilsArvidCo", "16h", "Most advice about getting things done fails because it treats attention like money. "
             "It is closer to weather: you can plan around it, not order it about.", 0.82, "matches the interests given, one thought",
             counts=("19", "28", "713", "24K")),
        post("Dr. Ilse Brandt", "ilsebr", "10h", "1995: everybody learns to type. 2030: everybody learns to say what should be built.",
             0.6, "one of the interests given, but only a one-liner", media=120),
        post("Coldfront", "TheColdfront", "8h", "I ran a workshop for more than ten years, grew it to forty people and then handed it on. Nearly "
             "all that I own sits in a single fund now.", 0.55, "one of the interests given, rather an anecdote", liked=True),
        post("Tom Becker", "tbecker", "1h", "Stoics on a bad day: you do not control the weather, only the coat you bring.",
             0.84, "matches the interests given: short and useful"),
        post("Ada Li", "adali", "4h", "New motor drivers arrived. Field oriented control on a nine dollar board, silent at low "
             "speed. Hardware has never been this cheap to play with.", 0.9, "matches the interests given"),
        post("City Weather", "cityweather", "30m", "Fog until noon, then sun. Bring a jacket anyway.", 0.02, "the weather"),
    ] + [post(f"Filler {i}", f"filler{i}", f"{i}h", f"Filler post number {i} about nothing in particular, just to keep the "
              "feed going for a long run.", 0.05, "none of the interests given") for i in range(1, 30)]


class FeedPhone:
    def __init__(self, posts=None):
        self.posts = posts or default_posts()
        self.scroll = 0.0
        self.opened = None            # index of the post that is open, or None for the feed
        self.dot = None               # unused here; the page phone has one
        self.touch0 = self.last = None
        self.swipes, self.taps = 0, []          # taps: (what was hit, index of the post or None)
        self.tap_swipes = set()       # these swipes land as a tap and open the post under the stylus
        self.back_fails = 0           # so many taps on Back are swallowed
        self.like_misses = 0          # so many taps on a heart open the post instead
        self.hide_bar_on_open = False # an opened post shows no title bar (as when it is scrolled down) until it is pulled down
        self.bar_hidden = False
        self.touches = []
        self.layout()

    # ------------------------------------------------------------------ layout (feed coordinates, points)
    def lines_of(self, p):
        lines = wrap(p.text, F_BODY, W - TEXT_X - 16)
        clipped = bool(p.clip) and not p.expanded and len(lines) > p.clip
        return (lines[:p.clip] if clipped else lines), clipped

    def layout(self):
        y = 0.0
        for p in self.posts:
            p.top = y
            lines, clipped = self.lines_of(p)
            text_bottom = y + 12 + 20 + 20 * len(lines)
            p.more = None
            if clipped:
                last = lines[-1]
                while width(last + "… Show more", F_BODY) > W - TEXT_X - 16:
                    last = last.rsplit(" ", 1)[0]
                x0 = TEXT_X + width(last + "… ", F_BODY)
                p.more = (x0, text_bottom - 20, x0 + width("Show more", F_BODY), text_bottom, last)
            row = text_bottom + (p.media + 10 if p.media else 0) + 20
            p.buttons = [(TEXT_X + k * PITCH, row) for k in range(4)]
            p.heart = (TEXT_X + 2 * PITCH - 6, row - 16, TEXT_X + 2 * PITCH + 18 + 8 + width(p.counts[2], F_SMALL) + 6, row + 16)
            p.bottom = row + 20
            y = p.bottom

    @property
    def top(self):                     # feed coordinate shown at the top of the content area
        return self.scroll - 54

    # ------------------------------------------------------------------ touch
    def down(self, uv):
        self.touch0 = self.last = np.array(uv)
        self.touches.append((sim.now(), uv[0], uv[1]))

    def move(self, uv):
        self.last = np.array(uv)

    def up(self, seconds, travel):
        if self.touch0 is None:
            return
        x, y = self.touch0[0] * W, self.touch0[1] * H
        if travel >= 5.0:
            self.swipes += 1
            if self.opened is None and self.swipes in self.tap_swipes:
                self.tap(x, y, forced=True)
            elif self.opened is None:
                self.scroll = max(0.0, self.scroll + (self.touch0[1] - self.last[1]) * H)
            elif self.last[1] > self.touch0[1]:
                self.bar_hidden = False       # pulled down: the bar with the arrow comes back
                self.taps.append(("pulled down", self.opened))
        elif travel < 2.5 and seconds < 0.5:
            self.tap(x, y)
        self.touch0 = None

    def tap(self, x, y, forced=False):
        if self.opened is not None:
            if x < 60 and 54 < y < 100 and self.bar_hidden:
                self.taps.append(("tapped where the hidden arrow would be", self.opened))
            elif x < 60 and 54 < y < 100:
                if self.back_fails > 0:
                    self.back_fails -= 1
                    self.taps.append(("back swallowed", self.opened))
                else:
                    self.taps.append(("back", self.opened))
                    self.opened = None
            else:
                self.taps.append(("nothing in the post", self.opened))
            return
        fy = y + self.top
        for i, p in enumerate(self.posts):
            if not p.top <= fy < p.bottom:
                continue
            if forced:
                self.taps.append(("opened by a swipe", i))
                self.opened, self.bar_hidden = i, self.hide_bar_on_open
            elif p.more and p.more[0] - 6 <= x <= p.more[2] + 6 and p.more[1] - 6 <= fy <= p.more[3] + 6:
                self.taps.append(("show more", i))
                if p.opens:
                    self.opened, self.bar_hidden = i, self.hide_bar_on_open
                else:
                    p.expanded = True
                    self.layout()
            elif p.heart[0] <= x <= p.heart[2] and p.heart[1] <= fy <= p.heart[3]:
                if self.like_misses > 0:
                    self.like_misses -= 1
                    self.taps.append(("opened instead of liked", i))
                    self.opened, self.bar_hidden = i, self.hide_bar_on_open
                else:
                    p.liked = not p.liked
                    self.taps.append(("like" if p.liked else "unlike", i))
            elif abs(fy - p.buttons[0][1]) <= 16 and x >= TEXT_X - 6:
                self.taps.append(("another button", i))
            else:
                self.taps.append(("opened", i))
                self.opened, self.bar_hidden = i, self.hide_bar_on_open
            return
        self.taps.append(("nothing", None))

    # ------------------------------------------------------------------ drawing
    def draw(self) -> np.ndarray:
        img = Image.new("RGB", (W * S, H * S), (255, 255, 255))
        d = ImageDraw.Draw(img)

        def text(x, y, s, f, fill=INK):
            d.text((x * S, y * S), s, font=f, fill=fill)

        def row(buttons, counts, liked, y_off):
            for k, (bx, by) in enumerate(buttons):
                x, y = bx, by - y_off
                colour = PINK if (k == 2 and liked) else GREY
                if k == 0:
                    d.ellipse([x * S, (y - 8) * S, (x + 17) * S, (y + 8) * S], outline=colour, width=3)
                elif k == 1:
                    d.rounded_rectangle([x * S, (y - 6) * S, (x + 18) * S, (y + 6) * S], radius=6, outline=colour, width=3)
                elif k == 2:
                    t = np.linspace(0, 2 * np.pi, 60)
                    hx = 16 * np.sin(t) ** 3
                    hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
                    pts = [((x + 9 + 0.56 * a) * S, (y + 0.56 * b_) * S) for a, b_ in zip(hx, hy)]
                    if liked:
                        d.polygon(pts, fill=PINK)
                    else:
                        d.line(pts + pts[:1], fill=colour, width=3)
                else:
                    for j, hgt in enumerate((7, 14, 10)):
                        d.rectangle([(x + 2 + 5 * j) * S, (y + 7 - hgt) * S, (x + 4 + 5 * j) * S, (y + 7) * S], fill=colour)
                text(x + 25, y - 8, counts[k], F_SMALL, colour)
            bx = 0.83 * W
            d.rectangle([bx * S, (buttons[0][1] - y_off - 8) * S, (bx + 12) * S, (buttons[0][1] - y_off + 8) * S], outline=GREY, width=3)
            sx = 0.92 * W
            d.rectangle([sx * S, (buttons[0][1] - y_off - 2) * S, (sx + 14) * S, (buttons[0][1] - y_off + 8) * S], outline=GREY, width=3)
            d.line([(sx + 7) * S, (buttons[0][1] - y_off - 9) * S, (sx + 7) * S, (buttons[0][1] - y_off + 2) * S], fill=GREY, width=3)

        if self.opened is None:
            for p in self.posts:
                if p.bottom < self.top or p.top > self.top + H:
                    continue
                y0 = p.top - self.top
                d.ellipse([16 * S, (y0 + 12) * S, 56 * S, (y0 + 52) * S], fill=(200, 205, 215))
                text(TEXT_X, y0 + 12, p.author, F_BOLD)
                text(TEXT_X + width(p.author, F_BOLD) + 6, y0 + 12, f"@{p.handle}" + (f" · {p.age}" if p.age else ""), F_BODY, GREY)
                if p.ad:
                    text(W - 40, y0 + 12, "Ad", F_BODY, GREY)
                lines, clipped = self.lines_of(p)
                for i, line in enumerate(lines):
                    if clipped and i == len(lines) - 1:
                        text(TEXT_X, y0 + 32 + 20 * i, p.more[4] + "…", F_BODY)
                        text(p.more[0], y0 + 32 + 20 * i, "Show more", F_BODY, BLUE)
                    else:
                        text(TEXT_X, y0 + 32 + 20 * i, line, F_BODY)
                if p.media:
                    my = y0 + 32 + 20 * len(lines) + 6
                    d.rounded_rectangle([TEXT_X * S, my * S, (W - 16) * S, (my + p.media) * S], radius=28, fill=(70, 90, 140))
                row(p.buttons, p.counts, p.liked, self.top)
                d.line([0, (p.bottom - self.top) * S, W * S, (p.bottom - self.top) * S], fill=LINE, width=2)
        else:
            p = self.posts[self.opened]
            if not self.bar_hidden:
                d.line([18 * S, 76 * S, 36 * S, 76 * S], fill=INK, width=4)
                d.line([18 * S, 76 * S, 26 * S, 68 * S], fill=INK, width=4)
                d.line([18 * S, 76 * S, 26 * S, 84 * S], fill=INK, width=4)
                text(62, 66, "Post", F_TITLE)
            d.ellipse([16 * S, 112 * S, 56 * S, 152 * S], fill=(200, 205, 215))
            text(66, 114, p.author, F_BOLD)
            text(66, 134, f"@{p.handle}", F_BODY, GREY)
            y = 166
            for line in wrap(p.text, F_BIG, W - 32):
                text(16, y, line, F_BIG)
                y += 24
            text(16, y + 10, "19:14 · 25.11.26 · 6,4M Views", F_BODY, GREY)
            big = [(16 + 78 * k, y + 60) for k in range(4)]
            row(big, p.counts, p.liked, 0)
            text(16, y + 96, "Most relevant", F_BOLD)
            d.ellipse([16 * S, (y + 130) * S, 56 * S, (y + 170) * S], fill=(200, 205, 215))
            text(TEXT_X, y + 130, "Late Shift", F_BOLD)
            text(TEXT_X, y + 150, "Threads like this one are useful, actually.", F_BODY)
            d.rounded_rectangle([16 * S, 812 * S, (W - 16) * S, 852 * S], radius=40, fill=(239, 243, 244))
            text(36, 822, "Post your reply", F_BODY, GREY)
        d.rectangle([0, 0, W * S, 54 * S], fill=(255, 255, 255))     # the status bar covers what scrolls under it
        text(40, 20, "13:00", F_BOLD)
        d.rounded_rectangle([140 * S, 14 * S, 262 * S, 48 * S], radius=34, fill=(0, 0, 0))
        text(W - 70, 20, "5G", F_BOLD)
        return np.asarray(img)[..., ::-1].copy()

    # ------------------------------------------------------------------ what a reader would make of the screen
    def reading(self) -> dict:
        def fields(p, text, cut):
            return {"author": "" if cut == "top" else p.author, "handle": "" if cut == "top" else p.handle,
                    "age": "" if cut == "top" else p.age, "text": text, "quoted_author": "", "quoted_text": "",
                    "media": "image" if p.media else "none", "ad": p.ad, "cut": cut,
                    "interest": 0.0 if p.ad else p.interest, "reason": p.reason}

        if self.opened is not None:
            return {"screen": "other", "posts": [fields(self.posts[self.opened], self.posts[self.opened].text, "none")]}
        out = []
        for p in self.posts:
            lines, clipped = self.lines_of(p)
            first_line = p.top + 32
            seen = [line for i, line in enumerate(lines) if self.top + 54 <= first_line + 20 * i <= self.top + H - 20]
            if p.bottom - 20 < self.top + 54 or p.top + 20 > self.top + H:
                continue
            cut = "top" if p.top + 12 < self.top + 54 else "bottom" if p.buttons[0][1] > self.top + H else "none"
            if cut == "top" and not seen:
                continue  # only its buttons are left on screen: nothing to read
            text = " ".join(seen)
            if clipped and seen and seen[-1] == lines[-1]:
                text = text[:len(text) - len(lines[-1])] + p.more[4] + "… Show more"
            out.append(fields(p, text, cut))
        return {"screen": "feed", "posts": out}


class Reader:
    """Stands in for read_feed.py --watch: some seconds after a photo appears, its NNN.json does too."""

    def __init__(self, out_dir, seconds: float = 4.0, until: int = 10 ** 6):
        self.out_dir, self.seconds, self.until = out_dir, seconds, until
        self.due, self.ticks = {}, 0

    def tick(self):
        self.ticks += 1
        if self.ticks % 5:
            return
        runs = sorted(self.out_dir.glob("swipe_test_*"))
        if not runs:
            return
        for photo in sorted(runs[-1].glob("[0-9][0-9][0-9].jpg")):
            if photo not in self.due and int(photo.stem) <= self.until:
                self.due[photo] = (CLOCK.now + self.seconds, WORLD.phone.reading())
        for photo, (when, answer) in list(self.due.items()):
            if when is not None and CLOCK.now >= when:
                tmp = photo.with_suffix(".json.tmp")
                tmp.write_text(json.dumps({"photo": photo.name, **answer}))
                tmp.replace(photo.with_suffix(".json"))
                self.due[photo] = (None, answer)
