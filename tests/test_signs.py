"""Test of the screen signs in tools/look.py, and of what tools/scroll.py does with them, on hand-made input.

Run:  <venv>/bin/python test_signs.py <repo>/tools <tmpdir>

The signs: the feed's "+" button (compose_button), the menu of a post (menu_open), the menu from the left edge
(side_menu), the text column (text_lines), and what follows from them: View.long_text (one long post fills the
screen), and an opened post that is none (somebody posted a screenshot of a post). In scroll.py: no tap in the
bottom strip of the display (too_low), no tap on Back into a long post, a tap beside the side menu instead of
on Back. They were added after the first unattended run on 2 December 2026.

Nothing here is a photo. The lines of text are written by hand, the way the text recognition returns them (every
word invented), the display is four corners, the pictures are drawn, and a run of scroll.py is one with nothing
behind it: its photos are views handed in, its taps are only noted. Neither the text recognition nor the simulated
world is used. So this says what the code does with clean input, not how well the signs hold on photos of a feed.
"""

import contextlib
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
os.environ["SO101_RIG"] = str(TMP / "gestures" / "rig.json")     # never the rig of a real desk
sys.path.insert(0, str(TOOLS))
import look  # noqa: E402
import rig  # noqa: E402
import scroll  # noqa: E402
import swipe  # noqa: E402

failed = 0


def check(cond, text):
    global failed
    failed += not cond
    print(("  ok   " if cond else "  FAIL ") + text)


def said(fn, *a, **k):
    """Run fn and return (its result, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*a, **k)
    return result, out.getvalue()


# ----------------------------------------------------------------------------- a display, lines of text, a picture
CORNERS = np.array([[240.0, 190.0], [630.0, 150.0], [640.0, 1060.0], [262.0, 1010.0]])   # top-left first, clockwise: seen a little from the side
DISPLAY = look.Display(CORNERS)
BLUE = (240, 155, 29)          # the blue of the "+" button: blue, green, red
PLACE = (0.88, 0.905)          # where the button floats (u, v): within look.COMPOSE_AT
BUTTON = DISPLAY.at(*PLACE)


def line(text, u0, v, u1, half=0.011):
    """A line of text as the text recognition returns it: from u0 to u1 across the display, at height v."""
    quad = np.array([DISPLAY.at(u0, v - half), DISPLAY.at(u1, v - half), DISPLAY.at(u1, v + half), DISPLAY.at(u0, v + half)])
    (x0, y0), (x1, y1) = np.floor(quad.min(axis=0)), np.ceil(quad.max(axis=0))
    return look.Line(text, 1.0, (int(x0), int(y0), int(x1), int(y1)))


def worded(texts):
    """Lines that matter by their words alone (the two menus are told by words)."""
    return [line(text, 0.15, 0.20 + 0.05 * k, 0.60) for k, text in enumerate(texts)]


def screen(button=None, wide=0.13, colour=BLUE, shape="disc"):
    """A photo, drawn: a white display on a green table, and on it a button `wide` display widths across at `button` (u, v)."""
    img = np.full((1280, 720, 3), (96, 132, 98), np.uint8)
    cv2.fillConvexPoly(img, np.round(CORNERS).astype(np.int32), (255, 255, 255), cv2.LINE_AA)
    if button is not None:
        x, y = (int(round(v)) for v in DISPLAY.at(*button))
        r = int(round(wide * DISPLAY.width / 2))
        if shape == "disc":
            cv2.circle(img, (x, y), r, colour, -1, cv2.LINE_AA)
            for dx, dy in ((r // 3, 0), (0, r // 3)):          # the white "+" in its middle
                cv2.line(img, (x - dx, y - dy), (x + dx, y + dy), (255, 255, 255), 2, cv2.LINE_AA)
        elif shape == "ring":
            cv2.circle(img, (x, y), r, colour, 4, cv2.LINE_AA)
        else:                                                   # a square picture of the same size
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), colour, -1)
    return img


STORY = ["The lighthouse keeper wrote down the weather every", "morning for forty years, and nobody asked him to.",
         "When the lamp was replaced by an electric one he", "kept the old oil can on the windowsill, polished,",
         "next to a jar of sea glass sorted by colour.", "Visitors were told that the green pieces come from",
         "bottles and the blue ones from medicine jars, and", "that brown is common and red is very rare.",
         "He never found a red piece. His notebooks end with", "a line about fog and a small drawing of a gull."]


def story(u0, count=len(STORY)):
    """The long text as lines one under the other, each beginning at u0."""
    return [line(text, u0, 0.14 + 0.075 * k, u0 + 0.78) for k, text in enumerate(STORY[:count])]


IN_FEED, AT_RIM = story(0.15), story(0.04)     # as a post in the feed shows it (right of its author's picture), and as an opened post does
OPENED_WORDS = [line("Post", 0.44, 0.075, 0.56), *story(0.04, 4), line("08:15 · 14 Mar 26 · 1,204 Views", 0.04, 0.50, 0.62),
                line("Most relevant", 0.04, 0.58, 0.30), line("Post your reply", 0.16, 0.95, 0.48)]
POST_MENU = ["Not interested in", "this post", "View post", "interactions", "Report post", "Request Community", "Note"]
SIDE_WORDS = ["Profile", "Premium", "Communities", "Bookmarks", "Lists", "Spaces", "Settings and privacy"]

# ----------------------------------------------------------------------------- the "+" button
print('look.compose_button: the round blue "+" of the feed')
found = look.compose_button(screen(PLACE), DISPLAY)
check(found is not None and float(np.abs(found - BUTTON).max()) < 2.0, "a filled blue disc of the button's size at its place is found, where it was drawn")
check(all(look.compose_button(screen(PLACE, wide), DISPLAY) is not None for wide in (0.122, 0.145)),
      "... also as small and as large as it was measured on photos (0.122 and 0.145 display widths)")
check(look.compose_button(screen(), DISPLAY) is None, "no disc: not found")
check(look.compose_button(screen(PLACE, 0.20), DISPLAY) is None and look.compose_button(screen(PLACE, 0.08), DISPLAY) is None,
      "a disc too large (0.20) or too small (0.08): not found")
check(look.compose_button(screen(PLACE, colour=(150, 150, 150)), DISPLAY) is None, "a grey disc: not found")
check(look.compose_button(screen(PLACE, colour=(40, 40, 230)), DISPLAY) is None, "a red disc: not found")
check(look.compose_button(screen((0.12, 0.905)), DISPLAY) is None and look.compose_button(screen((0.5, 0.5)), DISPLAY) is None,
      "the same disc at the lower left, or in the middle of the display: not found")
check(look.compose_button(screen((0.70, 0.905)), DISPLAY) is None and look.compose_button(screen((0.88, 0.75)), DISPLAY) is None,
      "... or a little beside or above its place")
check(look.compose_button(screen(PLACE, shape="ring"), DISPLAY) is None, "a blue ring is not filled: not found")
check(look.compose_button(screen(PLACE, shape="square"), DISPLAY) is None, "a blue square is not round: not found")

# ----------------------------------------------------------------------------- the two menus
print("look.menu_open: the menu of a post")
check(look.menu_open(worded(POST_MENU)), "entries of the menu, broken over two lines as the app shows them: open")
check(look.menu_open(worded(["Not intercsted in", "this post", "Vicw post"])), "two entries with a letter misread each: open")
check(not look.menu_open(worded(STORY + ["Report post"])), "one entry alone is not enough")
check(not look.menu_open(worded(STORY)) and not look.menu_open([]), "a post's text, or no text at all: not open")
check(not look.menu_open(worded(["Note", "View", "this post"])), "scraps of the entries are no entries")

print("look.side_menu: the menu from the left edge")
check(look.side_menu(worded(SIDE_WORDS)), "its entries one under the other: open")
check(look.side_menu(worded(["Profi le", "Bookmarhs", "Communitles"])), "three entries, each a little misread: open")
check(not look.side_menu(worded(["Profile", "Lists"] + STORY)), "two entries are not enough")
check(not look.side_menu(worded(["Help Center", "Profile"])) and look.side_menu(worded(["Help Center", "Profile", "Bookmarks"])),
      '"Help Center" counts once: with one other entry it is no side menu, with two others it is')
check(look.side_menu(worded(["Help Centre", "Lists", "Spaces"])), "... and the other spelling counts the same")
check(not look.side_menu(worded(["My profile needs a new picture", "Two lists of spaces worth a visit", "The history of the old harbour"])),
      "the same words inside sentences of a post: not open")
check(not look.side_menu(worded(STORY)) and not look.side_menu([]), "a post's text, or no text at all: not open")
check(not look.side_menu(worded(POST_MENU)) and not look.menu_open(worded(SIDE_WORDS)), "neither menu is taken for the other")

# ----------------------------------------------------------------------------- the text column
print("look.text_lines: where the long lines begin")
check(look.text_lines(IN_FEED, DISPLAY) == (10, 0), "ten lines of a post in the feed: all in the column, none at the rim")
check(look.text_lines(AT_RIM, DISPLAY) == (0, 10), "the same lines in an opened post: all at the rim")
around = [line("Ada Li · 4h", 0.15, 0.10, 0.42), line("at the very top of the display there is a line", 0.15, 0.05, 0.93),
          line("and at the very bottom there is another one", 0.15, 0.95, 0.93), line("eginning is hidden by the stylus, the rest is not", 0.30, 0.90, 0.93)]
check(look.text_lines(story(0.15, 5) + around, DISPLAY) == (5, 0),
      "a short line, a line in the top or bottom 8 % of the display, and one whose beginning is hidden count for neither")
check(look.text_lines([line(STORY[0], u0, 0.5, u0 + 0.6) for u0 in (0.11, 0.21)], DISPLAY) == (2, 0)
      and look.text_lines([line(STORY[0], u0, 0.5, u0 + 0.6) for u0 in (0.09, 0.235)], DISPLAY) == (0, 0)
      and look.text_lines([line(STORY[0], 0.07, 0.5, 0.67)], DISPLAY) == (0, 1),
      "the column runs from 0.10 to 0.22 of the display's width, the rim ends at 0.08; in between and beyond is neither")
check(look.text_lines([line(STORY[0], 0.15, 0.5, 0.42), line(STORY[1], 0.15, 0.6, 0.48)], DISPLAY) == (1, 0),
      "a line counts from 0.3 of the display's width on")

# ----------------------------------------------------------------------------- one long post fills the screen
print("look.View.long_text: one long post fills the screen")


def view(opened=False, links=(), rows=(), compose=None, menu=False, text=(0, 0), side=False, lines=()):
    return look.View(list(lines), DISPLAY, opened, list(links), list(rows), 0.0, compose, menu, text, side)


check(view(compose=BUTTON, text=(10, 0)).long_text, 'the "+" button in view, no row of buttons, ten lines in the column: a long post')
check(view(compose=BUTTON, text=(look.LONG_TEXT, 1)).long_text and not view(compose=BUTTON, text=(look.LONG_TEXT - 1, 0)).long_text,
      f"{look.LONG_TEXT} lines are enough and one line at the rim is forgiven; {look.LONG_TEXT - 1} lines are too few")
check(not view(compose=BUTTON, text=(10, 2)).long_text, "two lines at the rim: not the feed's column")
check(not view(text=(10, 0)).long_text, 'without the "+" button it is no long post in the feed (an opened post has none)')
check(not view(compose=BUTTON, text=(10, 0), rows=["a row"]).long_text, "with a row of buttons in view it is the plain feed, which needs no such proof")
check(not view(compose=BUTTON, text=(10, 0), opened=True).long_text and not view(compose=BUTTON, text=(10, 0), menu=True).long_text,
      "an opened post, or a menu over the screen: no long post")
check(not look.View([], None, False, [], [], 0.0).long_text, "a view made the old way (no signs given) is no long post")

# ----------------------------------------------------------------------------- everything at once, the text recognition replaced
print("look.look: the signs together (the lines are handed in instead of read)")


def looked(lines, **picture):
    look.read_text = lambda photo: list(lines)
    return look.look(screen(**picture), TMP / "drawn.jpg", DISPLAY)


seen = looked(IN_FEED, button=PLACE)
check(seen.long_text and seen.text == (10, 0) and seen.compose is not None and not seen.opened and not seen.menu and not seen.side,
      'a long text in the column under the "+" button: a long post in the feed, nothing else')
check(not looked(IN_FEED).long_text, 'the same text without the "+" button: no long post')
seen = looked(AT_RIM, button=PLACE)
check(not seen.long_text and seen.text == (0, 10), 'the text at the rim, with the "+" button in view (a profile has it too): no long post')
seen = looked(OPENED_WORDS)
check(seen.opened and seen.compose is None and not seen.long_text, 'title, views and reply field, no "+" button: an opened post')
seen = looked(OPENED_WORDS, button=PLACE)
check(not seen.opened and seen.compose is not None, 'the same words with the "+" button in view: a screenshot of a post in the feed, not an opened post')
seen = looked(OPENED_WORDS + worded(POST_MENU), button=PLACE)
check(seen.opened and seen.menu, "... unless a post's menu hangs over the screen: its preview is the opened post")
seen = looked(IN_FEED + worded(POST_MENU), button=PLACE)
check(seen.menu and not seen.long_text and not seen.opened, "a post's menu over a long text: a menu, no long post")
seen = looked(worded(SIDE_WORDS))
check(seen.side and not seen.long_text and not seen.opened and seen.compose is None,
      "the entries of the side menu: the menu from the left edge, neither a long post nor an opened one")
seen = looked(IN_FEED, button=PLACE)
drawn = look.mark(screen(PLACE), seen)
x, y = (int(v) for v in seen.compose)
check(tuple(int(c) for c in drawn[y, x + int(0.08 * seen.display.width)]) == (0, 200, 255), 'look.mark draws a circle around the "+" button')
cv2.imwrite(str(TMP / "drawn.png"), screen(PLACE))
sys.argv = ["look.py", str(TMP / "drawn.png"), "--mark", str(TMP / "marked.png")]
_, text = said(look.main)
check("no opened post recognised, the feed's «+» button is in view, one long post fills the screen" in text and (TMP / "marked.png").exists(),
      "look.py on the picture says so in words")
look.read_text = lambda photo: OPENED_WORDS + worded(POST_MENU)
_, text = said(look.main)
check("an opened post, the feed's «+» button is in view, a menu lies over it" in text, "... and names a menu")
look.read_text = lambda photo: worded(SIDE_WORDS)
_, text = said(look.main)
check("the menu from the left edge is open" in text, "... and the menu from the left edge")

# ----------------------------------------------------------------------------- the bottom strip
print("scroll.too_low: the strip at the bottom of the display that is never tapped")


def pixel(u, v):
    return DISPLAY.at(u, v)


check(scroll.too_low(DISPLAY, pixel(0.55, 0.92)) and not scroll.too_low(DISPLAY, pixel(0.55, 0.80)), "0.92 of the display's height is in the strip, 0.80 is not")
check(all(scroll.too_low(DISPLAY, pixel(u, 0.87)) and not scroll.too_low(DISPLAY, pixel(u, 0.85)) for u in (0.05, 0.5, 0.95)),
      f"the strip begins at {scroll.LOWEST_TAP:g}, from the left edge to the right")
check(pixel(0.95, 0.85)[1] > pixel(0.05, 0.87)[1] and not scroll.too_low(DISPLAY, pixel(0.95, 0.85)),
      "it goes by the display, not by the row of the photo: a spot that lies lower in a slanted picture can still be above the strip")
check(not scroll.too_low(None, pixel(0.55, 0.92)), "without a display in the photo nothing is called too low (the map alone decides)")
strip_mm = (1.0 - scroll.LOWEST_TAP) * rig.IPHONE_16_PRO["screen_pt"][1] * rig.IPHONE_16_PRO["mm_per_pt"]
check(19.0 < strip_mm < 21.5, f"on the phone the tools were built on the strip is the bottom 2 cm ({strip_mm:.1f} mm)")

# ----------------------------------------------------------------------------- what scroll.py does with the signs
FEED = view(rows=["a row"], compose=BUTTON)
LONG_POST = view(compose=BUTTON, text=(10, 0))
SIDE = view(side=True)
OPENED = view(opened=True, lines=OPENED_WORDS)
OTHER, IS_FEED = {"screen": "other", "posts": []}, {"screen": "feed", "posts": []}
BESIDE, BACK = DISPLAY.at(*look.SIDE_CLOSE), look.back_arrow(OPENED_WORDS, DISPLAY).xy


def a_run(photos=(), reading=None, covered=True):
    """A run of scroll.py with nothing behind it: its next photos are the views handed in, its taps are only noted.
    `covered`: does the tap map cover a pixel? Yes or no for all of them, or a function of the pixel."""
    run = object.__new__(scroll.Run)
    run.a = SimpleNamespace(back_tries=3, no_expand=True, no_like=True, like=False, max_likes=3, threshold=0.8, probe_s=0.0)
    run.P, run.display, run.pose, run.out = {}, DISPLAY, None, TMP
    on_map = covered if callable(covered) else (lambda xy: covered)
    run.map = SimpleNamespace(normals=None, rotate=0, taps=SimpleNamespace(covers=lambda xy, margin_mm: bool(on_map(xy))))
    run.photos, run.kinds = [TMP / "000.jpg"], ["before"]
    run.actions = {"likes": [], "expanded": [], "returns": []}
    run.tried_links, run.handled, run.whole = [], [], []
    run.likes, run.unread, run.unsure, run.capped = 0, 0, 0, False
    run.tapped, run.told, coming = [], [], list(photos)
    run.tap = lambda xy, dry=False: run.tapped.append(np.asarray(xy, dtype=float))
    run.status = lambda state, text: run.told.append(text)
    run.save = lambda: None
    run.reading = lambda wait=True: reading

    def see(kind):
        run.photos.append(TMP / f"{len(run.photos):03d}.jpg")
        run.kinds.append(kind)
        return coming.pop(0)

    run.see = see
    return run


def at(tapped, where) -> bool:
    return bool(np.allclose(tapped, where))


def gone_back(run, seen, why):
    """go_back on this run: (the view it came back with, or None if it gave up as lost; what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            back = run.go_back(seen, why)
        except swipe.Lost:
            back = None
    return back, out.getvalue()


print("scroll.Run.reach and expand: no tap in the bottom strip")
run = a_run()
check(run.reach(pixel(0.55, 0.60)) and not run.reach(pixel(0.55, 0.92)), "on measured ground a spot above the strip may be tapped, a spot in it may not")
check(not a_run(covered=False).reach(pixel(0.55, 0.60)), "above the strip the map still decides")
run.display = None
check(run.reach(pixel(0.55, 0.92)), "with no display known, the map alone decides")
low = look.Target(pixel(0.55, 0.92), "show more", "piecesofseaglasssortedbycolour")
run = a_run()
back, text = said(run.expand, view(links=[low]))
check(not run.tapped and "bottom 2 cm" in text and "after the next swipe" in text, "a «Show more» in the strip is not tapped, and the run says why")
check(run.tried_links == [] and run.actions["expanded"] == [], "... and it is not put down as tried")
run.see = lambda kind: view()
back, text = said(run.expand, view(links=[look.Target(pixel(0.55, 0.60), "show more", low.key)]))
check(len(run.tapped) == 1 and at(run.tapped[0], pixel(0.55, 0.60)) and run.actions["expanded"][0]["result"] == "expanded",
      "one swipe later the same link stands higher and is tapped")
run = a_run(photos=[view()])
other = look.Target(pixel(0.40, 0.45), "show more", "anotelinkaboutfogandagull")
back, text = said(run.expand, view(links=[low, other]))
check(len(run.tapped) == 1 and at(run.tapped[0], other.xy) and run.tried_links == [other.key], "a link in the strip does not keep a higher one from being tapped")

print("scroll.Run.like: a heart in the bottom strip")
post = {"author": "Ada Li", "handle": "adali", "text": "The tide tables for the estuary are online at last, with every sandbank marked.",
        "interest": 0.9, "reason": "maps", "ad": False, "cut": "none"}


def heart_at(v):
    return look.Row(v, pixel(0.52, v), False, 0.0, [0.156, 0.32, 0.49, 0.66], f"{post['author']} {post['handle']} 4h {post['text']}")


run = a_run()
back, text = said(run.like, view(rows=[heart_at(0.90)]), {"posts": [post]})
check(not run.tapped and "the heart lies in the bottom 2 cm of the display" in text, "it is not pointed at, and the run says that it lies in the strip")
run = a_run(covered=False)
back, text = said(run.like, view(rows=[heart_at(0.50)]), {"posts": [post]})
check(not run.tapped and "the heart lies outside the tap map" in text, "a heart beyond the map is still called that")
run = a_run()
back, text = said(run.like, view(rows=[heart_at(0.50)]), {"posts": [post]})
check(len(run.tapped) == 1 and at(run.tapped[0], pixel(0.52, 0.50)) and "Rehearsal" in text, "a heart above the strip is pointed at as before")

print("scroll.Run.attend, left_post, plainly_feed: one long post fills the screen")
calls = []
run = a_run(reading=OTHER)
run.go_back = lambda seen, why: calls.append(why) or FEED
back, text = said(run.attend, LONG_POST)
check(calls == [] and back is LONG_POST and "one long post fills the screen" in text and "No tap on Back" in text,
      "the reader calls a long post in the feed «no feed»: no tap on Back, and the run says why")
back, text = said(run.attend, view())
check(calls == ["The reading sees no feed"] and back is FEED, "a screen that is no long post and that the reader calls «no feed»: Back, as before")
check(a_run(reading=OTHER).left_post(LONG_POST) and not a_run(reading=OTHER).left_post(view()),
      "after a tap on Back a long post in the feed counts as the feed, whatever the reader calls it")
check(a_run(reading=IS_FEED).left_post(view()) and a_run(reading=None).left_post(view()), "the reader calling it a feed, or no reader at all, counts as before")
run = a_run(reading=OTHER)
run.unsure = scroll.UNSURE_MAX
check(not run.plainly_feed(view()) and run.plainly_feed(LONG_POST) and run.unsure == 0, "--feed-only: a long post in the feed is proof of the feed")
check(run.plainly_feed(view()) and not run.plainly_feed(view()), "... after which one screen without proof passes, and the next does not")

print("scroll.Run.attend, go_back, plainly_feed: the menu from the left edge")
calls.clear()
run = a_run(reading=IS_FEED)
run.go_back = lambda seen, why: calls.append(why) or FEED
back, text = said(run.attend, SIDE)
check(calls == ["No feed"] and back is FEED, "the side menu is dealt with before anything else on the screen")
calls.clear()
back, text = said(run.attend, OPENED)
check(calls == ["A post is open"], "an opened post as before")
run = a_run(photos=[FEED], reading=IS_FEED)
back, text = said(run.go_back, SIDE, "No feed")
check(back is FEED and len(run.tapped) == 1 and at(run.tapped[0], BESIDE), "the menu is closed by one tap on the strip of the feed beside it")
check(float(np.linalg.norm(BESIDE - BACK)) > 0.7 * DISPLAY.width and not scroll.too_low(DISPLAY, BESIDE),
      "... which is at the right of the display, far from the Back arrow, and above the bottom strip")
check(run.told == ["Closing the menu"] and "the menu from the left edge is open, tapping beside it" in text and "Back in the feed" in text
      and run.actions["returns"] == [{"photo": 0, "taps": 1, "result": "feed"}], "the run says so and notes the return")
run = a_run(photos=[SIDE, FEED], reading=IS_FEED)
back, text = said(run.go_back, SIDE, "No feed")
check(back is FEED and len(run.tapped) == 2 and all(at(t, BESIDE) for t in run.tapped) and run.actions["returns"][0]["taps"] == 2,
      "a tap that was not felt: the menu is still open in the next photo and is tapped beside once more")
run = a_run(photos=[OPENED, FEED], reading=IS_FEED)
back, text = said(run.go_back, SIDE, "No feed")
check(back is FEED and len(run.tapped) == 2 and at(run.tapped[0], BESIDE) and at(run.tapped[1], BACK), "if a post is open afterwards, that one gets the tap on Back")
run = a_run(photos=[SIDE, SIDE, SIDE], reading=IS_FEED)
back, text = gone_back(run, SIDE, "No feed")
check(back is None and len(run.tapped) == 3 and run.actions["returns"] == [{"photo": 0, "taps": 3, "result": "lost"}],
      "a menu that does not close after three taps ends the run as lost: the arm does not go on tapping")
run = a_run(photos=[SIDE, SIDE, SIDE], reading=IS_FEED, covered=lambda xy: not at(xy, BESIDE))   # the map ends short of the spot beside the menu
back, text = gone_back(run, SIDE, "No feed")
check(run.reach(look.back_arrow(SIDE.lines, DISPLAY).xy, scroll.BACK_MARGIN_MM) and not run.reach(BESIDE)
      and back is None and not run.tapped and len(run.photos) == 1 and "No tap on Back here" in text and run.actions["returns"][0]["result"] == "lost",
      "the spot beside the menu is off the map: no tap at all, not on Back either although the map covers the arrow, and the try ends lost")
taught, real_tap = [], scroll.tap_map.tap
scroll.tap_map.tap = lambda *a, **k: taught.append(a)     # a tap on the Back pose that was taught for swipe.py would come through here
run = a_run(photos=[SIDE, SIDE, SIDE], reading=IS_FEED)
run.display, run.P, run.arm = None, {"back_touch": np.zeros(6)}, None
back, text = gone_back(run, SIDE, "No feed")
scroll.tap_map.tap = real_tap
check(back is None and not run.tapped and not taught and len(run.photos) == 1 and "No tap on Back here" in text,
      "no display known in the photo: no tap either, not even on a taught Back pose, and the try ends lost")
run = a_run(photos=[FEED], reading=IS_FEED)
back, text = said(run.go_back, OPENED, "A post is open")
check(back is FEED and len(run.tapped) == 1 and at(run.tapped[0], BACK) and run.told == ["Back to the feed"], "an opened post still gets its tap on the Back arrow")
run = a_run(reading=IS_FEED)
run.unsure = 0
check(not run.plainly_feed(SIDE) and not run.plainly_feed(view(side=True, rows=["a row"])),
      "--feed-only: with the side menu open the screen is never the feed, whatever the reader calls it")

print("scroll.Run.see: what it prints for each screen")
swipe.steady_photo = lambda cam, rotate, max_s, stop=None: (PICTURE["now"], True)
PICTURE = {"now": screen(PLACE)}


def printed(lines, **picture):
    PICTURE["now"] = screen(**picture)
    look.read_text = lambda photo: list(lines)
    run = a_run()
    del run.see
    run.photos, run.kinds = [], []
    run.arm, run.cam = SimpleNamespace(hold=lambda seconds, tag=0: None, stop=False), None
    run.a.photo_delay = run.a.steady_s = 0.0
    seen, text = said(run.see, "1")
    return text.strip()


text = printed(IN_FEED, button=PLACE)
check(text.startswith("Photo 000 (1): feed, one long post fills the screen"), f"a long post in the feed: {text}")
text = printed(worded(SIDE_WORDS))
check(text.startswith("Photo 000 (1): the menu from the left edge"), f"the side menu: {text}")
text = printed(OPENED_WORDS)
check(text.startswith("Photo 000 (1): an opened post"), f"an opened post: {text}")
text = printed(AT_RIM)
check(text.startswith("Photo 000 (1): no button row recognised"), f"anything else without a row of buttons: {text}")

print("\nALL OK" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
