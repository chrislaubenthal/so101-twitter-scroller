# Architecture

How the pieces fit, and why they are built this way. The module docstrings in `tools/` go further; this
page is the map.

## The idea in one paragraph

The arm has no model of the phone and no learned policy. A person shows a few poses once with the leader
arm; the tools generate every motion as a path between those poses, and they find out where the glass is
by touching it. The camera rides on the arm and always photographs from the same pose, so a pixel of the
photo is a place on the table, and one arm pose puts the stylus on it. Deciding what to do is split by
how fast an answer is needed: where the buttons are is answered on the Mac in a fraction of a second,
what a post says and whether it is interesting is answered by a vision model in a few seconds.

## Three coordinate systems

| Name | Unit | Where it comes from |
|---|---|---|
| joint command | degrees, six joints | what is sent to the follower. Poses are stored as *commands*, not as measured positions: on the glass the command lies a little "below" the surface, and that difference is the contact force |
| photo pixel | pixels of the upright photo | the camera at the photo pose |
| page point | CSS points of the page on the phone | reported by the test page for every touch (bench only) |

The tap map ties photo pixels to joint commands. On the bench, the dot pattern (`pattern.py`) ties page
points to photo pixels, so a touch the page reports can be put into the photo.

## Motion: `swipe.py`

- **Taught poses** (`gestures/<name>.json`): `park`, `hover`, `start`, `end`, and optionally `photo`
  (camera over the phone) and `back` (stylus on the Back arrow). Taught by teleoperation, stored with the
  P gain they were taught at: another gain makes the arm sag differently, and height and pressure change.
- **The lowering**: `start - hover`, the joint motion that brings the stylus from hovering onto the
  glass. Everything that presses is expressed as a share of it (`--press`, the depths on the bench).
- **A swipe** is a list of segments (`approach`, `hover`, then `land` or `set_down`/`settle`/`drag`,
  `hold`, `relax`, `lift`, `return`). The default lands on the glass already moving, slows to a stop,
  stands still, lets go of the tension that dragging wound into the arm, and lifts straight up.
  `--classic` sets the stylus down standing still; `--arc` is an earlier fly-through.
- **The long form** (`scroll.py --long`) keeps the taught line and changes how the stylus meets it: the
  stroke begins before the taught start (`reach`), the press follows a profile along the way
  (`landing_path`), so that the stylus sinks through the surface while it moves, and the lift takes back a
  little of the stroke (`lift_off`) so that the tip does not wipe over the glass as it leaves. Below the
  height at which it flies in, the stylus follows a lowering that the bench found to go straight down
  (`plumb`), so that pressing on after the landing does not carry the tip sideways. The profile comes from
  the glass as it was felt along the stroke (`bench.py line`) and is read from `gestures/<name>.line.json`.
  `swipe.long_profile` lays the shape that worked on the arm over a felt line (`bench.py classic
  --auto-long`); `swipe.press_profile` is an earlier, gentler shape. `swipe.higher` moves the flight in and
  the landing further up the display, for the second try of a swipe that moved nothing.
- **Through the air** the stylus travels in an arch (`ARCH`): on the straight way the shoulder trails its
  command and the stylus grazes the glass. Out of the photo pose, where the tip stands close over the
  display, it first rises on the spot (`leave_rest`): setting out sideways at once, the base turned while
  the shoulder still trailed its command by up to ten degrees, and the tip touched. The arm counts as
  standing in the photo pose at the taught command and also where it was last settled for a photo
  (`arm.rest_q`, noted by `PhotoPose.enter`): settling by the measured angles leaves the command two to
  three degrees beside the taught one, and compared with the taught command alone the lift never happened
  on the real arm. The way home at the end of a run rises first as well (`tap_map.Session.__exit__` and the
  end of `swipe.py`'s own run), in moves that Ctrl+C cannot break off; with a camera on a stand the arm rests
  in the park pose and nothing is lifted. State on 2 December 2026, 08:45: the lift before taps and swipes has
  run for 20 departures on the real arm, the lift on the way home not yet.
- Every control tick (50 Hz) is logged with a tag (`TAG`) that says which segment it belongs to. The
  bench uses the tags to tell a planned touch from one that should not have happened.

## The tap map: `tap_map.py`

`TapMap` turns a pixel of the photo into the commanded pose whose stylus lands there. It is a smooth
surface fitted through measured pairs (pixel, command), not kinematics: the arm's sag, play and dead
bands are in the measurements.

- `teach` shows nine touch poses with the leader; `calibrate`, `check` and `extend` measure by photos of
  a dot that the page draws where it was touched.
- `bench.py glass` measures the same map through the page's own reports, and twice: along the taught
  lowering (`samples`, used by the swipe) and straight down (`pecks`, used by taps, each with the height
  it was felt from). Map files written this way have `"version": 2`.
- `PhotoPose` brings the arm into the photo pose the same way every time and measures what is left of the
  difference; `to_reference` shifts a pixel of the photo just taken to where a photo taken exactly at the
  photo pose would show it (with the registration from `bench.py register`).
- `tap` drives one tap: over the spot in an arch, down at an even speed, a short rest, up. How deep, how
  fast, how long at the bottom and how fast up again come from the map (`peck`), where `bench.py tune`
  writes what the page graded best.

## One desk, one phone: `rig.py`

`gestures/rig.json` holds what belongs to a desk and a phone: the serial ports of the two arms, how the
camera's picture has to be turned (`camera_rotate`), and the phone: its screen in points (`screen_pt`), the
millimetres per point (`mm_per_pt`), how close to the lower edge a touch may begin (`bottom_mm`), how far
below the top of the screen the test page may start (`page_top_pt`), and where the X app puts its buttons
as shares of the display (`x_app`). `rig.py` lays the file over the values of the rig the tools were built
on (an iPhone 16 Pro), key by key; `swipe.py` takes the ports from it, `tap_map.py` and `bench.py` the
millimetres, `pattern.py` the screen, `look.py` the button places, `bench.py` the default of `--rotate`.
The tools read it when they start. `SO101_RIG` names another file: the tests use that, so that they never
read a real desk. An optional `lying_pose` (six joint angles, written by hand) says where the arm lies with
its motors off; `wake.py` lays it down there after a run that had to be killed.

## The guided setup: `setup.py`

A list of steps, each with a sentence of what it is for, the tool it runs (in its own process, in the same
terminal), a pass mark, and a check that reads what the tool wrote: the exit code, `results.json` of the
bench's folder, the map, the rig file. `gestures/setup.json` notes what passed. A step that is run again
and changes what later steps measured (the phone fixed anew, poses, the nine places, the map) makes their
notes void. The setup measures nothing itself and drives no motor itself. The pass marks are in `MARKS` at
the top of the file, each with the number measured on the first rig.

## Perception

**On the Mac: `look.py`** (about 0.3 s per photo)

- `find_display`: the outline of the lit display, four corners. A display that has not moved keeps its
  known shape, so tape around the phone does not bend the outline.
- `read_text`: every line of text with its place, by Apple's Vision framework through `look.swift`.
- `show_more`, `find_rows` (the row of buttons under each post and the place of its heart, with how pink
  it is), `opened_post`, `back_arrow`.
- `compose_button` (the round blue "+" that floats over the feed), `menu_open` (the menu of a post),
  `side_menu` (the menu from the left edge), `text_lines` (whether long lines begin in the text column of a
  feed post or at the rim of the display). From these, `View.long_text`: one long post fills the screen, with
  no row of buttons in view. And the signs of an opened post only count while the "+" button is not in view
  or a menu hangs over the screen: otherwise they stand in a screenshot that somebody posted.

**In the cloud: `read_feed.py`** (about 8 s per photo)

- One request per photo to the Gemini Interactions API with a JSON schema: author, handle, age, text,
  quoted post, media, ad, whether the post is cut off at an edge, and with interests an `interest` from 0
  to 1 with a one-line `reason`.
- `merge` puts the per-photo answers into one list: a post seen whole in one photo and cut off in the
  next is one post; names and texts are taken from the reading the others agree with most.
- Two readings count as one post if author and text agree closely enough (`same_post`). Long texts are
  compared without difflib's shortcut for frequent letters, which from 200 characters on makes two readings of
  one post look unlike; a handle whose beginning the stylus hid is the same account if what is left is the end
  of the full one.
- Answers are stored beside the photos (`NNN.json`), so no photo is paid for twice.
- The key comes from the environment or the keychain and is never printed or written.

## Deciding: `scroll.py`

`Run.attend` is everything that happens between two swipes:

1. `go_back`: the local look says "an opened post" → tap the Back arrow (pull the page down first if the
   bar with the arrow is hidden), photograph, check. With the menu from the left edge open it taps beside
   the menu instead: Back does not close it.
2. `expand`: tap the first "Show more" not tried yet, photograph what it reveals.
3. `reading`: wait (up to `--read-wait-s`) for the model's answer to the newest photo.
4. `like`: for posts at or above `--threshold`, find the post's button row (`look.own_rows`), skip hearts
   that are pink already and posts liked before, then tap the heart, or only hover over it in rehearsal.
5. `swipe`: the taught gesture, or with a bench map the stroke laid onto the display as this photo shows it.
   `after_swipe` compares the lines of text before and after: if they stand where they stood, the swipe
   moved nothing and is driven once more, landing higher up.

`--no-like` leaves step 4 out. A tap on "Show more" that changed nothing is repeated once. No tap lands in
the bottom 2 cm of the display (`LOWEST_TAP`), where the app's bar with Home and Search sits: a link or a
heart that low waits for the next swipe. A screen that the reading calls no feed gets a tap on Back as well,
unless the local look sees one long post filling the screen (`View.long_text`): there the tap would land in
the text and open the post. With `--feed-only` (for runs that nobody watches) `plainly_feed` is asked before
every swipe: a row of buttons found on this computer, one long post filling the screen under the feed's "+"
button, or a reading that calls the photo a feed, is proof; one screen in a row may pass without it, the
next ends the run.

What the arm does is written to `actions.json`, what it is doing right now to `status.json`; the live
page shows both.

## The live page: `live_page.py`

A small local web server (127.0.0.1 only) with one page. It reads the photos of the run in progress
(unless `--no-read`), shows the camera's view cropped to the display, the posts in feed order with
interest and likes, a few counts, and a digest (headline, summary, topics) that the model rewrites every
few posts (`digest.json`). `--replay` plays a finished run from its stored answers.

## The morning mail: `mail.py`

One request to the model with the merged posts of a run (author, interest, text) and the counts worked out
here (posts read, ads, posts below an interest of 0.2). The answer is a subject, a body of three or four
sentences and the numbers of the posts it points to; it is stored as `mail.json`. `--send` sends it by SMTP
through Gmail, with an app password that is read from the keychain at that moment and nowhere else.

## The night shift: `wake.py`

A loop around `scroll.py`: wait for the starting time, then run blocks (`scroll.py --long --feed-only`, each in
its own process and its own run folder) until the end time. Between blocks the arm lies with its motors off
and the servo temperatures are read over the bus, which is free then. After every block `merge_shift` puts the
readings of all blocks into one list: the photos are counted through (`read_feed.photo_number` takes the
number it is given), so the screen that ends one block and begins the next merges like two photos of one run.
`outputs/shift_<time>/` holds `log.txt`, `blocks.json`, `tweets.json` and at the end `mail.json`. A block is
stopped by Ctrl+C to its process (the run then lifts the stylus and parks); a process that does not listen is
killed, and `rescue` brings the arm down in a short process of its own, to the pose `lying_pose` returns, or
not at all if that pose is not known. `camera_record.py` can film a block: it asks the camera service for
frames beside the run, writes them at the pace of the clock, and notes the time of every frame.

## The bench: `phone.py`, `phone_page.html`, `bench.py`

`phone.py serve` serves one page to the phone and collects what it reports. Scenes: `rings` (the
measuring sheet), `blank`, `grid` (a dot pattern for the camera), `feed` (a copy of the X timeline with
invented posts). Only the page and the phone's reports are reachable from the local network; everything a
tool uses answers this computer alone.

`bench.py` runs the arm against that page:

| Command | Question |
|---|---|
| `register` | how does the photo move when a joint is a little off the photo pose? |
| `glass` | where is the page in the photo, and at which pose does the stylus touch which place? |
| `taps` | are taps reported, where do they land, as one tap, as a drag, or as two touches? |
| `tune` | which depth, speed, rest and lift make the cleanest tap? Variants are tried, the page grades them, the better ones stay |
| `where` | where does the page lie in the photo now? `--store` notes that anew in the map, so that the bench's own tests aim right after the phone was moved |
| `upright` | which way up is the photo? The text recognition reads text whichever way it runs and says in which direction each word runs; from that follows how the picture has to be turned. Noted as `camera_rotate` |
| `swipes` | how far does a swipe scroll, does the feed coast on, does the touch set out sideways, does it open a post? |
| `line` | at which press does the page first feel the stylus, place by place along the taught stroke? `--auto`: the taught stroke first, then before its start, but only down to where the stylus is still 5 mm above the height from which a touch may begin (`floor_y`: `bottom_mm` above the lower edge of the display, as the map's photo showed display and page) |
| `classic` | where does the taught swipe land, how far does it drag, does the stylus wipe back as it leaves? `--auto-long` lays the long swipe over the line felt with `--auto`; `--store-long` keeps the swipe just measured as the gesture's long swipe if `long_faults` finds nothing against it |
| `loop` | the whole act of `scroll.py` on the copy of the feed, with the page's own knowledge standing in for the cloud reader |
| `night` | register, glass, swipes and loop in a row |

`tools/night.sh` strings the newer steps together for a night with nobody there: where, glass, taps, tune,
taps again, loop, the long swipe, loop again, each with its own log.

Guards, each of which stops the run, lifts the stylus and parks the arm: the page is not in front; a
touch arrives while the log tag says the stylus is in the air; the page does not confirm a touch that was
driven; the glass answers only after the stylus has stopped (a late answer is no measurement); a guess
does not fit the measurements around it; the page is no longer where the first photo showed it; a pose
leaves the range around the taught poses; a servo is too warm.

## Files

```
gestures/<name>.json           taught poses of the swipe                      (swipe.py teach)
gestures/<name>.tapmap.json    taught touch poses and the measured map        (tap_map.py, bench.py glass)
gestures/<name>.photo.json     how the photo moves with the arm               (bench.py register)
gestures/<name>.line.json      the glass felt along the taught stroke, and the long swipe  (bench.py line, classic --store-long)
gestures/rig.json              ports, camera_rotate, the phone                 (setup.py, bench.py upright)
gestures/setup.json            which steps of the setup have passed, with their numbers
gestures/interests.txt         what the owner cares about
gestures/mail.txt              sender and recipient of the morning mail
outputs/swipe_test_<time>/     a run: NNN.jpg, NNN.json, tweets.json, actions.json, status.json,
                               digest.json, mail.json, summary.json, log.npz, overview.jpg
outputs/bench_<time>/          a bench run: photos, results.json, log.npz
outputs/shift_<time>/          a night shift: log.txt, blocks.json, tweets.json (all blocks merged), mail.json
outputs/STOP                   ends a running shift
outputs/camera_video/          what the gripper camera saw during the blocks (wake.py --record)
outputs/liked.json             posts liked by earlier runs
```

## The simulation tests: `tests/`

`sim_world.py` is a small world for the tools: an arm with toy geometry that hangs below its command and
answers late, a table with a phone on it, a camera on the arm whose picture is bent by a lens and never
taken from exactly the same place twice. `sim_feed.py` is a phone that shows something like the X app.
`test_bench.py` and `test_feed.py` put the real page server between that phone and the tools, so the bench
runs as it does on the desk; `test_setup.py` runs the whole guided setup that way. The clock is simulated:
nothing waits. LeRobot's arm classes, the camera and the page link are replaced; everything else, the text
recognition included, is the real code.

## Why not a learned policy?

- **Precision.** A heart is a few millimetres wide, and the hobby servos have dead bands of two to three
  degrees. The map absorbs that because every place was felt the way it is later tapped.
- **Feedback.** A touchscreen says exactly what it felt. That makes measuring cheap and exact, and it is
  what a learning setup would need as its reward too.
- **Data and debugging.** A few poses shown once are the whole data set, every repetition is identical,
  and when something goes wrong a number says what: where the tap landed, how long it lasted, how far it
  slid.
- **The price.** The map is tied to the table and to one way of lowering the stylus. A phone that lies
  elsewhere needs new measurements, and a motion that was not felt cannot be trusted.
