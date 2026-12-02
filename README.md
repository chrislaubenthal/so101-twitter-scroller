# SO-101 Twitter scroller

A LeRobot SO-101 arm scrolls the X (Twitter) feed on an iPhone with a stylus. A camera on the gripper
photographs the screen after every swipe, a vision model reads the posts, and the arm acts on what it
sees: it taps Back when a post has opened by accident, taps "Show more" on shortened posts, and likes
what its owner would find interesting. A live page shows an audience what the robot is reading.

<!-- A photo or a short video of the arm at work belongs here. -->

No policy is trained. Every motion is a short generated path between a handful of poses that were shown
once with the leader arm, and the places the arm can tap were felt by the arm itself, not computed.
Perception is text recognition on the Mac plus a vision model in the cloud.

**Status, December 2026.** In the real X app, scrolling with the long swipe (`--long`), reading, tapping
"Show more" and liking ran in short runs by the owner (10 swipes each, a handful of them, on one evening).
`wake.py`, which runs a shift by the clock, was rehearsed once and then ran unattended for the first time on
2 December: 132 swipes in about an hour, ended early twice (see [Running it unattended](#running-it-unattended)).
A morning mail about what a run read can be written (`mail.py`); sending it needs a Gmail app
password. All of this was built and measured on one rig. `tools/setup.py`
is the way onto another one: it has run in simulation, not yet on a second arm. See
[Findings and limits](#findings-and-limits) and [What is still specific to my rig](#what-is-still-specific-to-my-rig).

## Quick start

1. **Set up your own arm and phone.** Install (below), then let the setup lead you through everything that
   belongs to your desk: ports, camera, the phone's size, the poses, the map of the glass, the tap, the swipe.
   It takes one to two hours, most of it the arm measuring by itself.

   ```bash
   ./venv_so101/bin/python tools/setup.py --dry-run     # the plan: every step, what it runs, what counts as passed
   ./venv_so101/bin/python tools/setup.py               # do it; started again, it goes on where it stopped
   ```

2. **Run it.** In two terminals:

   ```bash
   ./venv_so101/bin/python tools/live_page.py --open                    # reads the photos, shows the page
   ./venv_so101/bin/python tools/scroll.py --count 10 --long --no-like  # the arm
   ```

3. **Mind the three rules.** Likes are real and public (rehearsal is the default, `--like` taps for real).
   No touch may begin in the lowest 2 cm of the display: a stroke from down there closes the app. The phone
   stays taped where it was measured: move it, and the map has to be measured again.
   (`tools/bench.py where` photographs the test page and says how far the phone lies from there, and
   which way to push it back.)

## How it works

```mermaid
flowchart LR
    S["Swipe (arm)"] --> P["Photo from the photo pose<br/>(camera on the gripper)"]
    P --> L["look.py, on the Mac, 0.3 s:<br/>display outline, Show more,<br/>hearts, opened post"]
    P --> R["read_feed.py, Gemini, ~8 s:<br/>the posts as JSON,<br/>interest 0..1 and a reason"]
    L --> D{"scroll.py decides"}
    R --> D
    D -- "a post opened by accident" --> B["tap Back"]
    D -- "a post is shortened" --> M["tap Show more,<br/>photograph the full text"]
    D -- "interest at or above 0.8" --> H["tap the heart<br/>(rehearsal: only hover)"]
    D -- "then" --> S
    R --> V["live_page.py:<br/>page for the audience,<br/>posts, likes, digest"]
```

One round, in order:

1. **Swipe.** The stylus is dragged up the display and lifted, and the arm returns to the photo pose.
2. **Photo.** The camera rides on the arm, so it always looks from the same pose. The photo is saved as
   `NNN.jpg` in the run's folder.
3. **Look** (`look.py`, on this computer): where is the display, is this the feed or an opened post,
   where are the "Show more" links and the hearts. Apple's text recognition gets about one letter in ten
   wrong on these photos: enough to find a button, not enough to read a post.
4. **Read** (`read_feed.py` or `live_page.py`, running alongside): the photo goes to Gemini, which returns
   the posts it sees and, given a list of interests, how likely the owner is to find each one interesting.
   Most posts show up in two photos; the readings are merged so that every post appears once.
5. **Act** (`scroll.py`): Back first, then "Show more", then wait for the reading and like what is above
   the threshold. Every tap goes through the tap map.

| Tool | What it does |
|---|---|
| `tools/setup.py` | The guided first run on a new arm and phone: chains the tools below, checks every step against a pass mark, remembers what is done |
| `tools/rig.py` | What belongs to one desk and one phone, in one file (`gestures/rig.json`): serial ports, how the photo is turned, the phone's size, where the X app puts its buttons |
| `tools/swipe.py` | Teach the poses of the swipe with the leader arm and replay it: a generated path between taught poses, so length, speed and pressure can be changed afterwards |
| `tools/tap_map.py` | The tap map: from a pixel of the photo to the arm pose whose stylus lands there. Nine touch poses are shown with the leader, the rest is measured by the arm |
| `tools/scroll.py` | The whole act: swipe, photo, look, act |
| `tools/look.py`, `look.swift` | What is on the screen, in 0.3 s, with Apple's Vision framework |
| `tools/read_feed.py` | The posts in the photos, read by Gemini and merged into one list (`tweets.json`) |
| `tools/live_page.py`, `live_page.html` | The live page: the camera's view, the posts as they are read, likes, counts, a digest with topics |
| `tools/mail.py` | The morning mail: a few sentences about what a run read, written by the model from `tweets.json`; `--send` sends it through Gmail |
| `tools/wake.py` | The night shift: at a set time the arm wakes and scrolls in blocks until another set time, lying down with its motors off in between; the posts of all blocks become one list, and `mail.py` writes the mail from it |
| `tools/camera_record.py` | Records what the gripper camera sees as a video while a run goes on, with the time of every frame |
| `tools/camera_shot.py` | The USB camera through ffmpeg, a sharpness meter, and a camera service for tools that macOS gives no camera |
| `tools/phone.py`, `phone_page.html` | The test page on the phone: a measuring sheet, a dot pattern, and a copy of the X timeline with invented posts. It reports every touch |
| `tools/bench.py`, `pattern.py` | The test bench: the arm practises on that page and the page says what the glass felt |
| `tools/night.sh` | A night on the test page with nobody there: the bench's steps in a row, each with its own log |
| `tools/servo_info.py` | Read-only diagnostics of the servos |
| `tests/` | The simulation tests: the tools against a simulated arm, phone and camera (`tests/run.py`) |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Hardware

- SO-101 follower and leader arm (Feetech STS3215 servos), driven with LeRobot at P gain 16
- a capacitive stylus tied to the fixed jaw of the gripper
- a small 720p USB camera on the gripper, looking down at the phone from the photo pose
- an iPhone (developed with an iPhone 16 Pro), **fixed to the table**: a stylus that presses and moves
  drags a loose phone along
- a Mac. The tools use macOS for the camera (ffmpeg with AVFoundation), the text recognition (Vision)
  and the keychain; they are not written for other systems

## Install

Python 3.12 (3.14 breaks LeRobot's argument parser), LeRobot 0.6.1:

```bash
python3.12 -m venv venv_so101
./venv_so101/bin/pip install -r requirements.txt
brew install ffmpeg
xcode-select --install        # the Swift compiler; look.swift is built on first use
```

- **Arms.** Calibrate both with LeRobot (`lerobot-calibrate`, ids `follower` and `leader`). The setup finds
  the two serial ports (you unplug one cable when asked) and notes them in `gestures/rig.json`. Set in the
  environment, they go before the file:

  ```bash
  export SO101_FOLLOWER_PORT=/dev/tty.usbmodemXXXXXXXX
  export SO101_LEADER_PORT=/dev/tty.usbmodemYYYYYYYY
  ```

- **Gemini API key.** Either in the environment (`export GEMINI_API_KEY=...`) or in the macOS keychain;
  this command asks for the key without showing it:

  ```bash
  security add-generic-password -s twitter-scrolling-gemini -a "$USER" -w
  ```

  `GEMINI_KEYCHAIN_ITEM` names another keychain item. The tools never print or store the key.

- **Interests.** `cp gestures/interests.example.txt gestures/interests.txt` and write what you care
  about. Without this file posts are read but not rated, and nothing is liked.

- **Mail (optional).** `cp gestures/mail.example.txt gestures/mail.txt` and put in a sender (a Gmail
  address) and a recipient. Sending needs an app password for the sender, created at Google and stored in
  the keychain; this command asks for it without showing it:

  ```bash
  security add-generic-password -s twitter-scrolling-mail -a "<sender address>" -w
  ```

  `MAIL_KEYCHAIN_ITEM` names another keychain item.

- **Camera.** macOS grants the camera per application. Tools started from a terminal that has the grant
  use the camera directly. If yours are started by a program without it (an editor, an assistant), start
  the camera service by hand in the Terminal app and leave it running:

  ```bash
  ./venv_so101/bin/python tools/camera_shot.py --serve
  ```

  The first time, macOS asks whether Terminal may use the camera. While the service runs, every other tool
  gets its photos from it; it listens on 127.0.0.1 only. `CAMERA_URL=off` makes a tool open the camera itself.

`gestures/` (your poses, maps, rig and interests) and `outputs/` (photos of your feed) are ignored by git.

## Set up your own arm and phone

`tools/setup.py` takes you from an installed repository to a rehearsal in the real app. It measures nothing
itself: it runs the tools that are here, one after the other, says in a sentence or two what each step is
for, checks the result against a pass mark, and stops with advice where a step does not pass. What has
passed is noted in `gestures/setup.json`; what belongs to your desk and your phone goes into
`gestures/rig.json`, where the other tools read it.

Two terminals stay open beside it: the test page for the phone (`tools/phone.py serve`) and, if needed, the
camera service (above).

| # | Step | What happens | Passes if |
|---|---|---|---|
| 1 | `software` | Python, LeRobot, ffmpeg, the Swift compiler | everything is there and the text recognition builds |
| 2 | `arm` | you unplug the follower's cable when asked; the servos are pinged | both ports are known, six servos answer on each, both arms are calibrated |
| 3 | `camera` | one photo, as the tools take theirs | a picture of at least 1280 x 720 arrives |
| 4 | `page` | you open the test page on the phone; it reports its size | the page is in front; the screen's size in points and millimetres is noted |
| 5 | `fix` | you tape the phone down, crosswise in front of the arm | you confirm it |
| 6 | `poses` | you show park, hover, start, end and photo with the leader (`swipe.py teach`) | the five poses are stored at P gain 16, hover and start at least 0.8 degrees apart |
| 7 | `rings` | you show nine places on the glass with the leader (`tap_map.py teach`) | nine places stored, the page reported at least seven |
| 8 | `upright` | the copy of the feed is photographed; the direction of its words says how the photo must be turned (`bench.py upright`) | the words run one way; `camera_rotate` is noted |
| 9 | `register` | photos of a dot pattern with each joint a little off (`bench.py register`) | at most 2.5 pixels are left over |
| 10 | `map` | the arm feels the glass all over the page, twice (`bench.py glass`, 15 minutes) | the map is complete, 90 % of its check taps are reported, at most 2 mm off on average |
| 11 | `tune` | variants of the tap, graded by the page; then 30 taps counted (`bench.py tune --apply`, `bench.py taps`) | 85 % reported, 70 % one short touch in place, at most 2 mm off, at most 0.3 s on the glass |
| 12 | `line` | the glass along the taught stroke, and before its start as far down as a touch may begin (`bench.py line --auto`) | felt at five places or more |
| 13 | `long` | the long swipe laid over that line, five times on the copy of the feed (`bench.py classic --auto-long --store-long`) | every swipe one touch, straight from the start, nothing opened, not too low, no wiping back, 250 points dragged |
| 14 | `act` | swipe, photo, Back, Show more, like on the copy of the feed (`bench.py loop --long`) | 12 of 12 swipes, at least two posts found worth a like, 60 % of the likes arrive, none taken back |
| 15 | `rehearsal` | you open the X app; five swipes without likes (`scroll.py --long --no-like`) | 5 of 5 swipes, the feed never lost |

```bash
./venv_so101/bin/python tools/setup.py --status      # what is done, with its numbers
./venv_so101/bin/python tools/setup.py --from map    # after the phone was moved: the map again, and what follows
./venv_so101/bin/python tools/setup.py --only tune   # one step alone
./venv_so101/bin/python tools/rig.py                 # what the tools read from gestures/rig.json right now
```

The pass marks stand in one place at the top of `tools/setup.py`, each with the number that was measured on
the rig these tools were built on.

**What has been tested, plainly.** The whole setup runs in the simulated tests (`tests/test_setup.py`):
fifteen steps on a simulated arm, phone and camera. It has **not yet run on hardware**, neither on a second
rig nor from beginning to end on the first: on that one, the tools it chains were used step by step, by
hand, over several days. Three of its pieces are new and have never touched a real arm: `bench.py upright`,
`bench.py line --auto` and `bench.py classic --auto-long --store-long`. The rig file is new as well; without
it the tools use exactly the values they had before. The bench stops rather than guess
(page not in front, a touch at the wrong time, a phone that moved, a warm servo), so a first run that goes
wrong should end in a parked arm and a message, but stay beside it.

**What is automatic, and what is not.** Automatic: ports, the size of the screen, how the photo is turned,
the map, the tap, the felt line, and a first long swipe. Not automatic: the long swipe on the first rig was
found by hand, with two refinements the setup does not derive (pressing on straight down instead of along
the slanted taught lowering, and moving the stroke sideways). If step 13 does not pass on your arm, that is
where a person is needed: see [The long swipe](#the-long-swipe). And where the X app puts its buttons on
your phone has to be checked by eye after the rehearsal: see
[What is still specific to my rig](#what-is-still-specific-to-my-rig).

The map belongs to the table, not to the phone: after the phone has been moved, measure again
(`setup.py --from map`, or `bench.py glass` alone, about 15 minutes).

## Run

```bash
./venv_so101/bin/python tools/live_page.py --open                       # terminal 1: reads the photos, shows the page
./venv_so101/bin/python tools/scroll.py --count 10 --long --no-like        # terminal 2: the arm
```

Without `--like` this is a rehearsal: the stylus only hovers over the hearts it would tap.
`--like --max-likes 3` likes for real; `--no-like` leaves the hearts out altogether. `--classic` drives the
taught swipe and sets the stylus down standing still; `--long` is its longer form (below), the one that
runs in the real app. Without either, and with a map from the bench, the swipe is laid onto the display
wherever the camera sees it. A tap on "Show more" that changed nothing is repeated once: a tap tuned to be
short is now and then not felt.

`live_page.py --replay` shows a finished run again without the robot. `--lang de` switches the page, the
digest and the model's reasons to German.

A run leaves a folder `outputs/swipe_test_<time>/` with the photos (`NNN.jpg`), what the model read in
each (`NNN.json`), the merged list (`tweets.json`), what the arm did (`actions.json`), the digest
(`digest.json`), the joint log (`log.npz`), a summary and an overview sheet of all photos.

### The long swipe

Set down standing still, the taught swipe drags the feed about 340 points, so most posts are photographed
twice. `--long` drives the same taught line in a longer form: the stylus flies in from below, clear of the
glass, lands while it is already moving, about 2 cm above the lower edge of the display, and lifts off at
the end without wiping back. Once it has landed it is pressed on straight down, not along the taught
lowering, which is slanted: pressed along that, the touch sets out sideways, and whatever scrolls sideways
under it (the app's side menu, a gallery of pictures) takes the swipe for itself. Pressed straight down,
the stroke begins straight: on the test page 9 of 9 such swipes were a single touch each, and the feed
moved 516 points instead of 340.

```bash
./venv_so101/bin/python tools/scroll.py --count 10 --long --no-like
```

A swipe that moved nothing (the lines of text stand where they stood) is driven once more, landing about
2 cm higher, away from whatever took the first one.

`--long` only works after the swipe has been measured on the bench, because where to press how hard along
the way is felt, not guessed. The setup does this in its steps 12 and 13:

```bash
./venv_so101/bin/python tools/bench.py line --auto                                  # feel for the glass along the taught stroke, and before its start
./venv_so101/bin/python tools/bench.py classic --auto-long --store-long --repeat 5  # lay the long swipe over it, keep it if it is clean
./venv_so101/bin/python tools/bench.py classic --long --repeat 10                   # the stored long swipe, counted
```

`line --auto` feels the taught stroke first. From where those places landed on the page, and from the outline
of the display in the map's photo, it works out how far before the taught start the swipe may set out: the
stylus has to stay 5 mm above the height from which a touch may begin (2 cm above the lower edge of the
display, `bottom_mm` in `gestures/rig.json`). Only between there and the taught start does it feel on.
`classic --auto-long` lays a press profile over what was felt, in the shape that worked on the first rig
(`swipe.long_profile`): fly in 0.22 of a lowering above the glass, come down through the surface within a
tenth of the stroke and on to 0.22 below it, ease to 0.18, run out to 0.16 at the end. `--store-long` keeps it
as the gesture's long swipe if every one of the swipes was a single touch, set out straight, opened nothing,
began no lower than a touch may, wiped back less than 6 points and dragged the feed at least 250.

By hand, when that does not pass:

```bash
./venv_so101/bin/python tools/bench.py line        # the places of your choice: --at 1 0.75 0.5 0.25 0 -0.1 ...
./venv_so101/bin/python tools/bench.py classic --profile -0.3:0.33,-0.24:0.33,-0.09:0.66,1:0.42 --lift-back 0.1
./venv_so101/bin/python tools/bench.py classic --profile ... --plumb ... --offset ... --store-long --repeat 5
```

`bench.py line` writes `gestures/<name>.line.json` with the press at which the page first felt the stylus
at each place of the stroke. `bench.py classic` drives the taught swipe on the copy of the feed and reports
where it lands, how far it drags, how the touch sets out, and whether the stylus wipes back before it
leaves the glass: `--profile` with a press for each place of the stroke (the numbers above are an example,
yours come from your own line), `--land-from-line PLACE` to have a profile worked out from what was felt,
`--plumb` with the joint motion that lowers the stylus straight down. `--long` reads the entry `"long"` of
the same file: `{"profile": [[place, press], ...], "lift_back": 0.1}`, and optionally `"plumb"` and
`"plumb_from"` (the straight-down lowering, and the press from which it is followed) and `"offset"` (joint
degrees that move the whole stroke sideways). `--store-long` writes that entry from the swipe just measured;
the one before it stays in the file under `"earlier"`.

If the bench says the swipes set out sideways: the taught lowering is slanted, and pressing on along it after
landing carries the tip sideways. On the first rig a `--plumb` lowering cured that (joint degrees per lowering
that go straight down, found by trying on the bench and watching "first 10 pt" in its report, pressed along
from `--plumb-from`, the height of the flight in). The setup does not derive it.

### Running it unattended

```bash
./venv_so101/bin/python tools/live_page.py --open                   # the reader, as for every run
./venv_so101/bin/python tools/wake.py --at 05:00 --until 07:00      # the shift: waits for the first time, scrolls until the second
./venv_so101/bin/python tools/wake.py --now --minutes 6 --block 8   # a rehearsal, now
```

A shift is a row of blocks. A block is one run of `scroll.py --long --feed-only`, 25 swipes long (`--block`).
Between two blocks the arm parks, lies down and has its motors off for a minute (`--pause`), and the servo
temperatures are read: from 50 degrees on the shift waits until every servo is below 44. `--feed-only` is the
run's own guard for when nobody watches: it swipes only on a photo that plainly shows the feed, which means a
row of buttons found on this computer, one long post filling the screen under the feed's "+" button, or the
reader calling the photo a feed. One screen without such proof passes, because a tall picture can fill a
screen; the second in a row ends the run, and the first screen of a run always needs proof.

The shift ends when its time is up, or earlier for one of three reasons:

- **Two blocks in a row without success**: they ended lost, crashed, or did not come to a single swipe. After
  the first such block one more is tried, with a single tap on Back at most. Nobody is there to look, so the
  arm does not go on tapping on a screen it does not know.
- **The stop file**: `touch outputs/STOP` (Ctrl+C on `wake.py` does the same). The stylus lifts, the arm parks
  and lies down, and the file is cleared away.
- **A run that had to be killed, and an arm that could not be laid down.** A run that does not answer Ctrl+C
  is killed, and its arm then stands somewhere with the motors on. The rescue lifts the stylus, parks, and
  lays the arm down where it lies when a run finds it: `lying_pose` in `gestures/rig.json` if you have put
  one there, else the pose in which the newest finished run found the arm. If neither is known it refuses
  rather than guess, and no further block is started: the arm stands, motors on, until somebody comes.

**Likes are off** unless you give `--like`, and then there are at most `--max-likes` per block and
`--likes-total` in the whole shift. **Sending the mail is not part of `wake.py`.** After every block the posts
of all blocks are merged into `outputs/shift_<time>/tweets.json`, with the photos counted through so that the
last screen of one block and the first of the next fall together; at the end `mail.py` writes `mail.json`
into that folder, and `mail.py outputs/shift_<time> --send` would send it. Stopped by hand, a shift writes no
mail. `--record` films every block through the gripper camera (`camera_record.py`, into
`outputs/camera_video/`; the camera service has to run for that).

Before a night: the phone unlocked with Auto-Lock "Never", on its charger, Do Not Disturb on, the X app in
front at the top of its timeline; the camera service and the reader running; the Mac kept awake (for example
`caffeinate -i` in front of the command).

The rehearsal in the real app, on the first rig: 15 of 15 swipes, "Show more" unfolded five times, and stopped
by the stop file the arm was parked 5.5 s later.

On 2 December 2026 the arm then ran unattended in the real app, from 05:00: 132 swipes in about an hour, 234
photos, 128 posts read, 59 long posts unfolded, no likes (likes were off), and the servos stayed at or below
41 °C. It ended early twice, each time by the rule of two blocks without success: once after a tap on Back
counted twice and opened the app's side menu, once after a "Show more" in the bottom 2 cm of the display was
tapped and the app switched to its Search tab. Both cases are fixed in this version, and so are the reader
misjudging a long post that fills the screen and the lift before the arm leaves the photo pose. The fixes for
the side menu and the bottom strip have not run on the arm yet; the lift and the long-post rule ran for seven
swipes. Later that morning the way home at the end of a run was given the lift as well; that last change has
not run on the arm yet. How often the lift before taps and swipes has run since is in
[Findings and limits](#findings-and-limits). The English version as a whole has not run on hardware.

### The morning mail

```bash
./venv_so101/bin/python tools/mail.py            # the newest run that was read: write the mail and print it
./venv_so101/bin/python tools/mail.py --send     # ... and send it
```

The model gets the merged posts with their interest and writes a subject and three or four sentences:
whether anything mattered, at most two posts worth a look, and how many posts were read, were ads, or had
nothing to do with the owner's interests. The text is kept as `mail.json` in the run's folder.

## The test bench

The real app gives no feedback: a photo shows that something happened, not what the glass felt. The page
served by `phone.py` does. It reports every touch with its place and time, every scroll step and what its
buttons did, and its feed scene is built like the X timeline: the same buttons in the same places, posts
that open on a tap, a side menu that takes a swipe which sets out sideways.

```bash
./venv_so101/bin/python tools/bench.py upright   # which way up is the photo? (notes camera_rotate)
./venv_so101/bin/python tools/bench.py register  # how does the photo move when a joint is a little off?
./venv_so101/bin/python tools/bench.py where     # where does the page lie in the photo now?
./venv_so101/bin/python tools/bench.py glass     # measure the tap map
./venv_so101/bin/python tools/bench.py taps      # are taps reported, where, as a tap or as a drag?
./venv_so101/bin/python tools/bench.py tune      # the tap tunes itself: the page grades variants, the better ones stay
./venv_so101/bin/python tools/bench.py swipes    # the swipe in variants: how far, does it coast, does it open a post?
./venv_so101/bin/python tools/bench.py line      # the glass along the taught swipe (for the long swipe)
./venv_so101/bin/python tools/bench.py classic   # the taught swipe on the copy of the feed
./venv_so101/bin/python tools/bench.py loop      # the whole act on the copy of the feed, with a tally
zsh tools/night.sh                               # these steps in a row, for a night with nobody there
```

**The tap tunes itself.** `bench.py tune` tries variants of the tap on the blank page: how deep, how fast
down, how long at the bottom, how fast up again. The page grades every tap (one touch? short? in its
place? how far off?), the better variants stay and are varied again, and at the end the best one is
compared tap by tap with the one the map had. `--apply` writes the winner into the map and keeps the old
map beside it. There is no human in this loop: it is the outer loop of what a learned tap would need, with
the page as the reward.

Nothing on the bench works blind. The page must be in front on the phone. A touch the page does not
confirm, a touch while the stylus should be in the air, a tap that lands far from where it was aimed, a
phone that is no longer where the first photo showed it: each stops the run, the stylus lifts and the
arm parks.

## What is still specific to my rig

Everything here was built on one desk: one SO-101, one stylus, one iPhone 16 Pro, the X app in English. The
setup moves what it can into `gestures/rig.json` (`gestures/rig.example.json` shows the file for that
phone). What it cannot:

- **Where the X app puts its buttons.** `look.py` finds the row of buttons under a post, and the heart in it,
  by where they sit on an iPhone 16 Pro at standard text size, as shares of the display (`x_app` in the rig
  file: `row_first`, `row_pitch`, `heart_aim`, `back_arrow`, ...). On another phone, or with larger text,
  check them after the rehearsal: `look.py outputs/<run>/000.jpg --mark marked.jpg` draws what it finds. If
  rows or hearts are missing, measure in a screenshot of the feed where the reply button begins and how far
  the buttons are apart, divide by the display's width, and enter the shares. No tool does that yet.
- **The signs added after the first unattended run** are constants in the code, not in the rig file, measured
  on the same phone: `COMPOSE_AT`, `COMPOSE_WIDE`, `TEXT_COLUMN`, `TEXT_MARGIN`, `LONG_TEXT` and `SIDE_CLOSE`
  in `look.py` (the feed's "+" button, the text column of a post, the spot beside the side menu) and
  `LOWEST_TAP` in `scroll.py` (the bottom strip that is never tapped).
- **The copy of the feed on the test page** is laid out in points for a display 402 points wide. On another
  width the page still does everything the map, the tap and the swipe need (it reports touches), but its
  feed scene no longer has its buttons where `x_app` says, so step 14 of the setup (`act`) will most likely
  fail there until either the page is scaled or the shares are set for the copy. The steps before it do not
  depend on that.
- **The app's language.** "Show more" is found by its words, and so is an opened post ("Post", "Post your
  reply", "Most relevant"). The X app has to be set to English.
- **The lower edge.** `bottom_mm` (20) is how close to the lower edge of the display a touch may begin
  before the system takes the stroke for its home gesture. Measured on an iPhone without a home button;
  another phone may want more.
- **The long swipe.** What the setup derives presses along the taught lowering. The first rig needed two
  things more, found by hand: a straight-down lowering (`plumb`) and a sideways shift of the stroke
  (`offset`) to keep clear of a button of the app.
- **The arm.** P gain 16 and STS3215 servos: the dead bands, the lag and the sag in the findings below are
  those of this arm, and the shape of the tap and of the long swipe answers them.
- **The stylus.** A capacitive stylus tied to the fixed jaw. Whether a phone sees a stylus at all, and how
  firmly it has to press, depends on the stylus and on how it is earthed.
- **The Mac.** Camera through ffmpeg with AVFoundation, text recognition through Vision, keys in the
  keychain. Nothing here was written for another system.
- **The messages** speak of "the iPhone" throughout.

## Safety

- **Likes are real and public.** Rehearsal is the default. Real likes need `--like` and stop after
  `--max-likes`. A heart that is already pink is never tapped (a second tap takes the like back), ads are
  never liked, and `outputs/liked.json` remembers what earlier runs liked.
- **Never touch the lowest 2 cm of the display.** A stroke that begins there is the system's home gesture:
  it closes the app, and the arm then swipes on whatever comes up. Teach hover and start well above that;
  the setup and `bench.py line --auto` keep the long swipe 5 mm above the limit.
- **The phone stays where it was measured.** Tape it down on all sides. A stylus that presses and moves
  drags a loose phone along, and a map of the glass is a map of the table.
- **The bench never touches a real account.** It only taps the page served from your own computer.
- **Other people's posts.** The photos go to Google's Gemini API (sent with `store: false`). Run folders
  contain photos and texts of your feed: think before you publish them.
- **Mail.** It goes out from your own Gmail account, only with `--send`. The app password stays in the
  keychain; the tools never print or store it.
- **The arm.** Keep fingers away from the stylus while it runs. Ctrl+C lifts the stylus, parks the arm
  and returns it to where it started.

## Findings and limits

Measured on the arm on 1 December 2026, on the test page unless stated otherwise:

- **Light contact flickers.** The phone sees the stylus, loses it and sees it again, and each time is a
  tap to it. A swipe that presses less than 0.15 of the taught lowering beyond first contact opens posts
  and flings the feed; at 0.3 it drags 200 ± 1 points and nothing else happens.
- **The taught lowering is slanted** (about 45 degrees). A tap along it skates 20 to 40 points while it
  presses, which is a drag to the phone. Driven straight down from a standstill it stays within 10
  points: 24 of 24 taps reported, 1.2 mm beside the target on average.
- **The servos answer small commands late or not at all**: dead bands of two to three degrees and about
  0.2 s of lag at P gain 16. Whatever a tap does, the glass has to be felt the same way first. That is
  why the map is measured and not computed.
- **The whole act on the copy of the feed** (12 swipes): 12 of 12 swipes scrolled, no post opened by a
  swipe, 5 of 7 likes arrived, "Show more" 3 of 3, Back 2 of 2. About every third tap is seen as two
  touches.
- **Tuned by the page's grades, the tap got clean**: in the direct comparison on the test page 10 of 12
  taps were clean (one touch, short, in place) against 0 of 12 before, and a tap lasts 0.10 s instead of
  0.21 s. The price: about one tap in ten is not felt at all.
- **A map has to be measured again after the phone was moved.** With the map of the old place, taps lasted
  0.5 to 1.0 s and landed 3.1 mm off; measured again, 0.22 s and 1.4 mm.
- **The long form of the taught swipe** lands moving and low on the display and is pressed on straight
  down, so the stroke begins straight: 9 of 9 on the test page with a single touch each, 516 points per
  swipe instead of 340.
- **In the real X app** scrolling with the long swipe, reading, the digest and "Show more" ran cleanly in
  one run by the owner (10 of 10 swipes). The swipe laid over the map skates sideways as it lands, and the
  app takes that for a swipe to its side menu. The app wants a tap that is short and on the spot; a touch
  that lasts too long is a long press to it.
- **Likes in the real app** worked in the owner's runs of that evening once the tap was tuned (for example
  3 likes in a run of 10 swipes). Setting out for a like, the stylus now and then grazed the glass: in the
  photo pose it stands close over the display, and the shoulder trailed its command by up to 10 degrees as
  the arm set out sideways. A lift on the spot before the arm leaves the photo pose was written on
  1 December, but it did not run on the real arm until the fix of 2 December (0 of 294 departures). State on
  2 December 2026, 08:45: the lift before taps and swipes has run for 20 departures on the real arm, a test
  run of 10 swipes by the owner included. Measured on the first seven swipes after the fix: after 2 degrees of
  sideways travel the arm stands 0.49 of the lowering higher than at rest, before the fix 0.04. The way home
  at the end of a run was the one departure left without the lift; it rises first now too, and that last
  change has not run on the arm yet.
- **The phone has to lie where it was measured.** Throwing it anywhere on the table is not there yet.
- **Reading costs** about 8 s and 1.4 US cents per photo with `gemini-4-hydrogen`.
- **Night Shift** tints the display and the display outline is then not found. Turn it off, and set
  Auto-Lock to "Never".

## Simulation tests

```bash
./venv_so101/bin/python tests/run.py              # all of them, about nine minutes
./venv_so101/bin/python tests/run.py setup        # only the guided setup, about a minute
```

The tools run against a simulated arm (toy geometry, hangs below its command), a phone that reports touches
through the real page server, a camera whose picture moves with the arm, and a feed that scrolls, opens
posts and turns hearts pink. Every post in the tests is invented. The text recognition is the real one, so
the tests need macOS. They say what the code does, not what an arm does: the findings above come from the
arm.

## Roadmap

- The setup on a second rig, from beginning to end
- The X app's layout measured from a screenshot instead of entered by hand; the copy of the feed scaled to
  the phone's width
- The straight-down lowering of the long swipe derived on the bench instead of found by hand
- A whole night with `wake.py`, and the mail sent at its end
- The phone anywhere in the camera's view
- Tuning in a closed loop: the test page grades every tap and swipe, so the arm could improve its own
  motions over thousands of tries without anybody watching

## License

MIT: see [LICENSE](LICENSE). Use it, change it, build on it; keep the copyright notice.

## Notes on names

The messages of the tools are English. The live page and the model's reasons can be German
(`--lang de`). One value in the data keeps its original name: a like that was only rehearsed is stored
as `"probe"` (in `actions.json` and `tweets.json`).
