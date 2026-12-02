"""Test of tools/wake.py without an arm: when a shift ends, what it merges, and where a rescue would lay the arm down.

    python -u test_wake.py <repo>/tools <tmpdir>

A block of a shift is one run of scroll.py, which test_scroll.py drives in the simulated world. Here run_block is
replaced by a stand-in that leaves behind what a run leaves (photos, their readings, a summary), and the clock is
one that can be put forward, so a two-hour shift takes no time. All posts are invented.
"""

import json
import os
import signal
import sys
import time as real_time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
os.environ["SO101_RIG"] = str(TMP / "gestures" / "rig.json")     # never the rig of a real desk
sys.path.insert(0, str(TOOLS))
import read_feed  # noqa: E402
import rig  # noqa: E402
import wake  # noqa: E402

failed = 0


def check(cond, text):
    global failed
    print(("  ok   " if cond else "  FAIL ") + text, flush=True)
    failed += not cond


class Clock:
    """The time wake.py sees: the real one, plus whatever was slept."""

    def __init__(self):
        self.ahead = 0.0

    def time(self):
        return real_time.time() + self.ahead

    def sleep(self, seconds):
        self.ahead += max(0.0, seconds)


WHO = ["Ilka Brand", "Otis Meyer", "Runa Feld", "Hugo Lind", "Thea Voss", "Emil Kraft", "Nora Stein", "Paul Winter", "Greta Holm",
       "Jonas Berg", "Lotte Kern", "Anton Reif", "Mila Sturm", "Karl Faber", "Ines Wolf", "Tom Adler", "Vera Blum", "Felix Horn",
       "Selma Roth", "Bruno Haas", "Clara Engel", "Moritz Lang"]
SAID = ["The hinge on the garden gate finally gave up, so I made a new one from an old belt.",
        "Three hours on the ferry and not one gull tried to steal my sandwich. A record.",
        "Kettle descaled with lemon juice. The tea tastes of victory and a little of lemon.",
        "Found my grandfather's compass in a drawer. It still points at the fridge.",
        "The lantern festival was rained off, so we lit them in the stairwell instead.",
        "Dropped anchor in the wrong bay and discovered the better bakery by accident.",
        "My sourdough starter has a name now, which means I can never throw it away.",
        "Reading the manual after assembling the shelf: a short horror story.",
        "The tram driver waved at every dog along the route this morning.",
        "Typeset a whole menu in one font weight and nobody complained.",
        "Counted fourteen satellites before the clouds came in over the ridge.",
        "The bike shop fixed my brakes and refused to take money for the bell.",
        "Learned the word for umbrella in four languages and still got wet.",
        "A map of the old town drawn from memory turns out to be mostly cafes.",
        "The neighbour's cat has decided that my windowsill is the border post.",
        "Planted garlic in November and forgot where. Spring will tell.",
        "Replaced the bathroom tap washer myself and only flooded half the floor.",
        "The telescope arrived without its tripod, so tonight we look at the lamp post.",
        "Sharpened every kitchen knife in the house and now nobody dares to cook.",
        "The allotment committee has voted, narrowly, in favour of the scarecrow.",
        "Walked the whole coast path in borrowed boots. The boots are fine.",
        "Our choir learned a song in a language none of us can order coffee in."]


def handle(k):
    return WHO[k].lower().replace(" ", "")


def post(k):
    return {"author": WHO[k], "handle": handle(k), "age": f"{k + 1}h", "quoted_author": "", "quoted_text": "", "media": "none",
            "ad": False, "cut": "none", "interest": 0.9 if k % 4 == 0 else 0.1, "reason": "", "text": SAID[k]}


def screens(first, count):
    """`count` photos of a feed, each showing three posts, the next one beginning with the last post of the one before."""
    return [[post(first + 2 * n + i) for i in range(3)] for n in range(count)]


def leave_run(name, shown, likes=(), summary=None, found=None):
    """What a run of scroll.py leaves in outputs/: photos, a reading for each, its actions, a summary, a log."""
    folder = read_feed.OUT_DIR / f"swipe_test_{name}"
    folder.mkdir(parents=True)
    for n, posts in enumerate(shown):
        (folder / f"{n:03d}.jpg").write_bytes(b"jpg")
        (folder / f"{n:03d}.json").write_text(json.dumps({"photo": f"{n:03d}.jpg", "screen": "feed", "posts": posts, "tokens_in": 100, "tokens_out": 10}))
    (folder / "actions.json").write_text(json.dumps({"likes": [{"photo": ph, "index": i, "mode": "like"} for ph, i in likes], "expanded": [], "returns": []}))
    if summary is not None:
        (folder / "summary.json").write_text(json.dumps(summary))
    if found is not None:     # the log of a run: time, swipe, tag, six commanded angles, six measured ones
        rows = np.zeros((3, 15))
        rows[0, 3:9], rows[0, 9:15] = np.array(found) + 0.4, found
        rows[1:, 9:15] = np.array(found) + 5.0
        np.savez(folder / "log.npz", data=rows, columns=["t"])
    return folder


class Shift:
    """One call of wake.main() with stand-ins for the arm: `blocks` says what becomes of each block."""

    def __init__(self, name, argv, blocks=(), temps=()):
        read_feed.OUT_DIR = TMP / name / "outputs"
        read_feed.OUT_DIR.mkdir(parents=True)
        self.plan, self.temps, self.calls, self.mails, self.at = list(blocks), list(temps), [], [], 0
        clock = wake.time = Clock()

        def run_block(night, index, count, args, back_tries, likes_left):
            what = self.plan.pop(0) if self.plan else "good"
            self.calls.append({"index": index, "count": count, "back_tries": back_tries, "likes_left": likes_left, "what": what})
            started = clock.time()
            clock.sleep(count * 22.0)
            if what == "stop":
                wake.stop_file().touch()
            shown = screens(self.at, 3)
            self.at += 4                      # the next block begins with the last screen of this one
            good = what in ("good", "stop")
            likes = 2 if (good and args.like and likes_left >= 2) else 0
            folder = leave_run(f"{index:02d}", shown, likes=[(0, 0), (2, 2)][:likes],
                               summary=None if what == "crashed" else {"swipes_done": count if good else 0, "lost": what == "lost", "likes": likes,
                                                                        "expanded": 1, "returns": []})
            return {"index": index, "folder": folder.name, "asked": count, "swipes": count if good else 0, "lost": what == "lost",
                    "crashed": what in ("crashed", "killed"), "exit": 0, "likes": likes, "expanded": 1, "returns": 0, "photos": 3,
                    "seconds": round(clock.time() - started), "started": datetime.now().isoformat(timespec="seconds"),
                    "rescued": False if what == "killed" else None, "video": None}

        wake.run_block = run_block
        wake.temperatures = lambda: ({"elbow_flex": self.temps.pop(0)} if self.temps else {"elbow_flex": 35})
        wake.write_mail = lambda night, lang: self.mails.append((night.name, lang))
        handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        old, sys.argv = sys.argv, ["wake.py", *argv]
        try:
            wake.main()
        finally:
            sys.argv = old
            for s, h in handlers.items():
                signal.signal(s, h)
        self.night = sorted(read_feed.OUT_DIR.glob("shift_*"))[-1]
        self.log = (self.night / "log.txt").read_text()
        self.blocks = json.loads((self.night / "blocks.json").read_text())
        self.tweets = json.loads((self.night / "tweets.json").read_text())


# ----------------------------------------------------------------------------- the parts
print("=== names and times ===")
read_feed.OUT_DIR = TMP / "parts" / "outputs"
read_feed.OUT_DIR.mkdir(parents=True)
at = wake.clock(f"{(datetime.now().hour + 1) % 24:02d}:30")
check(0 < (at - datetime.now()).total_seconds() <= 24 * 3600 and at.minute == 30, "--at HH:MM is the next time the clock shows it")
check(wake.stop_file() == read_feed.OUT_DIR / "STOP" and not wake.stopped(), "the stop file is outputs/STOP, and it is not there")
wake.stop_file().touch()
check(wake.stopped(), "once it is there, the shift is stopped")
wake.stop_file().unlink()

print("\n=== where the arm lies down: never guessed ===")
night = TMP / "parts" / "night"
night.mkdir()
pose, why = wake.lying_pose()
check(pose is None and "log.npz" in why and "lying_pose" in why, f"no run has left a log and the rig file names nothing: not known ({why})")
called = []
real_run = wake.subprocess.run
wake.subprocess.run = lambda *a, **k: called.append(a) or SimpleNamespace(returncode=0, stderr="")
check(wake.rescue(night) is False and not called, "then a rescue refuses: no process is started, the arm is not moved")
said = (night / "log.txt").read_text()
check("No rescue" in said and "MOTORS ON" in said and "not guessed" in said, "and it says so plainly, with what a person has to do")
lying = [-20.0, -95.5, 90.0, 75.0, 50.0, 5.0]
leave_run("20260101_100000", screens(0, 1), found=lying)
leave_run("20260101_110000", screens(0, 1), found=[v + 1.0 for v in lying])
leave_run("20260101_120000", screens(0, 1))                       # a run that was killed leaves no log
pose, why = wake.lying_pose()
check(pose == [v + 1.0 for v in lying] and "swipe_test_20260101_110000" in why,
      f"the first measured row of the newest run that left a log: where that run found the arm ({why})")
check(wake.rescue(night) is True and len(called) == 1, "now a rescue goes ahead")
code = called[0][0][2]
check(str([v + 1.0 for v in lying]) in code and "arm.home = lying" in code and "reached_park = True" in code and "P['down']" in code,
      "it lifts the stylus, parks, and lets go of the arm in that pose")
rig.save({"lying_pose": lying})
pose, why = wake.lying_pose()
check(pose == lying and "rig.json" in why, "a lying_pose in the rig file goes before the logs")
rig.save({"lying_pose": [1, 2, 3]})
check(wake.lying_pose()[0] == [v + 1.0 for v in lying], "one that is not six numbers is not believed")
rig.path().unlink()
wake.subprocess.run = lambda *a, **k: SimpleNamespace(returncode=1, stderr="the port is busy")
check(wake.rescue(night) is False and "the port is busy" in (night / "log.txt").read_text(), "a rescue that fails says why, and counts as not done")
wake.subprocess.run = real_run

print("\n=== the posts of two blocks, as one list ===")
read_feed.OUT_DIR = TMP / "merge" / "outputs"
read_feed.OUT_DIR.mkdir(parents=True)
night = TMP / "merge" / "night"
night.mkdir()
a = leave_run("a", screens(0, 3), likes=[(1, 1)])                 # posts 0..6; liked: the middle post of its second photo (post 3)
b = leave_run("b", screens(4, 3), likes=[(2, 2)])                 # begins with the last screen of a (posts 4..6), goes on to 10; liked: post 10
posts = wake.merge_shift(night, [{"folder": a.name}, {"folder": None}, {"folder": b.name}])
handles = [p["handle"] for p in posts]
check(handles == [handle(k) for k in range(11)], f"every post once, in feed order, across the two runs ({len(handles)} posts)")
by = {p["handle"]: p for p in posts}
check(by[handle(4)]["photos"] == [1, 2, 3] and by[handle(6)]["photos"] == [2, 3, 4] and by[handle(10)]["photos"] == [5],
      f"the photos are counted through: the screen both runs show is one screen's worth of posts ({by[handle(4)]['photos']}, {by[handle(6)]['photos']})")
check([p["handle"] for p in posts if p["liked"] == "like"] == [handle(3), handle(10)], "a like of the second run lands on its post, though its photo numbers begin at 0 again")
tweets = json.loads((night / "tweets.json").read_text())
check(tweets["photos"] == 6 and tweets["photos_read"] == 6 and tweets["blocks"] == [a.name, b.name] and tweets["tokens_in"] == 600
      and len(tweets["posts"]) == 11, "tweets.json of the shift: six photos, both blocks named, the tokens added up")
check(wake.merge_shift(night, []) == [] and json.loads((night / "tweets.json").read_text())["posts"] == [], "a shift without a block has no posts, and says so in its file")

# ----------------------------------------------------------------------------- whole shifts
print("\n=== a shift that runs to its time ===")
s = Shift("good", ["--now", "--minutes", "30", "--block", "20", "--pause", "30"])
check([c["count"] for c in s.calls] == [20, 20, 20, 14] and all(c["back_tries"] == 3 for c in s.calls),
      f"30 minutes, blocks of 20 swipes with half a minute of rest: three whole blocks and a shorter one fit ({[c['count'] for c in s.calls]})")
check(s.blocks["ended"] == "time" and "The shift is over: 4 blocks, 74 swipes" in s.log, "it ends because the time is up, and says what it did")
check(len(s.tweets["posts"]) == 19 and s.tweets["photos"] == 12, f"the posts of all blocks are one list ({len(s.tweets['posts'])} posts from {s.tweets['photos']} photos)")
check(s.mails == [(s.night.name, "en")], "then the mail is written from that list (and not sent: wake.py has no way to send)")
check(s.night.name.startswith("shift_") and "without likes" in s.log and all(c["likes_left"] == 10 for c in s.calls), "without --like nothing is liked")
s = Shift("short", ["--now", "--minutes", "1.5"])
check(not s.calls and s.blocks["ended"] == "time" and not s.mails, "too little time for a block of two swipes: no block, no mail")
s = Shift("likes", ["--now", "--minutes", "30", "--block", "20", "--pause", "30", "--like", "--likes-total", "3"])
check([c["likes_left"] for c in s.calls] == [3, 1, 1, 1] and "with likes (at most 3)" in s.log, f"--like: the likes left are counted down over the blocks ({[c['likes_left'] for c in s.calls]})")

print("\n=== the three ways a shift ends early ===")
s = Shift("lost", ["--now", "--minutes", "60"], blocks=["good", "lost", "crashed", "good"])
check([c["what"] for c in s.calls] == ["good", "lost", "crashed"] and [c["back_tries"] for c in s.calls] == [3, 3, 1],
      "a block that ended lost: one more is tried, with a single tap on Back at most")
check(s.blocks["ended"] == "two blocks in a row without success" and "the arm stays down" in s.log, "two such blocks in a row end the shift")
check(s.mails == [(s.night.name, "en")], "what was read until then still becomes a mail")
s = Shift("recovered", ["--now", "--minutes", "30", "--block", "20", "--pause", "30"], blocks=["lost", "good", "lost"])
check([c["back_tries"] for c in s.calls] == [3, 1, 3, 1] and s.blocks["ended"] == "time", "a good block in between starts the count anew")
s = Shift("stop", ["--now", "--minutes", "60"], blocks=["good", "stop", "good"])
check(len(s.calls) == 2 and s.blocks["ended"] == "stop file" and "Stopped (stop file)" in s.log, "the stop file ends it after the block that was running")
check(not wake.stop_file().exists() and not s.mails and len(s.tweets["posts"]) > 0, "the file is cleared away; stopped by hand, the shift writes no mail, but keeps its posts")
s = Shift("killed", ["--now", "--minutes", "60"], blocks=["good", "killed", "good"])
check(len(s.calls) == 2 and "could not be laid down" in s.blocks["ended"] and "the shift ends here" in s.log,
      "a run that had to be killed and an arm that could not be laid down: no further block is started")

print("\n=== a warm servo ===")
s = Shift("warm", ["--now", "--minutes", "30", "--block", "20", "--pause", "30"], temps=[35, 52, 47, 43, 36])
check("52 degrees: resting until all are below 44" in s.log and s.blocks["blocks"][0]["temps_before"] == {"elbow_flex": 35},
      "at 50 degrees the shift rests until every servo is below 44")
check(len(s.calls) >= 2 and s.blocks["blocks"][1]["temps_before"] == {"elbow_flex": 36} and s.temps == [],
      "it reads the temperature every minute (47, then 43), and goes on once it is low enough")
check("if a run has to be killed, the arm cannot be laid down by itself" in s.log,
      "at its start the shift says where it would lay the arm down after a killed run, or, as here, that it could not")

print(f"\n{'ALL OK' if not failed else str(failed) + ' FAILED'}")
sys.exit(1 if failed else 0)
