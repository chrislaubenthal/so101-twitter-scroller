#!/usr/bin/env python3
"""The night shift: at a set time the arm wakes, scrolls the feed until another set time, and leaves the morning mail.

  ./venv_so101/bin/python tools/wake.py --at 05:00 --until 07:00          # the real thing: nobody watches
  ./venv_so101/bin/python tools/wake.py --now --minutes 6 --block 8      # a rehearsal, now

The shift is a row of blocks. A block is one ordinary run of scroll.py (the long swipe, "Show more", no likes
unless --like), so everything a run knows applies. Between two blocks the arm lies down with its motors off,
the servo temperatures are read, and the shift decides whether to go on:

  - A servo at REST_AT degrees or more: wait until all are below COOL again.
  - A block that ended lost (the screen was no feed, and Back did not help), or that did not come to a single
    swipe, or that crashed: one more block is tried, with a single tap on Back at most. Two such blocks in a
    row end the shift. Nobody is there to look, so it does not go on tapping on a screen it does not know.
  - The file outputs/STOP ends the shift at once: the stylus lifts, the arm parks and lies down.

scroll.py runs with --feed-only: it swipes only on a photo that plainly shows the feed.

The posts come from the reader that runs alongside (live_page.py or read_feed.py --watch); what it has not read
when a block ends is read then. After every block the posts of all blocks are merged into SHIFT/tweets.json,
at the end mail.py writes SHIFT/mail.json from them. Sending is not done here.

With --record the gripper camera is recorded as a video during every block (camera_record.py).

A run that does not answer Ctrl+C is killed, and its arm then stands somewhere with the motors on. The rescue
lifts the stylus, parks and lays the arm down where it lies when a run finds it: "lying_pose" in
gestures/rig.json if the file names one, else the pose in which the newest finished run found the arm (the
first measured row of its log.npz). If neither is there, the rescue refuses rather than guess, and the shift ends.
"""
import argparse
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_feed  # noqa: E402
import rig  # noqa: E402

ROOT = read_feed.ROOT
TOOLS = Path(__file__).resolve().parent
STOP_NAME = "STOP"    # this file in outputs/ ends the shift
SWIPE_S = 22.0        # one swipe with its photos, "Show more" and the wait for the reading takes about this long (measured: 19 to 23 s)
BLOCK_SPARE_S = 60.0  # a block also parks, lies down and gets up again
REST_AT = 50          # degrees Celsius: at this temperature the shift waits (the bench stops at 58, the servos switch off at 70)
COOL = 44             # ... until every servo is below this again
COOL_MAX_S = 1200.0   # but not longer than this


def out_dir() -> Path:
    return read_feed.OUT_DIR


def stop_file() -> Path:
    return out_dir() / STOP_NAME


def say(night: Path, text: str) -> None:
    line = f"{datetime.now():%H:%M:%S}  {text}"
    print(line, flush=True)
    with open(night / "log.txt", "a") as f:
        f.write(line + "\n")


def clock(text: str) -> datetime:
    """The next time the clock shows HH:MM."""
    now = datetime.now()
    h, m = (int(x) for x in text.split(":"))
    at = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def temperatures() -> dict:
    """Degrees Celsius of every servo. Only reads, and only while no run holds the arm; {} if the bus does not answer."""
    try:
        import scservo_sdk as scs
        import swipe

        port = scs.PortHandler(swipe.FOLLOWER_PORT)
        if not port.openPort():
            return {}
        try:
            port.setBaudRate(1_000_000)
            handler, out = scs.PacketHandler(0), {}
            for servo, name in enumerate(swipe.JOINTS, 1):
                value, result, _ = handler.read1ByteTxRx(port, servo, 63)
                if result == scs.COMM_SUCCESS:
                    out[name] = int(value)
            return out
        finally:
            port.closePort()
    except Exception:  # a failed status read is no reason to end a shift
        return {}


def stopped() -> bool:
    return stop_file().exists()


def wait(seconds: float, until: float | None = None) -> None:
    """Sleep in short steps, so that the stop file and the end of the shift are noticed."""
    end = time.time() + seconds
    while time.time() < end and not stopped() and (until is None or time.time() < until):
        time.sleep(min(1.0, max(0.0, end - time.time())))


def end_child(proc: subprocess.Popen, night: Path, what: str) -> bool:
    """Ctrl+C for a child (scroll.py then lifts the stylus and parks); harder means only if it does not listen.
    Returns False if it had to be killed."""
    if proc.poll() is not None:
        return True
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=45)
        return True
    except subprocess.TimeoutExpired:
        say(night, f"{what} does not answer Ctrl+C and is ended.")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    return False


def lying_pose() -> tuple[list | None, str]:
    """The pose in which the arm lies when a run finds it, motors off: (six joint angles, where they come from), or
    (None, why it is not known).

    Every run begins by reading where the arm is, and its log begins there. So without a "lying_pose" in
    gestures/rig.json, the first measured row of the newest finished run's log.npz is taken. It is never guessed:
    this is where a rescue lets go of the arm.
    """
    import numpy as np

    stored = rig.stored().get("lying_pose")
    if isinstance(stored, list) and len(stored) == 6 and all(isinstance(v, (int, float)) for v in stored):
        return [float(v) for v in stored], f"lying_pose in {rig.path().name}"
    for folder in reversed(read_feed.runs()):
        path = folder / "log.npz"
        if not path.exists():
            continue
        try:
            with np.load(path) as log:
                first = np.asarray(log["data"], dtype=float)[0]
            pose = [round(float(v), 1) for v in first[9:15]]      # t, swipe, tag, six commanded, six measured
        except Exception:   # a log that cannot be read says nothing
            continue
        if len(pose) == 6 and all(np.isfinite(pose)):
            return pose, f"where the run {folder.name} found the arm"
    return None, f"no finished run has left a log (outputs/swipe_test_*/log.npz), and {rig.path().name} names no lying_pose"


def rescue(night: Path) -> bool:
    """A run had to be killed: its arm stands somewhere with the motors on. Lift the stylus, park, lie down, let go:
    the way every run ends, only that this one starts wherever the arm stands. False if it was not done."""
    lying, source = lying_pose()
    if lying is None:
        say(night, f"No rescue: it is not known in which pose this arm lies down ({source}), and it is not guessed. "
                   "The arm stands where the run left it, WITH ITS MOTORS ON: bring it down by hand and switch it off.")
        return False
    code = (
        "import sys, argparse\n"
        f"sys.path.insert(0, {str(TOOLS)!r})\n"
        "import numpy as np, swipe, tap_map\n"
        "g = swipe.load_gesture('swipe'); P = tap_map.paths(g)\n"
        "s = tap_map.Session(g, P, argparse.Namespace(yes=True, name='swipe', approach_s=0.7))\n"
        "with s as arm:\n"
        f"    lying = np.array({lying!r}, dtype=float)[:len(arm.q)]\n"
        "    if float(np.abs(arm.q - lying).max()) > 5.0:   # it stands somewhere: the stylus may be on the glass\n"
        "        arm.move(arm.q - P['down'], 0.6, interruptible=False)\n"
        "    s.reached_park = True\n"
        "    arm.home = lying\n"
    )
    say(night, f"Rescue: lifting the stylus, parking, lying down ({source}), motors off.")
    try:
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        say(night, "The rescue failed: no answer within 90 s.")
        return False
    say(night, "The rescue is done." if done.returncode == 0 else f"The rescue failed: {done.stderr.strip()[-300:]}")
    return done.returncode == 0


def run_block(night: Path, index: int, count: int, args, back_tries: int, likes_left: int) -> dict:
    """One run of scroll.py. Returns what became of it."""
    log = night / f"block_{index:02d}.log"
    command = [sys.executable, "-u", str(TOOLS / "scroll.py"), "--count", str(count), "--long", "--feed-only", "--yes",
               "--back-tries", str(back_tries)]
    command += ["--like", "--max-likes", str(min(args.max_likes, likes_left))] if args.like and likes_left > 0 else ["--no-like"]
    before = {p.name for p in read_feed.runs()}
    recorder, video = None, None
    if args.record:
        video = out_dir() / "camera_video" / night.name / f"block_{index:02d}_{datetime.now():%H%M%S}"
        video.parent.mkdir(parents=True, exist_ok=True)
        recorder = subprocess.Popen(["nice", "-n", "10", sys.executable, "-u", str(TOOLS / "camera_record.py"), str(video), "--crf", "24"],
                                    cwd=ROOT, stdout=open(night / f"block_{index:02d}_video.log", "w"), stderr=subprocess.STDOUT)
    started, clean, rescued = time.time(), True, None
    with open(log, "w") as out:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        limit = started + count * 60.0 + 240.0   # far more than a block ever takes
        while proc.poll() is None:
            if stopped() or time.time() > limit or time.time() > args.hard_end:
                why = "the stop file is there" if stopped() else "the time is up"
                say(night, f"Block {index}: {why}, the run is stopped (the stylus lifts, the arm parks).")
                clean = end_child(proc, night, f"Block {index}")
                break
            time.sleep(0.5)
    if recorder is not None:
        end_child(recorder, night, "The recording")
    if not clean:
        rescued = rescue(night)
    new = sorted(p for p in read_feed.runs() if p.name not in before)
    folder = new[-1] if new else None
    summary = {}
    if folder is not None and (folder / "summary.json").exists():
        try:
            summary = json.loads((folder / "summary.json").read_text())
        except ValueError:
            pass
    return {"index": index, "folder": folder.name if folder else None, "asked": count, "swipes": summary.get("swipes_done", 0),
            "lost": bool(summary.get("lost")), "crashed": not summary, "exit": proc.returncode, "likes": summary.get("likes", 0),
            "expanded": summary.get("expanded", 0), "returns": len(summary.get("returns", [])),
            "photos": len(read_feed.photos_of(folder)) if folder else 0, "seconds": round(time.time() - started),
            "started": datetime.fromtimestamp(started).isoformat(timespec="seconds"), "rescued": rescued,
            "video": read_feed.rel(video.with_suffix(".mkv")) if video else None}


def finish_reading(night: Path, folder: Path) -> None:
    """Every photo of a block should have its reading. The reader alongside usually has them all; what is missing
    after a short wait is read here (stored answers are kept)."""
    photos = read_feed.photos_of(folder)
    end = time.time() + 25.0
    while time.time() < end and any(not p.with_suffix(".json").exists() for p in photos):
        time.sleep(1.0)
    missing = [p.name for p in photos if not p.with_suffix(".json").exists()]
    if not missing:
        return
    say(night, f"{len(missing)} photos of {folder.name} have not been read yet: reading them now.")
    try:
        done = subprocess.run([sys.executable, str(TOOLS / "read_feed.py"), str(folder)], cwd=ROOT, capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            say(night, f"Reading failed: {(done.stderr or done.stdout).strip()[-200:]}")
    except subprocess.TimeoutExpired:
        say(night, "Reading was not finished (10 minutes).")


def merge_shift(night: Path, blocks: list[dict]) -> list[dict]:
    """The posts of all blocks as one list, in feed order: SHIFT/tweets.json. The photos are counted through, so the
    last screen of one block and the first of the next (the same posts) fall together like two photos of one run."""
    readings, likes, offset = [], [], 0
    for block in blocks:
        if not block.get("folder"):
            continue
        folder = out_dir() / block["folder"]
        photos = read_feed.photos_of(folder)
        for photo in photos:
            try:
                reading = json.loads(photo.with_suffix(".json").read_text())
            except (OSError, ValueError):
                continue
            readings.append({**reading, "number": offset + int(photo.stem)})
        for like in read_feed.load_actions(folder).get("likes", []):
            if isinstance(like.get("photo"), int):
                likes.append({**like, "photo": offset + like["photo"]})
        offset += len(photos)
    posts = read_feed.merge(readings, {"likes": likes}) if readings else []
    read_feed.write_json(night / "tweets.json", {
        "run": night.name, "updated": datetime.now().isoformat(timespec="seconds"), "photos_read": len(readings),
        "photos": offset, "posts": posts, "blocks": [b["folder"] for b in blocks if b.get("folder")],
        "tokens_in": sum(r.get("tokens_in", 0) for r in readings), "tokens_out": sum(r.get("tokens_out", 0) for r in readings),
    })
    return posts


def write_mail(night: Path, lang: str) -> None:
    import mail

    try:
        letter = mail.write(night, read_feed.api_key(), lang=lang)
    except (read_feed.ModelError, SystemExit) as e:
        say(night, f"The mail was not written: {e}")
        return
    say(night, f"The mail is written ({night.name}/mail.json). Subject: {letter['subject']}")
    print("\n" + letter["body"] + "\n", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--at", default=None, metavar="HH:MM", help="Begin at this time (the next time the clock shows it)")
    p.add_argument("--now", action="store_true", help="Begin at once")
    p.add_argument("--until", default=None, metavar="HH:MM", help="End at this time")
    p.add_argument("--minutes", type=float, default=None, help="Instead of --until: this many minutes from the beginning")
    p.add_argument("--block", type=int, default=25, help="Swipes per block (default 25, about 9 minutes)")
    p.add_argument("--pause", type=float, default=60.0, help="Rest between two blocks, motors off (s, default 60)")
    p.add_argument("--like", action="store_true", help="Like for real (real and public). Without this: no likes")
    p.add_argument("--max-likes", type=int, default=2, help="With --like: at most this many likes per block (default 2)")
    p.add_argument("--likes-total", type=int, default=10, help="With --like: at most this many likes in the whole shift (default 10)")
    p.add_argument("--record", action="store_true", help="Record the gripper camera as a video during every block")
    p.add_argument("--no-mail", action="store_true", help="Do not have the mail written at the end")
    p.add_argument("--lang", default="en", choices=sorted(read_feed.LANGUAGES), help="Language of the mail (default en)")
    args = p.parse_args()
    if not (args.now or args.at) or not (args.until or args.minutes):
        raise SystemExit("Give a beginning (--at HH:MM or --now) and an end (--until HH:MM or --minutes N).")
    start = datetime.now() if args.now else clock(args.at)
    end = start + timedelta(minutes=args.minutes) if args.minutes else clock(args.until)
    if end <= start:
        end += timedelta(days=1)
    args.hard_end = end.timestamp() + 90.0   # a block still running then is stopped
    night = out_dir() / f"shift_{start:%Y%m%d_%H%M}"
    night.mkdir(parents=True, exist_ok=True)
    if stopped():
        raise SystemExit(f"The stop file is still there ({read_feed.rel(stop_file())}): delete it first.")
    ended = {"by": ""}

    def on_signal(_sig, _frame):   # Ctrl+C or kill: treat it like the stop file
        ended["by"] = "signal"
        stop_file().touch()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    say(night, f"Shift from {start:%d.%m. %H:%M} to {end:%H:%M}, blocks of {args.block} swipes, "
               f"{'with likes (at most ' + str(args.likes_total) + ')' if args.like else 'without likes'}"
               f"{', with video' if args.record else ''}. To stop it: create the file {read_feed.rel(stop_file())}.")
    lying, source = lying_pose()
    say(night, f"If a run has to be killed, the arm is laid down at {lying} ({source})." if lying is not None else
               f"Note: if a run has to be killed, the arm cannot be laid down by itself ({source}). The shift would end there, motors on.")
    if start > datetime.now():
        say(night, f"Waiting until {start:%H:%M} ...")
        wait((start - datetime.now()).total_seconds())
    blocks, trouble, likes_left = [], 0, args.likes_total
    while not stopped():
        left = end.timestamp() - time.time()
        count = min(args.block, int((left - BLOCK_SPARE_S) / SWIPE_S))
        if count < 2:
            break
        temps = temperatures()
        if temps and max(temps.values()) >= REST_AT:
            say(night, f"The warmest servo is at {max(temps.values())} degrees: resting until all are below {COOL}.")
            t_end = time.time() + COOL_MAX_S
            while temps and max(temps.values()) >= COOL and time.time() < t_end and not stopped():
                wait(60.0, end.timestamp())
                temps = temperatures()
            continue
        index = len(blocks) + 1
        say(night, f"Block {index}: {count} swipes" + (f", servos at {min(temps.values())} to {max(temps.values())} degrees" if temps else "")
            + (" (after a block without success: one tap on Back at most)" if trouble else "") + " ...")
        block = run_block(night, index, count, args, 1 if trouble else 3, likes_left)
        block["temps_before"] = temps
        blocks.append(block)
        likes_left -= int(block.get("likes") or 0)
        folder = out_dir() / block["folder"] if block["folder"] else None
        if folder is not None:
            finish_reading(night, folder)
        posts = merge_shift(night, blocks)
        read_feed.write_json(night / "blocks.json", {"start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
                                                     "blocks": blocks})
        say(night, f"Block {index} done: {block['swipes']} of {count} swipes in {block['seconds']} s, {block['photos']} photos, "
                   f"«Show more» {block['expanded']} times, back to the feed {block['returns']} times"
                   + (f", {block['likes']} likes" if block["likes"] else "")
                   + (", ENDED LOST" if block["lost"] else "") + (", CRASHED" if block["crashed"] else "")
                   + f". {len(posts)} posts so far.")
        if block["rescued"] is False:
            ended["by"] = "a run had to be killed and the arm could not be laid down"
            say(night, "A run had to be killed and the arm could not be laid down: the shift ends here.")
            break
        bad = block["lost"] or block["crashed"] or block["swipes"] == 0
        trouble = trouble + 1 if bad else 0
        if trouble >= 2:
            ended["by"] = "two blocks in a row without success"
            say(night, "Two blocks in a row without success: the shift ends here, the arm stays down.")
            break
        wait(args.pause, end.timestamp() - BLOCK_SPARE_S)
    if stopped():
        ended["by"] = ended["by"] or "stop file"
        say(night, f"Stopped ({ended['by']}).")
        stop_file().unlink(missing_ok=True)
    posts = merge_shift(night, blocks)
    temps = temperatures()
    swipes = sum(b["swipes"] for b in blocks)
    data = json.loads((night / "tweets.json").read_text())
    price = read_feed.PRICE_PER_MTOK.get(read_feed.MODEL)
    usd = f", about {(data['tokens_in'] * price[0] + data['tokens_out'] * price[1]) / 1e6:.2f} USD for the reading" if price else ""
    say(night, f"The shift is over{' (' + ended['by'] + ')' if ended['by'] else ''}: {len(blocks)} blocks, {swipes} swipes, "
               f"{data['photos']} photos, {len(posts)} posts{usd}"
               + (f". Servos now at {min(temps.values())} to {max(temps.values())} degrees." if temps else "."))
    read_feed.write_json(night / "blocks.json", {"start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
                                                 "ended": ended["by"] or "time", "blocks": blocks})
    if posts and not args.no_mail and ended["by"] not in ("signal", "stop file"):
        write_mail(night, args.lang)


if __name__ == "__main__":
    main()
