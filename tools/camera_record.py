#!/usr/bin/env python3
"""Record what the gripper camera sees as a video, while a run is going on.

  ./venv_so101/bin/python tools/camera_record.py outputs/camera_video/try      # until Ctrl+C
  ./venv_so101/bin/python tools/camera_record.py outputs/camera_video/try --seconds 60

The frames come from the camera service (camera_shot.py --serve), which keeps handing the run its photos
as before: both simply ask for the next frame. Written are NAME.mkv (H.264, turned like the photos of a
run, so a pixel of the video is the same pixel as in NNN.jpg) and NAME.json with the wall-clock time of
every frame (time.time()), so that a video frame can be matched to a photo by the photo's file time and
to the run's log. The service delivers ten frames a second, and the video runs at the pace of the clock:
second 12.3 of the video is 12.3 s after "started" (a missed frame is stood in for by the one before).

Matroska and not MP4: a recording that is cut off (the process killed) still plays.
"""
import argparse
import json
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_shot  # noqa: E402

FPS = camera_shot.OUT_FPS   # the rate the service gets its frames at; the video is stamped with it
TURN = {0: "", 90: "transpose=1", 180: "transpose=1,transpose=1", 270: "transpose=2"}
ASKERS = 2                  # so many ask the service at once: one alone gets only every second frame


def map_rotation(name: str = "swipe") -> int:
    """The rotation the tap map was measured with: the photos of a run are turned by it."""
    try:
        return int(json.loads((camera_shot.ROOT / "gestures" / f"{name}.tapmap.json").read_text()).get("rotate", 0))
    except (OSError, ValueError):
        return 0


def record(base: Path, rotate: int, seconds: float, crf: int, askers: int = ASKERS) -> int:
    url = camera_shot.service_url()
    if url is None:
        raise SystemExit("The camera service is not running (camera_shot.py --serve). Without it there is no recording.")
    w, h = camera_shot.RemoteCamera(url).size
    base.parent.mkdir(parents=True, exist_ok=True)
    video, times_file = base.with_suffix(".mkv"), base.with_suffix(".json")
    command = [*camera_shot.FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", str(FPS), "-i", "-", "-an", *(["-vf", TURN[rotate]] if TURN[rotate] else []),
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "2", str(video)]
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    frames: queue.Queue = queue.Queue(maxsize=40)
    alive = {"n": askers}

    shift = [threading.Event() for _ in range(askers)]
    turn = [0] * askers

    def ask(k: int):
        """The service hands out 'the frame after the next', so one asker alone gets every second frame. A second one
        takes the frames in between: whenever it is handed a frame the first already had, it waits one frame's time."""
        cam, misses = camera_shot.RemoteCamera(url), 0
        while not stop.is_set():
            if shift[k].is_set():
                stop.wait(1.5 / FPS)   # into the middle between two frames: the next call then counts from the frame in between
                turn[k] += 1           # frames asked for before this wait say nothing about the new rhythm
                shift[k].clear()
            asked = turn[k]
            try:
                frame = cam.fresh(2.0)
            except camera_shot.CameraError:
                misses += 1
                if misses > 30:   # the service is gone for good
                    break
                stop.wait(0.5)
                continue
            misses = 0
            try:
                frames.put((time.time(), k, asked, frame), timeout=1.0)
            except queue.Full:
                pass
        alive["n"] -= 1

    for k in range(askers):
        threading.Thread(target=ask, args=(k,), daemon=True).start()
    times, recent, last, written, t0 = [], {}, None, 0, time.time()
    print(f"Recording: {video} ({w}x{h}, turned by {rotate} degrees). Ctrl+C ends it.", flush=True)
    try:
        while not stop.is_set() and alive["n"] > 0 and (not seconds or time.time() - t0 < seconds):
            try:
                t, k, asked, frame = frames.get(timeout=0.5)
            except queue.Empty:
                continue
            mark = hash(frame[::24, ::24].tobytes())
            if mark in recent:   # two askers were handed the same frame: the second asker steps aside by one frame
                first_k, first_asked = recent[mark]
                if first_k != k:
                    second_asked = asked if k else first_asked   # which request of asker 1 this was
                    if second_asked == turn[1]:
                        shift[1].set()
                continue
            recent[mark] = (k, asked)
            if len(recent) > 8:
                recent.pop(next(iter(recent)))
            if not times:
                t0 = t
            due = int(round((t - t0) * FPS))   # where this frame belongs if the video runs at the pace of the clock
            try:
                while last is not None and written < due:   # a frame was missed: the one before stands in for it
                    ffmpeg.stdin.write(last)
                    written += 1
                last = frame.tobytes()
                ffmpeg.stdin.write(last)
                written += 1
            except (BrokenPipeError, OSError):
                print("ffmpeg has ended the recording.", flush=True)
                break
            times.append(round(t, 3))
        if alive["n"] <= 0:
            print("The camera service delivers no more frames: the recording ends.", flush=True)
    finally:
        stop.set()
        try:
            ffmpeg.stdin.close()
        except OSError:
            pass
        try:
            ffmpeg.wait(timeout=30)
        except subprocess.TimeoutExpired:
            ffmpeg.kill()
        times_file.write_text(json.dumps({"video": video.name, "fps": FPS, "rotate": rotate, "size": [w, h], "started": t0,
                                          "frames_written": written, "frames_seen": len(times), "times": times}))
    span = times[-1] - times[0] if len(times) > 1 else 0.0
    print(f"{len(times)} different frames in {span:.0f} s ({len(times) / span:.1f} per second), {written} in the video."
          if span else f"{len(times)} frames.", flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", help="Where to write, without an ending (a .mkv and a .json are made)")
    p.add_argument("--rotate", type=int, default=None, choices=(0, 90, 180, 270),
                   help="Turn the picture clockwise (default: as the tap map was measured, that is, like the photos of a run)")
    p.add_argument("--seconds", type=float, default=0.0, help="Record for this long (default: until Ctrl+C)")
    p.add_argument("--crf", type=int, default=20, help="Picture quality of x264: smaller is better, and larger on the disk (default 20)")
    args = p.parse_args()
    rotate = map_rotation() if args.rotate is None else args.rotate
    sys.exit(record(Path(args.base), rotate, args.seconds, args.crf))


if __name__ == "__main__":
    main()
