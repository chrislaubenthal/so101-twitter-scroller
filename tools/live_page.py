"""A live page for the audience: what the robot sees, what it has read so far, and what the feed is about.

    python tools/live_page.py --open     # read the photos of the next run as they come in, and show the page
    python tools/live_page.py --replay   # show a finished run again, photo by photo: rehearsal without the robot
    python tools/live_page.py --no-read  # only show; the reading runs elsewhere (read_feed.py --watch)

The page is served at http://localhost:8766, to this computer only. It shows the newest run in
outputs/: the latest photo, the posts in the order they were read, a few counts, and a short
summary with topics that the model writes anew every few posts (digest.json beside the photos).

Reading and summarising send the photos and the post texts to Google's Gemini API, with the key
that read_feed.py uses. Everything the robot reads is shown as it is; nothing is filtered.
"""

import argparse
import collections
import json
import os
import re
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_feed  # noqa: E402

PAGE = Path(__file__).with_name("live_page.html")
PORT = 8766
MIN_POSTS = 3          # the first summary needs this many posts
BOX_PHOTOS = 4         # the display is located from the first few photos of a run
RUN_RE = re.compile(r"^swipe_test_\d{8}_\d{6}$")
PHOTO_RE = re.compile(r"^\d{3}\.jpg$")
WORDS = {"de": {"language": "German", "ads": "Werbung", "other": "Sonstiges"},
         "en": {"language": "English", "ads": "Ads", "other": "Other"}}

DIGEST_PROMPT = """Below are the posts a robot has read so far from a social media feed (X/Twitter), numbered in the order of
the feed. Your answer is shown live on a screen to an audience that is watching the robot.

Write in {language}.
- headline: at most 8 words: what this feed is about right now.
- summary: 2 sentences, at most 45 words in all. Be concrete: name the themes and one post that stands out.
  Do not address the reader, do not mention the robot, no filler.
- topics: 3 to 6 short topic names (1 to 3 words each) that together cover all posts. Ads go under one topic
  named "{ads}".
- labels: for every post, in order, the index of its topic in topics, starting at 0. Exactly one per post.
Use only what the posts say.

Posts:
{posts}"""
DIGEST_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "labels": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["headline", "summary", "topics", "labels"],
}


def load(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


# ----------------------------------------------------------------------------- what to show
def current_run():
    """The newest run that has photos or is being recorded right now."""
    for folder in reversed(read_feed.runs()):
        if read_feed.photos_of(folder) or read_feed.recording(folder):
            return folder
    return None


def started(folder: Path) -> float:
    return datetime.strptime(folder.name[-15:], "%Y%m%d_%H%M%S").timestamp()


class Live:
    """The newest run as it is on disk right now.

    A run that was already over when the page was started is not shown: the page starts empty and
    waits for the robot. A run in progress is picked up, and stays on screen once it is over.
    """

    mode = "live"

    def __init__(self):
        self.t0, self.shown = time.time(), None

    def now(self):
        folder = current_run()
        if folder is not None and folder != self.shown and started(folder) < self.t0 and not read_feed.recording(folder):
            folder = self.shown
        self.shown = folder
        if folder is None:
            return None, [], [], False, 0.0
        photos = read_feed.photos_of(folder)
        over = not read_feed.recording(folder)
        end = time.time() if not over else max((p.stat().st_mtime for p in photos), default=started(folder))
        return folder, photos, load(folder / "tweets.json", {}).get("posts", []), over, max(0.0, end - started(folder))


class Replay:
    """A finished run shown again: one more photo every `step` seconds, from what was read back then."""

    mode = "replay"

    def __init__(self, folder: Path, step: float, loop: bool):
        self.folder, self.step, self.loop = folder, step, loop
        self.photos = [p for p in read_feed.photos_of(folder) if p.with_suffix(".json").exists()]
        if not self.photos:
            raise SystemExit(f"{read_feed.rel(folder)} has no photos that were read. Read them first: tools/read_feed.py {read_feed.rel(folder)}")
        self.readings = [load(p.with_suffix(".json"), {"screen": "other", "posts": []}) for p in self.photos]
        self.merged: dict[int, list] = {}
        self.actions = read_feed.load_actions(folder)
        self.t0 = time.time()

    def now(self):
        k = int((time.time() - self.t0) / self.step) + 1
        if k > len(self.photos) + 3 and self.loop:  # a few steps of rest at the end, then from the top
            self.t0, k = time.time(), 1
        k = min(k, len(self.photos))
        if k not in self.merged:  # with the likes the arm had given by then
            done = {"likes": [a for a in self.actions.get("likes", []) if a.get("photo", 0) <= read_feed.photo_number(self.readings[k - 1], k - 1)]}
            self.merged[k] = read_feed.merge(self.readings[:k], done)
        elapsed = self.photos[k - 1].stat().st_mtime - started(self.folder)
        return self.folder, self.photos[:k], self.merged[k], k == len(self.photos), max(0.0, elapsed)


_boxes: dict[tuple, list | None] = {}


def display_box(photos: tuple):
    """Where the phone's display is in the photos of a run: [x0, y0, x1, y1], or None if it does not stand out.

    Taken from several photos at once, as the brightest value each spot ever had: text and pictures
    move from photo to photo, the lit display stays where it is.
    """
    if photos not in _boxes:
        import cv2
        import numpy as np

        _boxes[photos] = None
        stack = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in photos]
        stack = [cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for img in stack if img is not None]
        if stack and len({img.shape for img in stack}) == 1:
            lit = (np.max(stack, axis=0) > 170).astype(np.uint8)
            lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))      # the thin lines of the mat go
            lit = cv2.morphologyEx(lit, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))   # what is dark on the display closes up
            _, _, stats, _ = cv2.connectedComponentsWithStats(lit)
            for x, y, w, h, area in sorted(stats[1:].tolist(), key=lambda s: -s[4])[:1]:
                if 0.15 <= w * h / lit.size <= 0.85 and 1.5 <= h / w <= 2.8 and area >= 0.6 * w * h:  # an upright phone
                    _boxes[photos] = [4 * x, 4 * y, 4 * (x + w), 4 * (y + h)]
    return _boxes[photos]


def latest_digest(folder: Path, n_posts: int, lang: str):
    """The newest summary that was written from no more posts than are shown now."""
    fits = [e for e in load(folder / "digest.json", {}).get("history", []) if e.get("lang") == lang and e.get("posts", 0) <= n_posts]
    return max(fits, key=lambda e: e["posts"], default=None)


def state(view, args) -> dict:
    folder, photos, posts, over, elapsed = view.now()
    base = {"mode": view.mode, "lang": args.lang, "title": args.title}
    if folder is None:
        return {**base, "run": None}
    latest = photos[-1] if photos else None
    answer = load(latest.with_suffix(".json"), None) if latest else None
    read = sum(1 for p in photos if p.with_suffix(".json").exists())
    known = getattr(view, "photos", photos)  # a replay knows all its photos from the start
    return {
        **base,
        "run": folder.name,
        "over": over,
        "elapsed_s": round(elapsed),
        "photos": len(photos),
        "photos_read": read,
        "latest": None if latest is None else {
            "name": latest.name, "url": f"/photo/{folder.name}/{latest.name}",
            "feed": None if answer is None else answer.get("screen") != "other",
            "box": display_box(tuple(known[:BOX_PHOTOS])),
        },
        "posts": posts,
        "activity": None if over or view.mode != "live" else load(folder / "status.json", {}).get("text"),  # what scroll.py is doing
        "ads": sum(1 for p in posts if p.get("ad")),
        "digest": latest_digest(folder, len(posts), args.lang),
    }


# ----------------------------------------------------------------------------- the summary
def make_digest(posts: list[dict], key: str, args) -> dict:
    words = WORDS[args.lang]
    listing = []
    for n, p in enumerate(posts, 1):
        quoted = f" [quotes {p['quoted_author']}: {p['quoted_text'][:160]}]" if p.get("quoted_text") else ""
        listing.append(f"{n}. {p['author'] or p['handle']}{' (ad)' if p.get('ad') else ''}: {(p['text'] or '(no text)')[:320]}{quoted}")
    t0 = time.perf_counter()
    answer, usage = read_feed.call_model(
        [{"type": "text", "text": DIGEST_PROMPT.format(language=words["language"], ads=words["ads"], posts="\n".join(listing))}],
        DIGEST_SCHEMA, key, args.model, args.thinking)
    names = [str(t).strip() for t in answer.get("topics", []) if str(t).strip()]
    labels = [x for x in answer.get("labels", []) if isinstance(x, int)][:len(posts)]
    count = collections.Counter(names[i] if 0 <= i < len(names) else words["other"] for i in labels)
    count[words["other"]] += len(posts) - len(labels)  # posts the model gave no topic
    return {
        "posts": len(posts), "lang": args.lang,
        "headline": str(answer.get("headline", "")).strip(), "summary": str(answer.get("summary", "")).strip(),
        "topics": [{"name": name, "count": n} for name, n in count.most_common() if n > 0],
        "seconds": round(time.perf_counter() - t0, 1),
        "tokens_in": int(usage.get("total_input_tokens", 0)),
        "tokens_out": int(usage.get("total_output_tokens", 0)) + int(usage.get("total_thought_tokens", 0)),
    }


def digester(view, key: str, args) -> None:
    """Write a new summary whenever enough new posts have come in. One request at a time."""
    while True:
        time.sleep(1.0)
        try:
            folder, _, posts, over, _ = view.now()
            if folder is None or len(posts) < MIN_POSTS:
                continue
            latest = latest_digest(folder, len(posts), args.lang)
            behind = len(posts) - (latest["posts"] if latest else 0)
            if latest is not None and behind < args.digest_every and not (over and behind > 0):
                continue
            entry = make_digest(posts, key, args)
            history = load(folder / "digest.json", {}).get("history", [])
            read_feed.write_json(folder / "digest.json", {"history": history + [entry]})
            print(f"Digest after {entry['posts']} posts ({entry['seconds']:.0f} s): {entry['headline']}", flush=True)
        except read_feed.ModelError as e:
            print(f"Digest not received - {e}", flush=True)
            time.sleep(15)
        except Exception as e:  # the page must stay up whatever happens here
            print(f"Digest: {type(e).__name__}: {e}", flush=True)
            time.sleep(15)


def reader(args) -> None:
    """Read every run as it is recorded, one after the other."""
    watch = SimpleNamespace(model=args.model, resolution=args.resolution, thinking=args.thinking, rotate=args.rotate,
                            parallel=args.parallel, fresh=False, started=time.time(), folder=None,
                            interests=args.interests, lang=args.lang)
    while True:
        try:
            read_feed.watch(watch)
        except Exception as e:  # the page must stay up whatever happens here
            print(f"Reading interrupted ({type(e).__name__}: {e}), trying again.", flush=True)
            time.sleep(3)


# ----------------------------------------------------------------------------- the server
def handler(view, args):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, status: int, kind: str, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
                elif path == "/state":
                    self.send(200, "application/json", json.dumps(state(view, args), ensure_ascii=False).encode())
                elif path.startswith("/photo/"):
                    parts = path.split("/")  # only photos of runs: nothing else on this computer is served
                    if len(parts) == 4 and RUN_RE.match(parts[2]) and PHOTO_RE.match(parts[3]) \
                            and (read_feed.OUT_DIR / parts[2] / parts[3]).is_file():
                        self.send(200, "image/jpeg", (read_feed.OUT_DIR / parts[2] / parts[3]).read_bytes())
                    else:
                        self.send(404, "text/plain", b"not found")
                else:
                    self.send(404, "text/plain", b"not found")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay", nargs="?", const="", default=None, metavar="FOLDER",
                   help="Show a finished run that has been read once more (default: the newest)")
    p.add_argument("--step", type=float, default=4.0, help="Replay: seconds per photo (default 4)")
    p.add_argument("--loop", action="store_true", help="Replay: start over at the end")
    p.add_argument("--no-read", action="store_true", help="Only show: another program reads the photos (read_feed.py --watch)")
    p.add_argument("--no-digest", action="store_true", help="Do not have a digest written")
    p.add_argument("--digest-every", type=int, default=4, metavar="N", help="A new digest every N new posts (default 4)")
    p.add_argument("--lang", default="en", choices=sorted(WORDS), help="Language of the page and of the digest (default en)")
    p.add_argument("--title", default=None, help="Headline of the page")
    p.add_argument("--port", type=int, default=PORT, help=f"Port (default {PORT})")
    p.add_argument("--open", action="store_true", help="Open the page in the browser right away")
    p.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270), help="As in read_feed.py")
    p.add_argument("--model", default=read_feed.MODEL, help=f"Model (default {read_feed.MODEL})")
    p.add_argument("--resolution", default="high", choices=("low", "medium", "high", "ultra_high"), help="As in read_feed.py")
    p.add_argument("--thinking", default="low", choices=("low", "medium", "high", "xhigh"), help="As in read_feed.py")
    p.add_argument("--parallel", type=int, default=3, help="As in read_feed.py")
    p.add_argument("--interests", default=None, metavar="TEXT|FILE", help="As in read_feed.py: what the posts are rated by")
    args = p.parse_args()
    args.title = args.title or {"de": "Der Roboter liest Twitter", "en": "The robot reads Twitter"}[args.lang]

    if args.replay is not None:
        folder = Path(args.replay) if args.replay else next(
            (f for f in reversed(read_feed.runs()) if any(p.with_suffix(".json").exists() for p in read_feed.photos_of(f))), None)
        if folder is None or not folder.is_dir():
            raise SystemExit("No run that has been read was found to replay.")
        view = Replay(folder, args.step, args.loop)
        print(f"Replaying {read_feed.rel(folder)}: {len(view.photos)} photos, one every {args.step:g} s.")
    else:
        view = Live()

    need_key = not args.no_digest or (args.replay is None and not args.no_read)
    key = read_feed.api_key() if need_key else ""
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(view, args))
    except OSError as e:
        raise SystemExit(f"Port {args.port} is in use ({e.strerror}). Choose another one: --port {args.port + 1}") from None
    if args.replay is None and not args.no_read:
        threading.Thread(target=reader, args=(args,), daemon=True).start()
    if not args.no_digest:
        threading.Thread(target=digester, args=(view, key, args), daemon=True).start()
    url = f"http://localhost:{args.port}"
    print(f"Live page: {url}   (Ctrl+C to quit)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
        os._exit(0)  # do not wait for requests to the model that are still under way


if __name__ == "__main__":
    main()
