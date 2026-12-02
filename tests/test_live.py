"""Test of tools/live_page.py without the real API and without a browser.

    python -u test_live.py <repo>/tools <tmpdir>

A local server plays the Gemini API (photos by their brightness, summaries by counting the posts in
the prompt). A thread plays swipe.py and drops photos into a run folder. The page's server runs in
this process and is asked over HTTP what it would show.
"""

import base64
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(TOOLS))
import live_page  # noqa: E402
import read_feed  # noqa: E402

failed = 0


def check(cond, text):
    global failed
    print(("  ok   " if cond else "  FAIL ") + text, flush=True)
    failed += not cond


def post(author, handle, text, **kw):
    return {"author": author, "handle": handle, "age": "3h", "text": text, "quoted_author": "", "quoted_text": "",
            "media": "none", "ad": False, "cut": "none", **kw}


FEED = [
    post("Ada Lovelace", "ada", "The engine weaves algebraic patterns just as the loom weaves flowers and leaves."),
    post("Grace Hopper", "grace", "It is easier to ask forgiveness than it is to get permission, most of the time."),
    post("Blanket Co", "blanketco", "Not your average blanket. Heavy enough to stay put, light enough for summer.", ad=True, media="image"),
    post("Alan Turing", "alan", "We can only see a short distance ahead, but we can see plenty there that needs to be done."),
    post("Linus T", "linus", "Talk is cheap. Show me the code, then show me the tests, then we can talk about it."),
    post("Margaret H", "margaret", "There was no choice but to be pioneers: nobody had written such software before."),
    post("Shoe Shop", "shoeshop", "Winter boots, thirty percent off until Sunday. Free returns for a whole month.", ad=True),
]
VIEWS = [FEED[0:3], FEED[1:4], FEED[3:6], FEED[4:7]]      # four photos, overlapping


class Api(BaseHTTPRequestHandler):
    readings, digests, keys = [], [], set()

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Api.keys.add(self.headers.get("x-goog-api-key"))
        parts = body["input"]
        if len(parts) == 2:                       # a photo: which one, by its brightness
            picture = cv2.imdecode(np.frombuffer(base64.b64decode(parts[1]["data"]), np.uint8), cv2.IMREAD_COLOR)
            number = int(round((float(picture.mean()) - 10) / 20))
            Api.readings.append(number)
            answer = {"screen": "feed", "posts": VIEWS[number]}
        else:                                      # a summary: one topic for every third post, ads apart
            lines = re.findall(r"(?m)^\d+\. .*$", parts[0]["text"])
            Api.digests.append((len(lines), body["response_format"]["schema"]["required"], "German" in parts[0]["text"]))
            answer = {"headline": f"Stand {len(lines)}", "summary": "Zwei Sätze. Mehr nicht.", "topics": ["Technik", "Geschichte", "Werbung"],
                      "labels": [2 if "(ad)" in ln else i % 2 for i, ln in enumerate(lines)]}
        time.sleep(0.25)
        data = json.dumps({"status": "completed", "usage": {"total_input_tokens": 900, "total_output_tokens": 200, "total_thought_tokens": 50},
                           "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(answer)}]}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


api = ThreadingHTTPServer(("127.0.0.1", 0), Api)
threading.Thread(target=api.serve_forever, daemon=True).start()
shutil.rmtree(TMP, ignore_errors=True)
(TMP / "outputs").mkdir(parents=True)
read_feed.OUT_DIR = TMP / "outputs"
read_feed.API_URL = f"http://127.0.0.1:{api.server_address[1]}/v1beta/interactions"
os.environ["GEMINI_API_KEY"] = "test-key-123"

old = TMP / "outputs" / "swipe_test_20200101_000000"       # a run from long ago, finished and read
old.mkdir()
cv2.imwrite(str(old / "000.jpg"), np.full((64, 48, 3), 10, np.uint8))
(old / "000.json").write_text(json.dumps({"photo": "000.jpg", "screen": "feed", "posts": []}))
(old / "summary.json").write_text("{}")

args = SimpleNamespace(lang="de", title="Der Roboter liest Twitter", model="gemini-4-hydrogen", resolution="high", thinking="low",
                       rotate=0, parallel=3, digest_every=3, interests="")
view = live_page.Live()
page = ThreadingHTTPServer(("127.0.0.1", 0), live_page.handler(view, args))
threading.Thread(target=page.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{page.server_address[1]}"


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, "", e.read()


def state():
    return json.loads(get("/state")[2])


print("=== before the robot starts ===")
status, kind, body = get("/")
check(status == 200 and "text/html" in kind and b"<title>" in body and b"fetch(\"/state\"" in body, "the page itself is served")
s = state()
check(s["run"] is None and s["mode"] == "live" and s["title"] == args.title, f"an old finished run is not shown, the page waits: {s}")

print("\n=== a run is recorded while the page is up ===")
threading.Thread(target=live_page.reader, args=(args,), daemon=True).start()
threading.Thread(target=live_page.digester, args=(view, "test-key-123", args), daemon=True).start()
run = TMP / "outputs" / f"swipe_test_{time.strftime('%Y%m%d_%H%M%S')}"
seen = []


def record():
    time.sleep(1.0)
    run.mkdir()
    for k in range(len(VIEWS)):
        cv2.imwrite(str(run / f"{k:03d}.jpg"), np.full((64, 48, 3), 10 + 20 * k, np.uint8))
        time.sleep(1.2)
    (run / "summary.json").write_text("{}")


threading.Thread(target=record, daemon=True).start()
t_end = time.time() + 40
while time.time() < t_end:
    s = state()
    if s.get("run"):
        seen.append((s["photos"], len(s["posts"]), s["over"], (s["digest"] or {}).get("posts")))
        if s["over"] and len(s["posts"]) == len(FEED) and s["digest"] and s["digest"]["posts"] == len(FEED):
            break
    time.sleep(0.2)
s = state()
check(s["run"] == run.name and s["over"] and s["photos"] == 4 and s["photos_read"] == 4, f"follows the run to its end: {s['photos']} photos, {s['photos_read']} read")
check([p["handle"] for p in s["posts"]] == [p["handle"] for p in FEED], f"posts once each, in feed order: {[p['handle'] for p in s['posts']]}")
check(s["ads"] == 2, "ads counted")
counts = [n for _, n, _, _ in seen]
check(counts == sorted(counts) and len(set(counts)) >= 3, f"the list grows while the run goes on: {sorted(set(counts))}")
d = s["digest"]
check(d and d["posts"] == 7 and d["headline"] == "Stand 7" and d["lang"] == "de", f"summary written from all 7 posts: {d and d['headline']}")
check(d and {t["name"]: t["count"] for t in d["topics"]} == {"Geschichte": 3, "Technik": 2, "Werbung": 2} and d["topics"][0]["name"] == "Geschichte",
      f"topics counted from the model's labels, largest first: {d and d['topics']}")
asked = [n for n, _, _ in Api.digests]
check(asked == sorted(asked) and 2 <= len(asked) <= 4 and asked[-1] == 7 and all(g for _, _, g in Api.digests),
      f"a new summary every few posts, in German, the last one after the run: asked at {asked} posts")
check(sorted(Api.readings) == [0, 1, 2, 3], f"every photo read exactly once: {sorted(Api.readings)}")
history = json.loads((run / "digest.json").read_text())["history"]
check([e["posts"] for e in history] == asked, "every summary kept in digest.json")
status, kind, body = get(s["latest"]["url"])
check(status == 200 and kind == "image/jpeg" and body == (run / "003.jpg").read_bytes(), f"the latest photo is served: {s['latest']['url']}")
check(s["latest"]["feed"] is True and s["latest"]["box"] is None, "its state: shows a feed; no display found in a plain grey test picture")
check(Api.keys == {"test-key-123"} and "test-key-123" not in json.dumps(s) + (run / "digest.json").read_text(), "the key goes to the API only")

check(live_page.Live().now()[0] is None, "a page started after the run is over starts empty again")
resumed = live_page.Live()
resumed.t0 = time.time() + 60                                # as if the page had been started in the middle of this run
(run / "summary.json").unlink()
check(resumed.now()[0] == run, "a page started in the middle of a run picks it up")
(run / "summary.json").write_text("{}")
check(resumed.now()[0] == run, "and keeps showing it when it is over")

print("\n=== nothing but photos of runs is served ===")
(run / "geheim.jpg").write_bytes(b"x")
for path in ("/photo/../../etc/passwd", f"/photo/{run.name}/../summary.json", f"/photo/{run.name}/tweets.json", f"/photo/{run.name}/geheim.jpg",
             f"/photo/{run.name}/0000.jpg", "/photo/elsewhere/000.jpg", f"/photo/{run.name}/000.jpg/extra", "/tweets.json", "/../live_page.py"):
    status, _, body = get(path)
    check(status == 404, f"{path} -> {status}")
check(get(f"/photo/{run.name}/000.jpg?x=1")[0] == 200, "a photo with a query string still loads")

print("\n=== replay of that run ===")
replay = live_page.Replay(run, step=0.3, loop=False)
steps, t_end = [], time.time() + 6
while time.time() < t_end:
    folder, photos, posts, over, elapsed = replay.now()
    steps.append((len(photos), len(posts), over))
    if over:
        break
    time.sleep(0.05)
shown = sorted(set(steps))
check([n for n, _, _ in shown] == [1, 2, 3, 4] and [p for _, p, _ in shown] == [3, 4, 6, 7] and shown[-1][2], f"photo by photo, posts as read back then: {shown}")
loop = live_page.Replay(run, step=0.1, loop=True)
counts, t_end = [], time.time() + 2.0
while time.time() < t_end:
    counts.append(len(loop.now()[1]))
    time.sleep(0.03)
check(counts.count(1) > 2 and 4 in counts and any(a > b for a, b in zip(counts, counts[1:])), "--loop starts over after the last photo")
s2 = live_page.state(replay, args)
check(s2["mode"] == "replay" and s2["digest"]["posts"] == 7, "a replay shows the summaries written back then, without asking again")
empty = TMP / "outputs" / "swipe_test_20200102_000000"
empty.mkdir()
cv2.imwrite(str(empty / "000.jpg"), np.zeros((64, 48, 3), np.uint8))
try:
    live_page.Replay(empty, 1, False)
    check(False, "a run that was never read cannot be replayed")
except SystemExit as e:
    check("no photos that were read" in str(e), "a run that was never read: says so and how to read it")

print("\n=== a summary the model got wrong ===")
real_call = read_feed.call_model
read_feed.call_model = lambda *a, **k: ({"headline": " H ", "summary": "S", "topics": ["A", "", "B"], "labels": [0, 7, 1, "x", 0]}, {})
d = live_page.make_digest(FEED, "k", args)
read_feed.call_model = real_call
check(sum(t["count"] for t in d["topics"]) == 7 and {t["name"]: t["count"] for t in d["topics"]} == {"A": 2, "B": 1, "Sonstiges": 4},
      f"labels missing or out of range end up under Sonstiges, nothing is lost: {d['topics']}")
check(d["headline"] == "H", "texts trimmed")

print("\n=== where the display is ===")
shots = TMP / "shots"
shots.mkdir()
rng = np.random.default_rng(3)
paths = []
for k in range(4):
    img = np.full((1280, 720, 3), 70, np.uint8)
    img[::28] = img[:, ::28] = 190                         # the mat's light grid
    img[200:1050, 270:650] = 245                           # the lit display
    for y in range(230 + 37 * k, 1000, 60):                # text and a dark picture, elsewhere in every photo
        img[y:y + 12, 300:300 + int(rng.integers(120, 320))] = 40
    img[400 + 150 * k:560 + 150 * k, 300:620] = 30
    img[300:560, 0:190] = 235                              # the white gripper beside the phone
    cv2.imwrite(str(shots / f"{k:03d}.jpg"), img)
    paths.append(shots / f"{k:03d}.jpg")
box = live_page.display_box(tuple(paths))
check(box is not None and all(abs(a - b) <= 24 for a, b in zip(box, [270, 200, 650, 1050])), f"found from four photos: {box} (true 270, 200, 650, 1050)")
dark = shots / "dark.jpg"
cv2.imwrite(str(dark), np.full((1280, 720, 3), 60, np.uint8))
check(live_page.display_box((dark,)) is None, "no display in the picture: none reported, the page then shows the whole photo")

print(f"\n{'ALL OK' if not failed else str(failed) + ' FAILED'}")
os._exit(1 if failed else 0)
