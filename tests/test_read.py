"""Test of tools/read_feed.py without the real API: merging, request shape, retries, failures, following a run.

    python -u test_read.py <repo>/tools <tmpdir>

A local server plays the Gemini Interactions API. It recognises each test photo by its brightness
and answers with what a model would read there: a window of a made-up feed, the post at the top
edge cut off (no author, only the end of its text), the one at the bottom cut off (only the start).
"""

import base64
import contextlib
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(TOOLS))
import read_feed  # noqa: E402

read_feed.INTERESTS_FILE = TMP.parent / "there-is-no-interests-file.txt"   # the test must not depend on the user's own list
failed = 0


def check(cond, text):
    global failed
    print(("  ok   " if cond else "  FAIL ") + text, flush=True)
    failed += not cond


def post(author, handle, age, text, **kw):
    return {"author": author, "handle": handle, "age": age, "text": text, "quoted_author": "", "quoted_text": "",
            "media": "none", "ad": False, "cut": "none", **kw}


FEED = [
    post("Ruth Callahan", "longhandleruth", "7h", "The point of a workshop is to make things.",
         quoted_author="Osman Yildiz", quoted_text="We just passed 100 bikes repaired in 18 months at @spoke_shed Here's how:"),
    post("Mirko Šandor", "0x0SandorLab", "14h", "The lead engineer of the ferry btw.", media="image"),
    post("Theo Brennecke", "theobrennecke", "9h", "Hi, I'm Theo. I'm a mechanic at the co-op. I love watching people "
         "ride away on something they fixed themselves. Ask me anything about truing a wheel."),
    post("Mara Okafor", "maraokafor", "3h", "Hot take: most dashboards are just anxiety with a colour scheme, and "
         "nobody has ever made a better decision because a gauge turned amber."),
    post("Northrack", "Northrack", "", "Building racks at scale: the Cooling Letter's Dana Pohl in conversation with "
         "Northrack CTO Vera Maly", ad=True, media="video"),
    post("Jonas Weber", "jonasbuilds", "1h", "Shipped the thing. It only took four rewrites, two existential crises and "
         "one very patient reviewer. Changelog in the thread."),
    post("Lena Fischer", "lenaf", "5h", "", media="image"),
    post("Jonas Weber", "jonasbuilds", "2h", "Second post of the day: the robot arm finally stopped dropping the stylus. "
         "Turns out cable ties beat tape every single time."),
    post("Priya Raman", "priyaraman", "22h", "Reminder that the best architecture diagram is the one your newest "
         "teammate can redraw from memory after a week."),
    post("Tomás Vidal", "tomasvidal", "Nov 28", "Lisbon in winter: grey sky, grey river, and somehow the trams are still "
         "exactly on time. I love it here."),
    post("Open Source Weekly", "osweekly", "6h", "This week: a tiny Rust crate for servo buses, a guide to camera "
         "calibration with a phone, and a rant about YAML.", media="link"),
    post("Kim Sato", "kimsato", "8h", "gm"),
]


def view(first, last, top_cut=False, bottom_cut=False, bottom_text=True):
    """Posts first..last as one photo shows them."""
    seen = [dict(p) for p in FEED[first:last + 1]]
    if top_cut:   # the top edge cuts the first post: no author line any more, only the end of the text
        p = seen[0]
        p.update(author="", handle="", age="", text=p["text"][int(len(p["text"]) * 0.45):], cut="top",
                 quoted_author="", quoted_text="")
    if bottom_cut:  # the bottom edge cuts the last post: author line and the beginning of the text
        p = seen[-1]
        p.update(text=p["text"][:int(len(p["text"]) * 0.5)] if bottom_text else "", cut="bottom", media="none",
                 quoted_author="", quoted_text="")
    return {"screen": "feed", "posts": seen}


def readings():
    r = [
        view(0, 2, bottom_cut=True),
        view(1, 4, top_cut=True, bottom_cut=True, bottom_text=False),   # of the ad only the author line shows
        view(3, 6, top_cut=True, bottom_cut=True),                       # the picture-only post is cut at the bottom
        {"screen": "other", "posts": [post("Someone Else", "someone", "1m", "A reply inside an opened post.")]},
        view(5, 8, top_cut=True, bottom_cut=True),
        view(7, 10, top_cut=True, bottom_cut=True),
        view(9, 11, top_cut=True),
        view(4, 4),                                                      # the same ad again, much later
    ]
    # what a camera and a model do to the same text in two photos
    r[0]["posts"].insert(0, post("", "", "", "and that is why I stopped using it.", cut="top"))  # scrap of an unseen post
    r[0]["posts"][3]["handle"] = "theobr"                               # cut at the bottom, handle read only in part
    r[1]["posts"][0]["text"] = r[1]["posts"][0]["text"].replace("engineer", "enginer")   # the cut-off twin misread
    r[2]["posts"][0]["text"] = r[2]["posts"][0]["text"].replace("amber", "[?]")          # a word hidden by a reflection
    r[4]["posts"][3]["author"] = "Priya Ranan"                          # cut at the bottom and one letter misread
    return r


EXPECTED = FEED + [FEED[4]]   # the ad twice: its second showing is far from the first


def same(a, b):
    return all(a[k] == b[k] for k in ("author", "handle", "age", "text", "quoted_text", "ad"))


# ----------------------------------------------------------------------------- merging
print("=== merge ===")
R = readings()
merged = read_feed.merge([{"photo": f"{k:03d}.jpg", **read_feed.clean(r)} for k, r in enumerate(R)])
check(len(merged) == len(EXPECTED), f"{len(merged)} posts from {sum(len(r['posts']) for r in R)} readings (expected {len(EXPECTED)})")
for n, (got, want) in enumerate(zip(merged, EXPECTED), 1):
    if not same(got, want):
        check(False, f"post {n}: got {got['handle']!r} {got['text'][:50]!r}, expected {want['handle']!r} {want['text'][:50]!r}")
check(all(same(g, w) for g, w in zip(merged, EXPECTED)), "every post once, whole, in feed order, with the full handle")
check(merged[0]["quoted_text"].startswith("We just passed"), "quoted post kept with its post")
check(merged[4]["ad"] and merged[4]["media"] == "video" and merged[4]["photos"] == [1, 2], "the ad: found in photos 1 and 2, flag and media kept")
check(merged[5]["photos"] == [2, 4] and merged[7]["handle"] == "jonasbuilds" and merged[5]["text"] != merged[7]["text"],
      "two posts by the same author stay two posts")
check(merged[6]["text"] == "" and merged[6]["media"] == "image" and merged[6]["photos"] == [2, 4], "a post without text is one post")
check(merged[-1]["photos"] == [7], "a post that shows up again much later counts again")
check(not any(p["handle"] == "someone" for p in merged), "an opened post or menu is not part of the feed")
check(not any("stopped using it" in p["text"] for p in merged), "a nameless scrap from the top edge is dropped")
check(read_feed.merge([]) == [], "no photos, no posts")

print("\n=== merge: what the first real run showed ===")
quote_short = "here is what my mornings look like since the spring i do not open the inbox before the first c"
quote_long = "here is what my mornings look like since the spring: - i do not open the inbox before the first walk now. honestly have not m..."
walk = "Cat at the door: let me out at once. Cat outside: why is this door closed again"
m = read_feed.merge([
    {"photo": "000.jpg", "screen": "feed", "posts": [
        post("Nico Example", "NicoExample41", "7h", "It is easier to say this after a strong year, but people want a unique perspective.",
             quoted_author="ember", quoted_text=quote_short),
        post("Juniper", "juniperd", "19h", walk, cut="bottom", media="image", quoted_author="Robin", quoted_text="evening stretch")]},
    {"photo": "001.jpg", "screen": "feed", "posts": [
        post("", "", "", "perspective.", cut="top"),
        post("ember", "emberrr", "14h", quote_long),                       # the quoted post, its parent cut off above it
        post("uniper", "juniperd", "19h", "at at the door! let me out at once. Cat outside: why is this door closed again",
             media="image", quoted_author="Robin", quoted_text="evening stretch")]},   # the stylus hides the line starts
    {"photo": "002.jpg", "screen": "feed", "posts": [
        post("", "", "", walk.lower(), cut="top", media="image", quoted_author="Robin", quoted_text="evening stretch")]},
])
check(len(m) == 2, f"a quoted post read as a post of its own is not counted again ({len(m)} posts)")
check(m[0]["quoted_text"] == quote_long and m[0]["quoted_author"] == "ember", "and its longer reading completes the quote")
check(m[1]["author"] == "Juniper" and m[1]["text"] == walk, f"where the stylus hid the line starts, the reading the others agree with wins: {m[1]['author']!r} {m[1]['text'][:28]!r}")
check(m[1]["cut"] == "none" and m[1]["photos"] == [0, 1, 2] and "_versions" not in m[1], "seen whole once: not marked as cut; found in three photos")

print("\n=== merge: an excursion into an opened post and back ===")
feed_a = {"screen": "feed", "posts": [FEED[0], FEED[1], FEED[2]]}
away = {"screen": "other", "posts": [post("Someone Else", "someone", "1m", "A reply inside the opened post.")]}
m = read_feed.merge([{"photo": f"{k:03d}.jpg", **r} for k, r in enumerate(
    [feed_a, away, away, away, away, away, feed_a, {"screen": "feed", "posts": [FEED[2], FEED[3]]}])])
check([p["handle"] for p in m] == [FEED[i]["handle"] for i in range(4)], f"back in the feed after five photos elsewhere: nothing counted twice ({len(m)} posts)")
check(m[0]["photos"] == [0, 6] and m[2]["photos"] == [0, 6, 7] and not any(k.startswith("_") for k in m[0]), "the photos a post was found in are kept by their numbers")


# ----------------------------------------------------------------------------- a local server as the API
class Api(BaseHTTPRequestHandler):
    answers = {}          # photo number -> reading
    faults = {}           # photo number -> list of (status, body) to answer first
    requests = []         # (photo number, what was wrong with the request)
    bodies = []           # every request body, as sent
    delay = 0.0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Api.bodies.append(body)
        wrong = []
        if self.path != "/v1beta/interactions":
            wrong.append(f"path {self.path}")
        if self.headers.get("x-goog-api-key") != "test-key-123":
            wrong.append("key header")
        if self.headers.get("Api-Revision") != "2026-05-20":
            wrong.append("revision header")
        try:
            text, image = body["input"]
            assert text["type"] == "text" and "X (Twitter)" in text["text"], "prompt first"
            assert image["type"] == "image" and image["mime_type"] == "image/jpeg" and image["resolution"] == "high", "image part"
            fmt = body["response_format"]
            assert fmt["type"] == "text" and fmt["mime_type"] == "application/json" and "posts" in fmt["schema"]["properties"], "schema"
            assert body["model"] == "gemini-4-hydrogen" and body["generation_config"] == {"thinking_level": "low"}, "model/thinking"
            assert body["store"] is False, "store"
            picture = cv2.imdecode(np.frombuffer(base64.b64decode(image["data"]), np.uint8), cv2.IMREAD_COLOR)
            number = int(round((float(picture.mean()) - 10) / 20))
            assert picture.shape[0] > picture.shape[1], "photo upright"
        except (AssertionError, KeyError, ValueError, TypeError) as e:
            wrong.append(str(e))
            number = -1
        with Api.lock:
            Api.requests.append((number, wrong))
            fault = Api.faults.get(number, []).pop(0) if Api.faults.get(number) else None
        time.sleep(Api.delay)
        if fault:
            status, payload = fault
        elif wrong:
            status, payload = 400, {"error": {"code": 400, "message": "; ".join(wrong), "status": "INVALID_ARGUMENT"}}
        else:
            status, payload = 200, {
                "id": "v1_test", "status": "completed", "object": "interaction", "model": body["model"],
                "usage": {"total_input_tokens": 2000, "total_output_tokens": 400, "total_thought_tokens": 100},
                "steps": [{"type": "thought", "signature": "abc"},
                          {"type": "model_output", "content": [{"type": "text", "text": json.dumps(Api.answers[number])}]}],
            }
        data = (payload if isinstance(payload, str) else json.dumps(payload)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{server.server_address[1]}/v1beta/interactions"
ENV = {"PATH": "/usr/bin:/bin", "GEMINI_API_KEY": "test-key-123", "GEMINI_API_URL": URL}
Api.answers = dict(enumerate(R))


def photo(folder: Path, k: int):
    cv2.imwrite(str(folder / f"{k:03d}.jpg"), np.full((64, 48, 3), 10 + 20 * k, np.uint8))   # upright, brightness = number


def tool(*args):
    r = subprocess.run([sys.executable, str(TOOLS / "read_feed.py"), *map(str, args), "--interests", ""],
                       env=ENV, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def error(status, name, message):
    return status, {"error": {"code": status, "message": message, "status": name}}


shutil.rmtree(TMP, ignore_errors=True)
run = TMP / "outputs" / "swipe_test_20260101_000000"
run.mkdir(parents=True)
for k in range(len(R)):
    photo(run, k)

print("\n=== a whole run, with trouble on the way ===")
Api.faults = {
    1: [error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota.")],                    # once, then fine
    4: [error(503, "UNAVAILABLE", "The model is overloaded.")] * 2,                               # twice, third try fine
    5: [error(400, "INVALID_ARGUMENT", "Request contains an invalid argument.")],                 # no second try
    6: [(200, {"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text", "text": "{\"posts\": ["}]}]})],
}
t0 = time.time()
code, out = tool(run)
took = time.time() - t0
print("    " + out.strip().replace("\n", "\n    "))
problems = [w for _, w in Api.requests if w]
check(not problems, f"every request had the documented shape, key header and an upright photo {problems[:2] if problems else ''}")
counts = {k: sum(1 for n, _ in Api.requests if n == k) for k in range(len(R))}
check(counts == {0: 1, 1: 2, 2: 1, 3: 1, 4: 3, 5: 1, 6: 1, 7: 1}, f"rate limit and overload are tried again, a bad request is not: {counts}")
check(code == 0 and "005.jpg: not read - HTTP 400: INVALID_ARGUMENT Request contains an invalid argument." in out,
      "the photo with the bad request is reported with the API's own message")
check("006.jpg: not read - the answer is not JSON" in out, "an answer that is not JSON is reported")
check("Not read: 005.jpg, 006.jpg" in out, "the run goes on and names the photos that are missing")
stored = sorted(p.name for p in run.glob("[0-9][0-9][0-9].json"))
check(stored == [f"{k:03d}.json" for k in (0, 1, 2, 3, 4, 7)], f"answers stored beside the photos: {stored}")
tweets = json.loads((run / "tweets.json").read_text())
check(tweets["photos_read"] == 6 and tweets["photos"] == 8 and len(tweets["posts"]) == 10, f"tweets.json: {len(tweets['posts'])} posts from {tweets['photos_read']} of {tweets['photos']} photos")
check("12000 tokens in, 3000 out, about 0.041 USD" in out, "cost estimate: 6 x (2000 in, 500 out) at list price")
check(took > 8, f"waited between the tries ({took:.1f} s)")

print("\n=== second call: only what is missing ===")
Api.requests.clear()
code, out = tool(run)
check(sorted(n for n, _ in Api.requests) == [5, 6], f"only the two missing photos are sent again: {sorted(n for n, _ in Api.requests)}")
tweets = json.loads((run / "tweets.json").read_text())
check(len(tweets["posts"]) == len(EXPECTED) and all(same(g, w) for g, w in zip(tweets["posts"], EXPECTED)),
      f"now complete: {len(tweets['posts'])} posts, every one whole and in order")
print("    " + "\n    ".join(out.strip().splitlines()[-17:]))
Api.requests.clear()
code, out = tool(run)
check(Api.requests == [] and "0 of them still to read" in out, "third call: nothing is paid for twice")
code, out = tool(run, "--fresh", "--parallel", "8")
check(len(Api.requests) == 8, "--fresh reads everything again")

print("\n=== the key stays secret, a wrong key is said plainly ===")
everything = out + "".join(p.read_text() for p in run.glob("*.json"))
Api.requests.clear()
Api.faults = {0: [error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")]}
code, out2 = tool(run / "000.jpg")
check(code != 0 and "API key not valid" in out2 and "Traceback" not in out2, f"wrong key: {out2.strip()[:90]}")
check("test-key-123" not in everything + out2, "the key appears in no output and no file")
ENV_NOKEY = {"PATH": "/usr/bin:/bin", "GEMINI_API_URL": URL, "HOME": str(TMP)}   # an empty home: no keychain item either
r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(TOOLS)!r}); import read_feed; read_feed.KEYCHAIN_ITEM='gibt-es-nicht-xyz'; sys.argv=['x', {str(run)!r}]; read_feed.main()"],
                   env=ENV_NOKEY, capture_output=True, text=True, timeout=90)
check(r.returncode != 0 and "No API key found" in r.stdout + r.stderr and "Traceback" not in r.stderr, "no key anywhere: says how to store one")

print("\n=== one photo, lying on its side ===")
cv2.imwrite(str(TMP / "quer.png"), np.full((48, 64, 3), 10 + 20 * 2, np.uint8))
Api.requests.clear()
code, out = tool(TMP / "quer.png")
check("probably lies sideways" in out, "a wide photo: warns that the phone lies on its side")
Api.requests.clear()
code, out = tool(TMP / "quer.png", "--rotate", "90")
check(code == 0 and "lies sideways" not in out and not [w for _, w in Api.requests if w] and "@jonasbuilds" in out,
      "--rotate 90 sends it upright (PNG becomes JPEG) and the posts are listed")

# ----------------------------------------------------------------------------- following a run
print("\n=== --watch: follow a run while it is recorded ===")
read_feed.OUT_DIR = TMP / "outputs"
read_feed.API_URL = URL
import os  # noqa: E402
os.environ["GEMINI_API_KEY"] = "test-key-123"
Api.requests.clear()
Api.faults = {2: [error(503, "UNAVAILABLE", "overloaded")]}
Api.delay = 0.5          # every answer takes a while, photos arrive faster than one is read
(run / "summary.json").write_text("{}")
broken = TMP / "outputs" / "swipe_test_20260101_000300"   # broken off an hour ago: photos, but never a summary
broken.mkdir()
photo(broken, 0)
os.utime(broken / "000.jpg", (time.time() - 3600,) * 2)
os.utime(broken, (time.time() - 3600,) * 2)
live = TMP / "outputs" / "swipe_test_20260101_000500"


def record():
    time.sleep(1.5)                       # the watcher starts first and must wait
    live.mkdir()
    for k in range(len(R)):
        photo(live, k)
        time.sleep(0.25)
    time.sleep(0.5)
    (live / "summary.json").write_text("{}")


args = SimpleNamespace(model="gemini-4-hydrogen", resolution="high", thinking="low", rotate=0, parallel=3, fresh=False,
                       started=time.time(), folder=None, interests="")
threading.Thread(target=record, daemon=True).start()
buf = io.StringIO()
t0 = time.time()
with contextlib.redirect_stdout(buf):
    read_feed.watch(args)
took, out = time.time() - t0, buf.getvalue()
print("    " + out.strip().replace("\n", "\n    "))
check(all(n >= 0 for n, _ in Api.requests) and len(Api.requests) == len(R) + 1 and "000000" not in out and "000300" not in out,
      f"the finished run and the one broken off long ago are left alone; {len(Api.requests)} requests for {len(R)} new photos (one tried twice)")
tweets = json.loads((live / "tweets.json").read_text())
check(len(tweets["posts"]) == len(EXPECTED) and all(same(g, w) for g, w in zip(tweets["posts"], EXPECTED)), "tweets.json complete and in order when the run ends")
listed = [ln for ln in out.splitlines() if ln[:3].strip().isdigit() and ln[3:6] == "  @"]
check([int(ln[:3]) for ln in listed] == list(range(1, len(EXPECTED) + 1)), f"each post printed once, in order ({len(listed)} lines)")
check("[cut off]" not in out, "a post cut off at the edge is printed only once the next photo has completed it")
check("003.jpg: does not show a feed" in out, "says when a photo shows no feed")
check("Run finished: 13 posts from 8 photos" in out and took < 12, f"returns when the run is over ({took:.1f} s)")


# ----------------------------------------------------------------------------- interest, opened posts, likes
print("\n=== interest: asked for only when there is a list of interests ===")
Api.faults, Api.delay = {}, 0.0
jpeg = cv2.imencode(".jpg", np.full((64, 48, 3), 10 + 20 * 2, np.uint8))[1].tobytes()
Api.answers[2] = {"screen": "feed", "posts": [
    {**FEED[5], "interest": 0.93, "reason": "something to build"}, {**FEED[6], "interest": 7, "reason": "x" * 300},
    {**FEED[7], "interest": "viel", "reason": None}]}
Api.bodies.clear()
answer, _ = read_feed.ask_model(jpeg, "test-key-123", "gemini-4-hydrogen", "high", "low", "Bicycles, Baking, Maps", "de")
sent = Api.bodies[-1]
prompt, post_schema = sent["input"][0]["text"], sent["response_format"]["schema"]["properties"]["posts"]["items"]
check("The owner is" in prompt and "Bicycles, Baking, Maps" in prompt and "in German" in prompt, "the prompt names the interests and the language of the reason")
check({"interest", "reason"} <= set(post_schema["properties"]) and {"interest", "reason"} <= set(post_schema["required"]), "the schema asks for interest and reason")
cleaned = read_feed.clean(answer)["posts"]
check([p["interest"] for p in cleaned] == [0.93, 1.0, 0.0] and len(cleaned[1]["reason"]) == 120 and cleaned[2]["reason"] == "",
      f"interest kept between 0 and 1, nonsense becomes 0, the reason is cut to size: {[p['interest'] for p in cleaned]}")
read_feed.ask_model(jpeg, "test-key-123", "gemini-4-hydrogen", "high", "low")
sent = Api.bodies[-1]
check("The owner is" not in sent["input"][0]["text"] and "interest" not in sent["response_format"]["schema"]["properties"]["posts"]["items"]["properties"],
      "without interests the request is the old one")
Api.answers[2] = R[2]

notes = TMP / "interests.txt"
notes.write_text("# what I care about\nBicycles, Baking\n\nAstronomy\n")
check(read_feed.load_interests(str(notes)) == "Bicycles, Baking; Astronomy", "interests from a file: comments and empty lines dropped")
check(read_feed.load_interests("maps and typography") == "maps and typography" and read_feed.load_interests(None) == "", "interests as plain words; none at all if there is no file")
a1 = SimpleNamespace(model="m", resolution="high", thinking="low", rotate=0, interests="maps", lang="de")
a2 = SimpleNamespace(model="m", resolution="high", thinking="low", rotate=0, interests="baking", lang="de")
a3 = SimpleNamespace(model="m", resolution="high", thinking="low", rotate=0, interests="", lang="de")
check(read_feed.settings(a1) != read_feed.settings(a2) and read_feed.settings(a3)["interests"] == "",
      "an answer stored for other interests is not reused")

print("\n=== merge: interest, an opened post, likes ===")
long_text = ("Compounding is not a formula, it is a temperament. The investors I admire most did very little, for a very long "
             "time, and were comfortable looking wrong for years. The hard part is sitting still.")
short = long_text[:120] + "… Show more"
def judged(p, interest, reason, **kw):
    return {**p, "interest": interest, "reason": reason, **kw}
first = {"screen": "feed", "posts": [judged(FEED[1], 0.2, "nothing"), judged(post("Felix Stern", "felixstern", "9h", short), 0.6, "only the beginning")]}
opened = {"screen": "other", "posts": [judged(post("Felix Stern", "felixstern", "", long_text), 0.9, "with substance"),
                                        judged(post("Late Shift", "lateshiftpod", "1h", "Sounds useful, actually."), 0.1, "a reply")]}
later = {"screen": "feed", "posts": [judged(post("", "", "", short[60:], cut="top"), 0.3, "cut off"), judged(FEED[3], 0.85, "a thought")]}
rs = [{"photo": f"{k:03d}.jpg", **read_feed.clean(r)} for k, r in enumerate([first, opened, first, later])]
m = read_feed.merge(rs)
check([p["handle"] for p in m] == ["0x0SandorLab", "felixstern", "maraokafor"], f"the opened post adds no post (and not its reply): {[p['handle'] for p in m]}")
check(m[1]["text"] == long_text and m[1]["photos"] == [0, 1, 2, 3], "but the post it shows in full is now in the list in full")
check(m[1]["interest"] == 0.9 and m[1]["reason"] == "with substance", "and is judged by the reading that saw all of it")
check(m[2]["interest"] == 0.85 and all(p["liked"] == "" for p in m), "interest of the other posts kept; nothing liked without actions")
acts = {"likes": [{"photo": 2, "index": 1, "mode": "like"}, {"photo": 3, "index": 1, "mode": "probe"}, {"photo": 9, "index": 0, "mode": "like"}]}
m = read_feed.merge(rs, acts)
check([p["liked"] for p in m] == ["", "like", "probe"], f"likes land on the post that was read at that place of that photo: {[p['liked'] for p in m]}")
check("[interest 0.90: with substance]" in read_feed.line(2, m[1]) and "[♥ liked]" in read_feed.line(2, m[1])
      and "[♥ rehearsal]" in read_feed.line(3, m[2]) and "[interest" not in read_feed.line(1, m[0]), "the printed list shows interest and likes")
old = read_feed.merge([{"photo": "000.jpg", "screen": "feed", "posts": [FEED[0], FEED[1]]}])
check(old[0]["interest"] == 0.0 and old[0]["liked"] == "", "readings from before (no interest stored) still merge")

print("\n=== merge: a long post read twice, a handle hidden at its start, photos counted through several runs ===")
import difflib  # noqa: E402

long_a = ("We rebuilt the greenhouse door three times this winter. The first hinge rusted through in a month, the second one "
          "sagged under the snow, and the third is a strip of old conveyor belt that will probably outlive the frame. What I "
          "took from it: buy the boring part once, and put the money where the weather hits.")
long_b = long_a.replace("rusted", "rusled").replace("conveyor", "convevor").replace("probably", "probab1y")   # read again, three letters wrong
na, nb = read_feed.norm(long_a), read_feed.norm(long_b)
naive = difflib.SequenceMatcher(None, na, nb).ratio()
check(len(na) > 200 and read_feed.alike(na, nb) >= 0.95 and naive < 0.8,
      f"two readings of a post of {len(na)} letters are {read_feed.alike(na, nb):.2f} alike (difflib left to itself says {naive:.2f}: "
      "from 200 letters on it takes the frequent ones for noise)")
m = read_feed.merge([{"photo": f"{k:03d}.jpg", **read_feed.clean({"screen": "feed", "posts": [post("Hedda Vance", "heddavance", "2h", text)]})}
                     for k, text in enumerate([long_a, long_b])])
check(len(m) == 1 and m[0]["photos"] == [0, 1], f"so an unfolded post that was photographed twice stands in the list once ({len(m)})")
whole = post("Hedda Vance", "heddavance", "2h", "Seed swap on Saturday, bring envelopes.")
hidden = post("Hedda Vance", "vance", "2h", "Seed swap on Saturday, bring envelopes.")      # the stylus hid the beginning of the handle
check(read_feed.alike("heddavance", "vance") < 0.75 and read_feed.same_author(whole, hidden),
      "a handle whose beginning is hidden is the same account if what is left is the end of the full one")
check(not read_feed.same_author(whole, {**hidden, "handle": "nce"}), "but three letters are not enough for that")
check(not read_feed.same_author(whole, {**hidden, "handle": "vancehill"}) and read_feed.same_author(whole, {**hidden, "handle": "heddav"}),
      "another handle stays another account; a handle cut short at its end is still the same one")
m = read_feed.merge([{"photo": "000.jpg", **read_feed.clean({"screen": "feed", "posts": [whole]})},
                     {"photo": "001.jpg", **read_feed.clean({"screen": "feed", "posts": [hidden]})}])
check(len(m) == 1, f"the two readings are one post ({len(m)})")

first_run = [view(0, 2, bottom_cut=True), view(1, 3, top_cut=True)]      # photos 000 and 001 of one run
second_run = [view(2, 4, top_cut=True), view(4, 5)]                      # photos 000 and 001 of the next: it begins where the first ended
check(read_feed.photo_number({"photo": "001.jpg"}, 7) == 1 and read_feed.photo_number({"photo": "001.jpg", "number": 3}, 7) == 3
      and read_feed.photo_number({}, 7) == 7, "a photo's number: given, else from its file name, else its place in the list")
counted = read_feed.merge([{"photo": f"{k % 2:03d}.jpg", "number": k, **read_feed.clean(r)} for k, r in enumerate(first_run + second_run)])
check([p["handle"] for p in counted] == [FEED[i]["handle"] for i in range(6)] and all(same(g, w) for g, w in zip(counted, FEED[:6])),
      f"two runs in a row, their photos counted through: every post once, in feed order ({[p['handle'] for p in counted]})")
check(counted[2]["photos"] == [0, 1, 2] and counted[4]["photos"] == [2, 3],
      f"the post on the last screen of one run and the first of the next is one post, found in photos {counted[2]['photos']}")

print(f"\n{'ALL OK' if not failed else str(failed) + ' FAILED'}")
sys.exit(1 if failed else 0)
