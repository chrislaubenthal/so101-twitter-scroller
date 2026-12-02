"""Read the posts from the photos of a run and merge them into one list.

Every photo of the phone goes to a vision model (Gemini), which returns the posts it sees as JSON.
A swipe scrolls about half a screen, so most posts show up in two photos, in one of them cut off
at the edge of the screen. The per-photo lists are merged so that every post appears once, in the
order of the feed.

Usage:
    python tools/read_feed.py                        # newest run in outputs/
    python tools/read_feed.py outputs/swipe_test_... # a given run
    python tools/read_feed.py --watch                # follow a run while swipe.py takes the photos
    python tools/read_feed.py photo.jpg --rotate 90  # one photo: print what the model reads

Results land beside the photos: NNN.json per photo (the model's answer, so no photo is paid for
twice) and tweets.json (the merged list, rewritten after every photo).

With a list of interests (gestures/interests.txt, one or more lines of plain words; or --interests)
the model also says for every post how likely the phone's owner is to find it interesting, and why.
scroll.py likes the posts above its threshold and notes that in actions.json; the merged list
carries it as "liked".

The photos are sent to Google's Gemini API. The API key comes from the environment
(GEMINI_API_KEY) or from a macOS keychain item (named "twitter-scrolling-gemini" unless
GEMINI_KEYCHAIN_ITEM says otherwise); it is never printed
or written anywhere.
"""

import argparse
import base64
import collections
import concurrent.futures
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
# The Interactions API (the current Gemini API; generateContent is the older one).
API_URL = os.environ.get("GEMINI_API_URL", "https://generativelanguage.googleapis.com/v1beta/interactions")
API_REVISION = "2026-05-20"
KEYCHAIN_ITEM = os.environ.get("GEMINI_KEYCHAIN_ITEM", "twitter-scrolling-gemini")
MODEL = "gemini-4-hydrogen"
PRICE_PER_MTOK = {"gemini-4-hydrogen": (1.50, 7.50)}  # USD per million input / output tokens, list price 2026-11
TIMEOUT_S = 90
RETRY_ON = {429, 500, 503, 504}   # rate limit and server trouble: worth another try; everything else is not
RETRY_WAIT_S = (2.0, 6.0)         # so three tries in all
PROMPT_VERSION = 2                # raise when PROMPT or SCHEMA change: stored answers are then read again
INTERESTS_FILE = ROOT / "gestures" / "interests.txt"   # beside the taught poses: personal, not part of the repository
LANGUAGES = {"de": "German", "en": "English"}
WINDOW = 3                        # a post is looked for among the posts seen in this many previous photos of the feed
SETTLE_S = 0.4                    # a photo younger than this may still be being written
STALE_S = 60.0                    # a run without summary.json that has not changed for this long was broken off
PHOTO_GLOB = "[0-9][0-9][0-9].jpg"

PROMPT = """This is a photo of a phone lying on a table, taken by a small camera. The phone shows the X (Twitter) app.
Read the posts on the screen from top to bottom.

Rules:
- One entry per post, in the order they appear from top to bottom. A post quoted inside another post belongs to
  that post (quoted_author, quoted_text); it is not an entry of its own.
- Copy text exactly as it is shown. Do not translate, correct, complete or guess. Where a word cannot be read,
  write [?] in its place.
- A post cut off by the top or the bottom edge of the screen: return the part that is visible and set cut to
  "top" or "bottom". A post cut off at the top often shows no author: leave author and handle empty then.
- ad is true only if the post carries the label "Ad" or "Promoted".
- Ignore the status bar, the tabs at the top, the bar at the bottom and the like/repost buttons.
- A stylus, a robot gripper or a reflection of a lamp may hide part of the screen: leave out what is hidden.
- If the screen shows something other than a feed of posts (a single opened post with replies, a menu, a
  profile page, a dialog, the home screen), set screen to "other" and return the posts that are visible, if any."""

INTEREST_RULES = """
- interest: the probability, from 0 to 1, that the owner of this phone finds the post interesting. The owner is
  interested in: {interests}. A post that is squarely about one of these topics and says something of substance:
  0.85 or more. A post that only touches on them, or is a joke or a one-liner about them: around 0.5. Everything
  else: below 0.2. An ad: 0. A post cut off at the top or the bottom: judge what is visible, and stay below 0.8
  unless that part alone makes the case.
- reason: in {language}, at most 10 words: which interest the post meets, or why it does not."""

POST_FIELDS = {
    "author": "Display name of the author, as shown. Empty if not visible.",
    "handle": "The @handle as far as it is visible, without the @ and without the trailing dots. Empty if not visible.",
    "age": "The time shown next to the handle, e.g. 7h, 14h, Nov 28. Empty if not visible.",
    "text": "The post's own text exactly as shown, line breaks as single spaces. Empty if the post has no text.",
    "quoted_author": "Display name of the author of the quoted post. Empty if there is no quoted post.",
    "quoted_text": "Text of the quoted post, exactly as shown. Empty if there is no quoted post.",
}
SCHEMA = {
    "type": "object",
    "properties": {
        "screen": {"type": "string", "enum": ["feed", "other"]},
        "posts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    **{name: {"type": "string", "description": text} for name, text in POST_FIELDS.items()},
                    "media": {"type": "string", "enum": ["none", "image", "video", "link"],
                              "description": "What the post shows besides text."},
                    "ad": {"type": "boolean"},
                    "cut": {"type": "string", "enum": ["none", "top", "bottom"]},
                },
                "required": [*POST_FIELDS, "media", "ad", "cut"],
            },
        },
    },
    "required": ["screen", "posts"],
}


INTEREST_SCHEMA = {
    "interest": {"type": "number", "description": "Probability from 0 to 1 that the owner finds the post interesting."},
    "reason": {"type": "string", "description": "At most 10 words: why."},
}


def schema(with_interest: bool) -> dict:
    if not with_interest:
        return SCHEMA
    post = SCHEMA["properties"]["posts"]["items"]
    post = {**post, "properties": {**post["properties"], **INTEREST_SCHEMA}, "required": [*post["required"], *INTEREST_SCHEMA]}
    return {**SCHEMA, "properties": {**SCHEMA["properties"], "posts": {"type": "array", "items": post}}}


def load_interests(given: str | None) -> str:
    """What the owner is interested in, as one line of text: from --interests (a file or the words themselves),
    else from gestures/interests.txt. "" if there is neither: posts are then not judged."""
    if given is not None:
        path = Path(given).expanduser()
        text = path.read_text() if path.is_file() else given
    else:
        text = INTERESTS_FILE.read_text() if INTERESTS_FILE.is_file() else ""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    return "; ".join(lines)[:1500]


class ModelError(RuntimeError):
    """The model gave no usable answer for a photo."""


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json(path: Path, data) -> None:
    """Write in one step, so that a reader (the live page) never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- the model
def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not key and sys.platform == "darwin":
        try:
            found = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN_ITEM, "-w"],
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            key = found.stdout.strip() if found.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            key = ""
    if not key:
        raise SystemExit(
            "No API key found. Either store it in the keychain (asks for the key without showing it):\n"
            f"  security add-generic-password -s {KEYCHAIN_ITEM} -a \"$USER\" -w\n"
            "or set it for this terminal:  export GEMINI_API_KEY=...")
    return key


def error_text(raw: bytes) -> str:
    """The message of an API error response ({"error": {"code", "message", "status"}})."""
    try:
        err = json.loads(raw.decode(errors="replace")).get("error", {})
        return f"{err.get('status', '')} {err.get('message', '')}".strip() or raw.decode(errors="replace")[:200]
    except (ValueError, AttributeError):
        return raw.decode(errors="replace")[:200]


def call_model(parts: list[dict], schema: dict, key: str, model: str, thinking: str) -> tuple[dict, dict]:
    """One request to the model: `parts` in, JSON of the shape `schema` out. Returns (answer, token usage)."""
    body = json.dumps({
        "model": model,
        "input": parts,
        "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
        "generation_config": {"thinking_level": thinking},
        "store": False,  # nothing of the feed is kept on the server for later retrieval
    }).encode()
    headers = {"x-goog-api-key": key, "Content-Type": "application/json", "Api-Revision": API_REVISION}
    answer, problem = None, ""
    for wait in (*RETRY_WAIT_S, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(API_URL, data=body, headers=headers, method="POST"),
                                        timeout=TIMEOUT_S) as r:
                answer = json.loads(r.read().decode())
            break
        except urllib.error.HTTPError as e:
            problem = f"HTTP {e.code}: {error_text(e.read())}"
            if e.code not in RETRY_ON:
                raise ModelError(problem.replace(key, "***")) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            problem = f"no usable answer ({getattr(e, 'reason', e)})"
        if wait is None:
            raise ModelError(problem.replace(key, "***"))
        time.sleep(wait)
    if answer.get("status") != "completed":
        raise ModelError(f"answer not completed (status {answer.get('status')})")
    text = "".join(item.get("text", "") for step in answer.get("steps", []) if step.get("type") == "model_output"
                   for item in step.get("content", []) if item.get("type") == "text")
    try:
        parsed = json.loads(text)
    except ValueError:
        raise ModelError(f"the answer is not JSON: {text[:120]!r}") from None
    if not isinstance(parsed, dict):
        raise ModelError(f"the answer does not have the required form: {text[:120]!r}")
    return parsed, answer.get("usage", {})


def ask_model(jpeg: bytes, key: str, model: str, resolution: str, thinking: str,
              interests: str = "", lang: str = "en") -> tuple[dict, dict]:
    """Send one photo; return (the posts the model sees, token usage). With `interests`, every post is judged too."""
    prompt = PROMPT + (INTEREST_RULES.format(interests=interests, language=LANGUAGES.get(lang, "English")) if interests else "")
    answer, usage = call_model([  # the docs: with a single image, the text goes first
        {"type": "text", "text": prompt},
        {"type": "image", "data": base64.b64encode(jpeg).decode(), "mime_type": "image/jpeg", "resolution": resolution},
    ], schema(bool(interests)), key, model, thinking)
    if not isinstance(answer.get("posts"), list):
        raise ModelError(f"the answer does not have the required form: {str(answer)[:120]!r}")
    return answer, usage


def tidy(text: str) -> str:
    """One line, without the "Show more" button that ends a shortened post on screen."""
    return re.sub(r"\s*(?:(?:\.\.\.|…)\s*Show(?: more)?|Show more)$", "…", " ".join(str(text or "").split()))


def clean(answer: dict) -> dict:
    """The model's answer with every field present and tidy."""
    posts = []
    for raw in answer["posts"]:
        if not isinstance(raw, dict):
            continue
        post = {name: tidy(raw.get(name)) for name in POST_FIELDS}
        post["handle"] = post["handle"].lstrip("@").rstrip(".…")
        post["media"] = raw.get("media") if raw.get("media") in ("image", "video", "link") else "none"
        post["ad"] = bool(raw.get("ad"))
        post["cut"] = raw.get("cut") if raw.get("cut") in ("top", "bottom") else "none"
        try:
            post["interest"] = round(min(1.0, max(0.0, float(raw.get("interest", 0.0)))), 2)
        except (TypeError, ValueError):
            post["interest"] = 0.0
        post["reason"] = " ".join(str(raw.get("reason") or "").split())[:120]
        posts.append(post)
    return {"screen": "other" if answer.get("screen") == "other" else "feed", "posts": posts}


def lies_sideways(path: Path, rotate: int) -> bool:
    """A phone in a wide picture is a phone on its side: the model reads upright text much better."""
    import cv2

    img = cv2.imread(str(path))
    return img is not None and (img.shape[1] > img.shape[0]) == (rotate in (0, 180))


def load_jpeg(path: Path, rotate: int) -> bytes:
    """The photo as JPEG bytes, upright. A JPEG that needs no turning goes out as it is on disk."""
    if rotate == 0 and path.suffix.lower() in (".jpg", ".jpeg"):
        return path.read_bytes()
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise ModelError(f"{path.name} cannot be read as an image")
    if rotate:
        img = cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate])
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def read_photo(path: Path, key: str, args) -> dict:
    """What the model reads in one photo, with how long it took and what it used."""
    t0 = time.perf_counter()
    answer, usage = ask_model(load_jpeg(path, args.rotate), key, args.model, args.resolution, args.thinking,
                              interests_of(args), getattr(args, "lang", "en"))
    return {"photo": path.name, **settings(args), "seconds": round(time.perf_counter() - t0, 1),
            "tokens_in": int(usage.get("total_input_tokens", 0)),
            "tokens_out": int(usage.get("total_output_tokens", 0)) + int(usage.get("total_thought_tokens", 0)),
            **clean(answer)}


def interests_of(args) -> str:
    """The interests this call judges posts by (read once per call and kept on `args`)."""
    if not hasattr(args, "interests_text"):
        args.interests_text = load_interests(getattr(args, "interests", None))
    return args.interests_text


def settings(args) -> dict:
    """What a stored answer depends on. An answer stored with other settings is read again."""
    judged = interests_of(args)
    return {"model": args.model, "resolution": args.resolution, "thinking": args.thinking, "rotate": args.rotate,
            "prompt_version": PROMPT_VERSION,
            "interests": hashlib.sha1(f"{getattr(args, 'lang', 'en')}:{judged}".encode()).hexdigest()[:8] if judged else ""}


def stored(photo: Path, args):
    """The stored answer for this photo if it was made with the current settings, else None."""
    path = photo.with_suffix(".json")
    if not path.exists():
        return None
    if args.fresh and path.stat().st_mtime < args.started:  # --fresh: only answers from this very call count
        return None
    try:
        data = json.loads(path.read_text())
    except ValueError:
        return None
    return data if all(data.get(k) == v for k, v in settings(args).items()) else None


# ----------------------------------------------------------------------------- merging
def norm(text: str) -> str:
    """Letters and digits only, lower case: what two readings of the same text have in common."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def alike(a: str, b: str) -> float:
    # autojunk off: from 200 characters on, difflib otherwise takes every frequent letter for noise, and two readings
    # of one long post come out as 0.1 to 0.5 alike instead of 0.9 (seen on unfolded posts: they stood in the list twice)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def same_author(a: dict, b: dict) -> bool:
    """False only if both posts name an author and the names differ."""
    for field in ("handle", "author"):
        x, y = norm(a[field]), norm(b[field])
        if x and y:
            # a handle is often cut short on screen ("longhandle..."): the shorter one must be the start of the longer.
            # Or its end, from four letters on: the stylus hides the beginning of a line ("andle" for "longhandle").
            short, long = sorted((x, y), key=len)
            return alike(x, y) >= 0.75 or long.startswith(short) or (len(short) >= 4 and long.endswith(short))
    return True


def same_post(a: dict, b: dict) -> bool:
    """Two readings of one post: once whole and once cut off, or read slightly differently."""
    if not same_author(a, b):
        return False
    ta, tb = norm(a["text"]), norm(b["text"])
    if ta and tb:
        short, long = sorted((ta, tb), key=len)
        if alike(ta, tb) >= 0.8:
            return True
        if len(short) < 12:
            # A word or two only. The same post if this is the cut-off reading and the longer text begins (or ends)
            # with exactly these words, under the same handle: the last line of a post at the lower edge of a photo.
            cut_one = a if ta == short else b
            return (cut_one["cut"] != "none" and len(short) >= 4 and (long.startswith(short) or long.endswith(short))
                    and bool(norm(a["handle"])) and bool(norm(b["handle"])))
        # a post cut off at the bottom shows the beginning of its text, one cut off at the top the end
        return alike(short, long[:len(short)]) >= 0.8 or alike(short, long[-len(short):]) >= 0.8
    if ta or tb:  # one reading has text, the other none: a post cut off at the bottom may show only its author line
        cut_one = a if not ta else b
        return cut_one["cut"] == "bottom" and bool(norm(a["handle"] or a["author"])) and bool(norm(b["handle"] or b["author"]))
    # no text at all (a picture only): same named author, same quoted post, same age
    named = bool(norm(a["handle"] or a["author"])) and bool(norm(b["handle"] or b["author"]))
    qa, qb = norm(a["quoted_text"]), norm(b["quoted_text"])
    return named and norm(a["age"]) == norm(b["age"]) and (alike(qa, qb) >= 0.8 if qa and qb else qa == qb)


def is_quote_of(post: dict, seen: dict) -> bool:
    """`seen` is the post quoted inside `post`, read as a post of its own because its parent was cut off above it."""
    qt, st = norm(post["quoted_text"]), norm(seen["text"])
    if not qt or not st:
        return False
    qa, sa = norm(post["quoted_author"]), norm(seen["author"])
    if qa and sa and alike(qa, sa) < 0.6:
        return False
    short, long = sorted((qt, st), key=len)
    return alike(qt, st) >= 0.8 or (len(short) >= 12 and alike(short, long[:len(short)]) >= 0.8)


def best_text(texts: list[str]) -> str:
    """One text from several readings of it: a whole one, and among those the one the others agree with most.

    The stylus hides the start of a few lines in every photo and the screen edge cuts posts off, so
    any single reading may lack something; what is lost is lost at a different place each time.
    """
    texts = [t for t in texts if t]
    if not texts:
        return ""
    longest = max(len(norm(t)) for t in texts)
    whole = [t for t in texts if len(norm(t)) >= 0.9 * longest]
    return max(whole, key=lambda t: (sum(alike(norm(t), norm(o)) for o in whole), -t.count("[?]"), len(norm(t))))


def best_name(versions: list[dict], field: str) -> str:
    """A name from several readings: the one read most often, else the longest (the stylus and the edge of
    the screen only ever take letters away), and between equals the one from a post that was whole."""
    seen = [(v[field], v["cut"] == "none") for v in versions if v[field]]
    if not seen:
        return ""
    count = collections.Counter(norm(name) for name, _ in seen)
    return max(seen, key=lambda nw: (count[norm(nw[0])], len(norm(nw[0])), nw[1]))[0]


def resolve(versions: list[dict]) -> dict:
    """One post from all the readings of it."""
    media = [v["media"] for v in versions if v["media"] != "none"]
    # how interesting it is: as judged in the reading that saw most of the post
    judge = max([v for v in versions if v["cut"] == "none"] or versions,
                key=lambda v: len(norm(v["text"])) + len(norm(v["quoted_text"])))
    return {
        "author": best_name(versions, "author"),
        "handle": best_name(versions, "handle"),
        "age": next((v["age"] for v in versions if v["age"]), ""),
        "text": best_text([v["text"] for v in versions]),
        "quoted_author": best_name(versions, "quoted_author"),
        "quoted_text": best_text([v["quoted_text"] for v in versions]),
        "media": max(set(media), key=media.count) if media else "none",
        "ad": any(v["ad"] for v in versions),  # the label is not in view in every photo
        "cut": "none" if any(v["cut"] == "none" for v in versions) else versions[-1]["cut"],
        "interest": judge.get("interest", 0.0),
        "reason": judge.get("reason", ""),
        "liked": "",
        "photos": sorted({v["photo"] for v in versions}),
        "_versions": versions,
    }


def photo_number(reading: dict, index: int) -> int:
    """The number in the photo's file name (003.jpg -> 3); the position in the list if there is none.
    wake.py strings the blocks of a night together and counts the photos through: it gives "number" itself."""
    if isinstance(reading.get("number"), int):
        return reading["number"]
    name = str(reading.get("photo", ""))[:3]
    return int(name) if name.isdigit() else index


def merge(readings: list[dict], actions: dict | None = None) -> list[dict]:
    """Every post once, in feed order. `readings`: the per-photo answers, in the order the photos were taken.

    `actions`: what scroll.py did in this run (its actions.json). A post it liked carries "liked": "like",
    one it only hovered over in rehearsal "probe".
    """
    posts: list[dict] = []
    away = 0  # photos that showed no feed. The window does not count them: after an excursion into an opened
    #           post and back, the feed stands where it stood, however many photos the excursion took.
    for index, reading in enumerate(readings):
        number = photo_number(reading, index)
        other = reading.get("screen") == "other"
        away += other
        feed = number - away
        for place, seen in enumerate(reading["posts"]):
            seen = {**seen, "text": tidy(seen["text"]), "quoted_text": tidy(seen["quoted_text"]), "photo": number, "index": place}
            for i in range(len(posts) - 1, max(-1, len(posts) - 41), -1):
                if posts[i]["_feed"] < feed - WINDOW:
                    continue
                # also against each earlier reading of the post: once "Show more" has shown the whole text, a
                # shortened view of it cut off at the top is the middle of that text, not its end
                if same_post(posts[i], seen) or (norm(seen["text"]) and any(
                        norm(v["text"]) and same_post(v, seen) for v in posts[i]["_versions"])):
                    # an opened post is not part of the feed: it adds no post, but it shows one in full
                    posts[i] = {**resolve(posts[i]["_versions"] + [seen]), "_feed": posts[i]["_feed"] if other else feed}
                    break
                if not other and is_quote_of(posts[i], seen):  # one more reading of the quoted part, nothing else
                    blank = {**{f: "" for f in POST_FIELDS}, "media": "none", "ad": False, "cut": posts[i]["cut"]}
                    posts[i] = {**resolve(posts[i]["_versions"] + [
                        {**blank, "quoted_author": seen["author"], "quoted_text": seen["text"], "photo": number}]), "_feed": feed}
                    break
            else:
                if not other and (seen["author"] or seen["handle"]):  # a nameless scrap that matches nothing is not a post
                    posts.append({**resolve([seen]), "_feed": feed})
    for like in (actions or {}).get("likes", []):
        for post in posts:
            if any(v["photo"] == like.get("photo") and v.get("index") == like.get("index") for v in post["_versions"]):
                post["liked"] = "like" if like.get("mode") == "like" else "probe"
                break
    return [{k: v for k, v in post.items() if not k.startswith("_")} for post in posts]


# ----------------------------------------------------------------------------- output
def line(n: int, post: dict) -> str:
    who = f"@{post['handle']}" if post["handle"] else post["author"] or "?"
    marks = "".join([" [ad]" if post["ad"] else "", f" [{post['media']}]" if post["media"] != "none" else "",
                     " [cut off]" if post["cut"] != "none" else "",
                     f" [interest {post['interest']:.2f}: {post['reason']}]" if post.get("interest", 0) >= 0.5 else "",
                     {"like": " [♥ liked]", "probe": " [♥ rehearsal]"}.get(post.get("liked", ""), "")])
    text = post["text"] or ("» " + post["quoted_text"] if post["quoted_text"] else "")
    text = text if len(text) <= 110 else text[:107] + "..."
    return f"{n:3d}  {who[:22]:22s} {post['age'][:6]:6s} {text}{marks}"


def cost(readings: list[dict], model: str) -> str:
    tin, tout = sum(r.get("tokens_in", 0) for r in readings), sum(r.get("tokens_out", 0) for r in readings)
    price = PRICE_PER_MTOK.get(model)
    usd = f", about {(tin * price[0] + tout * price[1]) / 1e6:.3f} USD at list price" if price else ""
    return f"{tin} tokens in, {tout} out{usd}"


def load_actions(folder: Path) -> dict:
    """What scroll.py did in this run; {} if it was not scroll.py, or the file is being written right now."""
    try:
        return json.loads((folder / "actions.json").read_text())
    except (OSError, ValueError):
        return {}


def save(folder: Path, readings: list[dict], total: int) -> list[dict]:
    posts = merge(readings, load_actions(folder))
    write_json(folder / "tweets.json", {
        "run": folder.name, "updated": datetime.now().isoformat(timespec="seconds"),
        "photos_read": len(readings), "photos": total, "posts": posts,
    })
    return posts


def warn_sideways(photo: Path, args) -> None:
    if lies_sideways(photo, args.rotate):
        print("Note: the photos are wider than high, so the iPhone probably lies sideways in them. The model reads an "
              "upright picture much better: pass --rotate 90 (or 270), here or already to swipe.py.")


def photos_of(folder: Path) -> list[Path]:
    return sorted(folder.glob(PHOTO_GLOB))


def runs() -> list[Path]:
    return sorted(p for p in OUT_DIR.glob("swipe_test_*") if p.is_dir())


def recording(folder: Path) -> bool:
    """swipe.py is still taking photos here: no summary.json yet, and something changed within the last minute."""
    if (folder / "summary.json").exists():
        return False
    changed = max([folder.stat().st_mtime, *(f.stat().st_mtime for f in folder.glob(PHOTO_GLOB))])
    return time.time() - changed < STALE_S


# ----------------------------------------------------------------------------- modes
def read_run(folder: Path, args) -> None:
    photos = photos_of(folder)
    if not photos:
        raise SystemExit(f"No photos in {rel(folder)} (expected 000.jpg, 001.jpg, ...).")
    key = api_key()
    warn_sideways(photos[0], args)
    answers = {p: stored(p, args) for p in photos}
    todo = [p for p in photos if answers[p] is None]
    print(f"{rel(folder)}: {len(photos)} photos, {len(todo)} of them still to read ({args.model}).")
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        jobs = {pool.submit(read_photo, p, key, args): p for p in todo}
        for job in concurrent.futures.as_completed(jobs):
            photo = jobs[job]
            try:
                answers[photo] = job.result()
            except ModelError as e:
                failed.append(photo.name)
                print(f"  {photo.name}: not read - {e}")
                continue
            write_json(photo.with_suffix(".json"), answers[photo])
            a = answers[photo]
            print(f"  {photo.name}: {len(a['posts'])} posts in {a['seconds']:.1f} s"
                  + ("" if a["screen"] == "feed" else "   (does not show a feed)"), flush=True)
    readings = [answers[p] for p in photos if answers[p] is not None]
    posts = save(folder, readings, len(photos))
    print()
    for n, post in enumerate(posts, 1):
        print(line(n, post))
    seen = sum(len(r["posts"]) for r in readings)
    print(f"\n{len(posts)} posts from {len(readings)} photos ({seen} readings, the rest were duplicates). {cost(readings, args.model)}.")
    if failed:
        print(f"Not read: {', '.join(failed)}. Another call retries only these.")
    print(f"List: {rel(folder / 'tweets.json')}")


def watch(args) -> None:
    """Read the photos of a run while it is being recorded. A run is over once its summary.json exists."""
    key = api_key()
    if not args.folder:
        print("Waiting for the next run of swipe.py ... (Ctrl+C to quit)", flush=True)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel)
    folder, answers, jobs, failed, posts, printed, merged, acted = None, {}, {}, set(), [], 0, 0, 0.0
    while True:
        current = args.folder or folder
        if not args.folder and runs() and runs()[-1] != folder and recording(runs()[-1]):
            current = runs()[-1]  # a run that is being recorded right now; older or broken-off ones are left alone
        if current is not None and current != folder:
            folder, answers, jobs, failed, posts, printed, merged, acted = current, {}, {}, set(), [], 0, 0, 0.0
            print(f"\nFollowing {rel(folder)}", flush=True)
        if folder is None:
            time.sleep(0.3)
            continue
        photos = photos_of(folder)
        for p in photos:
            if p in answers or p in jobs or p.name in failed or time.time() - p.stat().st_mtime < SETTLE_S:
                continue
            if not answers and not jobs and not failed:
                warn_sideways(p, args)
            answer = stored(p, args)
            if answer is not None:
                answers[p] = answer
            else:
                jobs[p] = pool.submit(read_photo, p, key, args)
        for p, job in list(jobs.items()):
            if job.done():
                del jobs[p]
                try:
                    answers[p] = job.result()
                    write_json(p.with_suffix(".json"), answers[p])
                except ModelError as e:
                    failed.add(p.name)
                    print(f"  {p.name}: not read - {e}", flush=True)
        # merge only up to the first photo still being read: the list then only ever grows at its end
        readings = []
        for p in photos:
            if p in answers:
                readings.append(answers[p])
            elif p.name not in failed:
                break
        try:
            acted_now = (folder / "actions.json").stat().st_mtime
        except OSError:
            acted_now = 0.0
        if len(readings) != merged or acted_now != acted:  # a new reading, or scroll.py has liked something
            for reading in readings[merged:]:
                if reading["screen"] == "other":
                    print(f"  {reading['photo']}: does not show a feed", flush=True)
            merged, acted = len(readings), acted_now
            posts = save(folder, readings, len(photos))
        over = (folder / "summary.json").exists() and not jobs and len(answers) + len(failed) >= len(photos_of(folder))
        # a post cut off at the edge is printed once the next photo has completed it (or has moved past it)
        last = photo_number(readings[-1], len(readings) - 1) if readings else -1
        while printed < len(posts) and (over or posts[printed]["cut"] == "none" or posts[printed]["photos"][-1] < last):
            print(line(printed + 1, posts[printed]), flush=True)
            printed += 1
        if over:
            print(f"\nRun finished: {len(posts)} posts from {len(readings)} photos. {cost(readings, args.model)}.")
            if failed:
                print(f"Not read: {', '.join(sorted(failed))}.")
            print(f"List: {rel(folder / 'tweets.json')}", flush=True)
            return
        time.sleep(0.3)


def one_photo(path: Path, args) -> None:
    warn_sideways(path, args)
    reading = read_photo(path, api_key(), args)
    print(f"{path.name}: {'Feed' if reading['screen'] == 'feed' else 'no feed'}, {len(reading['posts'])} posts, "
          f"{reading['seconds']:.1f} s, {cost([reading], args.model)}\n")
    for n, post in enumerate(reading["posts"], 1):
        print(line(n, post))
        if post["quoted_text"] and post["text"]:
            print(f"{'':35s}» {post['quoted_author']}: {post['quoted_text'][:100]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", nargs="?", help="Folder of a run or a single photo (default: the newest run)")
    p.add_argument("--watch", action="store_true", help="Follow a running test and read every new photo")
    p.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270),
                   help="Turn the photo clockwise before reading (photos from swipe.py --rotate are already upright)")
    p.add_argument("--model", default=MODEL, help=f"Model (default {MODEL})")
    p.add_argument("--resolution", default="high", choices=("low", "medium", "high", "ultra_high"),
                   help="How finely the model looks at the photo (default high; ultra_high costs twice as many tokens)")
    p.add_argument("--thinking", default="low", choices=("low", "medium", "high", "xhigh"),
                   help="How long the model thinks (default low: the fastest)")
    p.add_argument("--parallel", type=int, default=3, help="Read this many photos at the same time (default 3)")
    p.add_argument("--fresh", action="store_true", help="Do not use stored answers, read everything again")
    p.add_argument("--interests", default=None, metavar="TEXT|FILE",
                   help=f"What interests the owner, as text or as a file (default: {rel(INTERESTS_FILE)}, if it exists)")
    p.add_argument("--lang", default="en", choices=sorted(LANGUAGES), help="Language of the reasons (default en)")
    args = p.parse_args()
    args.started = time.time()
    target = Path(args.target) if args.target else None
    args.folder = target if target and target.is_dir() else None
    try:
        if target and target.is_file():
            one_photo(target, args)
        elif args.watch:
            watch(args)
        else:
            if target and not target.is_dir():
                raise SystemExit(f"{target} does not exist.")
            if not target and not runs():
                raise SystemExit(f"No run in {rel(OUT_DIR)}. Take photos first: tools/swipe.py run --camera")
            read_run(target or runs()[-1], args)
    except ModelError as e:
        raise SystemExit(f"Not read: {e}") from None
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
        os._exit(130)  # do not wait for requests that are still under way


if __name__ == "__main__":
    main()
