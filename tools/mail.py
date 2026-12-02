#!/usr/bin/env python3
"""The morning mail: a few sentences about what a run read, for the owner of the feed.

  ./venv_so101/bin/python tools/mail.py                         # the newest read run: write the mail, print it
  ./venv_so101/bin/python tools/mail.py outputs/swipe_test_...  # a certain run
  ./venv_so101/bin/python tools/mail.py --send                  # ... and send it

The text comes from the posts as read_feed.py merged them (tweets.json) and is kept in mail.json in the run
folder. Sending goes through Gmail with an app password that only the login keychain knows:

  security add-generic-password -s twitter-scrolling-mail -a <sender address> -w     (asks for the password, hidden)

MAIL_KEYCHAIN_ITEM names another keychain item.

Sender and recipient: --from / --to, or two lines "from: ..." and "to: ..." in gestures/mail.txt (personal, like
everything in gestures/, and not part of the repository).
"""
import argparse
import json
import os
import smtplib
import ssl
import subprocess
import sys
import time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_feed  # noqa: E402

KEYCHAIN_ITEM = os.environ.get("MAIL_KEYCHAIN_ITEM", "twitter-scrolling-mail")
ADDRESS_FILE = read_feed.ROOT / "gestures" / "mail.txt"
SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465
WORTH = 0.8          # a post the owner should look at: the same level from which the arm likes
NOISE = 0.2          # below this a post has nothing to do with the owner's interests
PROMPT = """A robot arm scrolled through its owner's X (Twitter) feed this morning and read every post, so that the owner
does not have to. You write the short email that the owner finds in the inbox afterwards.

The owner is interested in: {interests}

Write in {language}, in the first person, as the robot: casual and dry, like a text from a friend who knows the
owner's time is short. "TL" for the timeline is fine.
- subject: at most 8 words, no emoji.
- body: 3 or 4 short sentences, plain text, one paragraph. Start with a greeting ("Good morning!").
  First say honestly whether anything on the TL mattered today; if nothing did, say so plainly.
  Then point to at most two posts that are worth the owner's time ("Maybe check out ..."): name the author and
  what it is about. Choose only from posts with interest {worth} or more; if there is none, recommend nothing.
  Then one sentence with the numbers, exactly these and no others: I read {read} posts, {ads} of them were ads and
  {noise} had nothing to do with your interests (you may call those brainrot).
  End with a short sign-off. No hashtags, no emoji, no links, no bullet points.
- picks: the numbers of the posts you pointed to (an empty list if none).
Use only what the posts say. Do not invent posts, numbers or events.

Posts (number, author, interest from 0 to 1, text):
{posts}"""
SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "body": {"type": "string"},
        "picks": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["subject", "body", "picks"],
}


def newest_run() -> Path | None:
    return next((f for f in reversed(read_feed.runs()) if (f / "tweets.json").exists()), None)


def interest(post: dict) -> float:
    try:
        return float(post.get("interest") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def is_ad(post: dict) -> bool:
    return post.get("ad") in (True, "True", "true")


def counts(posts: list[dict]) -> dict:
    ads = sum(is_ad(p) for p in posts)
    rest = [p for p in posts if not is_ad(p)]
    return {"read": len(posts), "ads": ads, "worth": sum(interest(p) >= WORTH for p in rest),
            "noise": sum(interest(p) < NOISE for p in rest)}


def write(folder: Path, key: str, model: str = read_feed.MODEL, thinking: str = "low", lang: str = "en",
          interests: str | None = None) -> dict:
    """Have the mail written for the run in `folder`, keep it as mail.json there, and return it."""
    data = json.loads((folder / "tweets.json").read_text())
    posts = data.get("posts", [])
    if not posts:
        raise SystemExit(f"{read_feed.rel(folder)}: this run has no posts that were read.")
    n = counts(posts)
    listing = []
    for i, p in enumerate(posts, 1):
        quoted = f" [quotes {p.get('quoted_author')}: {str(p.get('quoted_text'))[:160]}]" if p.get("quoted_text") else ""
        listing.append(f"{i}. {p.get('author') or p.get('handle') or '?'}{' (ad)' if is_ad(p) else ''}, {interest(p):.2f}: "
                       f"{(p.get('text') or '(no text)')[:400]}{quoted}")
    prompt = PROMPT.format(interests=read_feed.load_interests(interests) or "(not given)", language=read_feed.LANGUAGES[lang],
                           worth=WORTH, read=n["read"], ads=n["ads"], noise=n["noise"], posts="\n".join(listing))
    t0 = time.perf_counter()
    answer, usage = read_feed.call_model([{"type": "text", "text": prompt}], SCHEMA, key, model, thinking)
    picks = [posts[i - 1] for i in answer.get("picks", []) if isinstance(i, int) and 1 <= i <= len(posts)]
    mail = {
        "run": folder.name, "written": datetime.now().isoformat(timespec="seconds"), "lang": lang,
        "subject": str(answer.get("subject", "")).strip(), "body": str(answer.get("body", "")).strip(),
        "picks": [{"author": p.get("author", ""), "handle": p.get("handle", ""), "interest": interest(p),
                   "text": (p.get("text") or "")[:200]} for p in picks],
        "counts": n, "seconds": round(time.perf_counter() - t0, 1),
        "tokens_in": int(usage.get("total_input_tokens", 0)),
        "tokens_out": int(usage.get("total_output_tokens", 0)) + int(usage.get("total_thought_tokens", 0)),
    }
    read_feed.write_json(folder / "mail.json", mail)
    return mail


def addresses(args) -> tuple[str, str]:
    found = {}
    if ADDRESS_FILE.is_file():
        for line in ADDRESS_FILE.read_text().splitlines():
            name, _, value = line.partition(":")
            if value.strip() and not line.lstrip().startswith("#"):
                found[name.strip().lower()] = value.strip()
    sender, to = args.sender or found.get("from", ""), args.to or found.get("to", "")
    if not sender or not to:
        raise SystemExit(f"Sender and recipient are missing: give --from and --to, or put two lines «from: ...» and «to: ...» "
                         f"into {read_feed.rel(ADDRESS_FILE)}.")
    return sender, to


def app_password(sender: str) -> str:
    try:
        found = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN_ITEM, "-a", sender, "-w"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        secret = found.stdout.strip() if found.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        secret = ""
    if not secret:
        raise SystemExit(
            f"No app password for {sender} in the keychain. Create one at Google under «App passwords» and store it "
            "(asks for it without showing it):\n"
            f"  security add-generic-password -s {KEYCHAIN_ITEM} -a {sender} -w")
    return secret.replace(" ", "")


def send(mail: dict, sender: str, to: str) -> None:
    message = EmailMessage()
    message["Subject"], message["From"], message["To"] = mail["subject"], sender, to
    message.set_content(mail["body"] + "\n")
    secret = app_password(sender)
    try:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context(), timeout=30) as server:
            server.login(sender, secret)
            server.send_message(message)
    except (smtplib.SMTPException, OSError) as e:
        raise SystemExit(f"The mail did not go out: {type(e).__name__}: {str(e).replace(secret, '***')[:200]}") from None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", help="Folder of the run (default: the newest one that was read)")
    p.add_argument("--lang", default="en", choices=sorted(read_feed.LANGUAGES), help="Language of the mail (default en)")
    p.add_argument("--again", action="store_true", help="Have it written again, even if the run already has a mail")
    p.add_argument("--send", action="store_true", help="Send the mail (Gmail, app password from the keychain)")
    p.add_argument("--from", dest="sender", default="", help="Sender (a Gmail address)")
    p.add_argument("--to", default="", help="Recipient")
    p.add_argument("--model", default=read_feed.MODEL, help=f"Model (default {read_feed.MODEL})")
    p.add_argument("--thinking", default="low", choices=("low", "medium", "high", "xhigh"))
    p.add_argument("--interests", default=None, metavar="TEXT|FILE", help="As in read_feed.py")
    args = p.parse_args()
    folder = Path(args.folder) if args.folder else newest_run()
    if folder is None or not (folder / "tweets.json").exists():
        raise SystemExit("No run that was read found (tweets.json is missing).")
    path = folder / "mail.json"
    if path.exists() and not args.again and json.loads(path.read_text()).get("lang") == args.lang:
        mail = json.loads(path.read_text())
    else:
        try:
            mail = write(folder, read_feed.api_key(), args.model, args.thinking, args.lang, args.interests)
        except read_feed.ModelError as e:
            raise SystemExit(f"Mail not received: {e}") from None
    n = mail["counts"]
    print(f"{read_feed.rel(folder)}: {n['read']} posts, {n['ads']} of them ads, {n['worth']} at interest {WORTH:g} or more, "
          f"{n['noise']} unrelated.\n")
    print(f"Subject: {mail['subject']}\n\n{mail['body']}\n")
    if args.send:
        sender, to = addresses(args)
        send(mail, sender, to)
        print(f"Sent from {sender} to {to}.")
    else:
        print(f"Saved in {read_feed.rel(path)}. To send it: --send")


if __name__ == "__main__":
    main()
