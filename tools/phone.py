"""The page on the phone, and what it reports back: one small server between the iPhone and the tools.

The phone opens a page from this computer. The page shows whatever scene a tool asks for (the measuring
sheet with its rings, a plain sheet, a dot pattern for the camera, a feed built like the X app) and reports
every touch, every scroll step and what its own buttons did, stamped with its own clock. A tool therefore
knows what the glass felt when the arm did something: where a tap landed, how far a swipe scrolled, whether
the feed kept gliding after the stylus left.

    python tools/phone.py serve        # runs until Ctrl+C and prints the address for the phone
    python tools/phone.py state        # is the page open, which scene, how large
    python tools/phone.py watch        # print touches as they arrive

Only the page and the phone's reports are reachable from the local network. Everything a tool uses
(/state, /events, /want, /clear, /layout) answers this computer alone.

While a server runs, every tool talks to it (Link). A tool that finds none starts one for its own run
(Sheet does that), so nothing has to be started by hand first.
"""

import argparse
import hashlib
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).resolve().parent / "phone_page.html"
PORT = 8767
KEEP_EVENTS = 40000     # the newest reports kept in memory
ALIVE_S = 2.5           # the page counts as open if it called within this time
SIGNATURE = "so101-phone"
LOCAL = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
SCENES = ("rings", "blank", "grid", "feed")


def page_version() -> str:
    """Changes whenever the page file does: an open page reloads itself when it sees another version."""
    return hashlib.sha1(PAGE.read_bytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------- server
class Server:
    """Serves the page, collects its reports, hands them to the tools."""

    def __init__(self, port: int = PORT):
        self.port = port
        self.cond = threading.Condition()
        self.events: list[dict] = []
        self.next_id = 1
        self.alive = 0.0            # when the page last called (this computer's clock)
        self.page: dict = {}        # what the page said about itself in its last call
        self.offset_ms = None       # page clock + offset = this computer's clock (smallest delay seen)
        self.offsets: list[float] = []
        self.clear_n = 0            # the page wipes its marks whenever this number changes
        self.want = {"serial": 0, "scene": "rings", "args": {}}
        self.layout: dict | None = None
        self.httpd = None

    # -- what the phone sends
    def sync(self, body: dict) -> dict:
        now = time.time()
        with self.cond:
            self.alive = now
            sent = body.get("sent")
            if isinstance(sent, (int, float)):
                self.offsets.append(now * 1000.0 - float(sent))
                del self.offsets[:-300]
                self.offset_ms = min(self.offsets)
            self.page = {k: body.get(k) for k in ("scene", "serial", "cleared", "visible", "geometry", "version", "view")}
            offset = self.offset_ms or 0.0
            for raw in body.get("events", [])[:2000]:
                if not isinstance(raw, dict):
                    continue
                event = dict(raw)
                t = event.get("t")
                event["t"] = (float(t) + offset) / 1000.0 if isinstance(t, (int, float)) else now
                event["got"] = now
                event["id"] = self.next_id
                self.next_id += 1
                self.events.append(event)
            del self.events[:-KEEP_EVENTS]
            if isinstance(body.get("layout"), dict):
                self.layout = dict(body["layout"], got=now,
                                   t=(float(body["layout"].get("t", 0)) + offset) / 1000.0)
            self.cond.notify_all()
            return {"version": page_version(), "clear": self.clear_n, "want": self.want, "now": now * 1000.0}

    # -- what the tools ask
    def state(self) -> dict:
        now = time.time()
        with self.cond:
            return {"signature": SIGNATURE, "connected": now - self.alive < ALIVE_S, "silent_s": round(now - self.alive, 2),
                    "page": self.page, "want": self.want, "clear": self.clear_n, "last": self.next_id - 1,
                    "offset_ms": self.offset_ms, "layout_t": self.layout["t"] if self.layout else None,
                    "version": page_version(), "now": now}

    def events_after(self, after: int, wait: float) -> dict:
        t_end = time.time() + wait
        with self.cond:
            while True:
                found = [e for e in self.events if e["id"] > after]
                left = t_end - time.time()
                if found or left <= 0:
                    return {"events": found, "last": self.next_id - 1}
                self.cond.wait(left)

    def set_want(self, scene: str, args: dict) -> dict:
        if scene not in SCENES:
            raise ValueError(f"Unknown scene: {scene}")
        with self.cond:
            self.want = {"serial": self.want["serial"] + 1, "scene": scene, "args": args}
            return self.want

    def clear(self) -> int:
        with self.cond:
            self.clear_n += 1
            return self.clear_n

    # -- http
    def start(self) -> "Server":
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def send(self, code: int, body, kind: str = "application/json"):
                if not isinstance(body, bytes):
                    body = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def body(self, limit: int = 2_000_000):
                size = int(self.headers.get("Content-Length", 0))
                if size > limit:
                    raise ValueError("too large")
                return json.loads(self.rfile.read(size) or b"{}")

            def local(self) -> bool:
                return self.client_address[0] in LOCAL

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if url.path == "/":
                    return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/alive":  # the page of the earlier server: tell it there is a new one to load
                    return self.send(200, {"clear": 0, "version": page_version()})
                if not self.local():
                    return self.send(404, b"", "text/plain")
                try:
                    if url.path == "/state":
                        return self.send(200, server.state())
                    if url.path == "/events":
                        after = int(query.get("after", ["0"])[0])
                        wait = min(30.0, float(query.get("wait", ["0"])[0]))
                        return self.send(200, server.events_after(after, wait))
                    if url.path == "/layout":
                        with server.cond:
                            return self.send(200, server.layout or {})
                except ValueError:
                    return self.send(400, b"", "text/plain")
                self.send(404, b"", "text/plain")

            def do_POST(self):
                path = urlparse(self.path).path
                try:
                    if path == "/sync":
                        return self.send(200, server.sync(self.body()))
                    if not self.local():
                        return self.send(404, b"", "text/plain")
                    if path == "/want":
                        body = self.body()
                        return self.send(200, server.set_want(str(body.get("scene")), dict(body.get("args") or {})))
                    if path == "/clear":
                        self.body()
                        return self.send(200, {"clear": server.clear()})
                except (ValueError, TypeError, KeyError) as e:
                    return self.send(400, str(e).encode(), "text/plain; charset=utf-8")
                self.send(404, b"", "text/plain")

        try:
            self.httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        except OSError as e:
            raise SystemExit(f"Port {self.port} is in use ({e}). Choose another one with --port.") from None
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def addresses(port: int) -> list[str]:
    """The addresses under which the phone reaches this computer, most convenient first."""
    found = []
    for command in (["scutil", "--get", "LocalHostName"], ["ipconfig", "getifaddr", "en0"], ["ipconfig", "getifaddr", "en1"]):
        try:
            out = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        if out:
            found.append(f"http://{out}{'.local' if command[0] == 'scutil' else ''}:{port}")
    return found or [f"http://<address of this Mac>:{port}"]


# ----------------------------------------------------------------------------- what a tool uses
class NoPhone(RuntimeError):
    """The phone server does not answer."""


class Link:
    """A tool's line to the phone server on this computer."""

    def __init__(self, port: int = PORT):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"

    def _call(self, path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise NoPhone(f"The phone page refuses {path}: {e.code} {e.read().decode(errors='replace')}") from None
        except (OSError, ValueError) as e:
            raise NoPhone(f"The server of the phone page does not answer ({e}).") from None

    def running(self) -> bool:
        try:
            return self._call("/state", timeout=1.0).get("signature") == SIGNATURE
        except NoPhone:
            return False

    def state(self) -> dict:
        return self._call("/state")

    def connected(self) -> bool:
        return bool(self.state()["connected"])

    def visible(self) -> bool:
        """The page is open and in front: it calls, and it says it is visible."""
        s = self.state()
        return bool(s["connected"] and (s["page"] or {}).get("visible", True))

    def geometry(self) -> dict:
        return dict((self.state()["page"] or {}).get("geometry") or {})

    def last(self) -> int:
        return int(self.state()["last"])

    def events(self, after: int, wait: float = 0.0) -> list[dict]:
        return self._call(f"/events?after={after}&wait={wait:.2f}", timeout=wait + 5.0)["events"]

    def show(self, scene: str, timeout: float = 6.0, **args) -> bool:
        """Ask the page for a scene; True once the page says it shows it."""
        serial = self._call("/want", {"scene": scene, "args": args})["serial"]
        t_end = time.time() + timeout
        while time.time() < t_end:
            page = self.state()["page"] or {}
            if page.get("serial") == serial and page.get("scene") == scene:
                return True
            time.sleep(0.1)
        return False

    def clear(self, timeout: float = 4.0) -> bool:
        """Ask the page to wipe its marks; True once it says it has."""
        want = self._call("/clear", {})["clear"]
        t_end = time.time() + timeout
        while time.time() < t_end:
            if (self.state()["page"] or {}).get("cleared") == want:
                return True
            time.sleep(0.1)
        return False

    def layout(self) -> dict:
        return self._call("/layout")

    # -- touches
    def touches(self, after: int, wait: float = 0.0) -> list[dict]:
        return [e for e in self.events(after, wait) if e.get("k") in ("down", "move", "up", "cancel")]

    def strokes(self, after: int) -> list[list[dict]]:
        """The touches after `after`, grouped: every stroke runs from its 'down' to its 'up'."""
        out, current = [], None
        for e in self.touches(after):
            if e["k"] == "down":
                current = [e]
                out.append(current)
            elif current is not None:
                current.append(e)
                if e["k"] in ("up", "cancel"):
                    current = None
        return out

    def wait_stroke(self, after: int, timeout: float) -> list[dict] | None:
        """The first complete stroke (down ... up) reported after `after`, or None."""
        t_end = time.time() + timeout
        seen = after
        while True:
            done = [s for s in self.strokes(after) if s[-1]["k"] in ("up", "cancel")]
            if done:
                return done[0]
            left = t_end - time.time()
            if left <= 0:
                return None
            new = self.events(seen, min(left, 1.0))
            if new:
                seen = new[-1]["id"]


class Sheet:
    """The measuring sheet as tap_map.py uses it: the same calls as before, now through the phone server.

    start() uses the running server or, if there is none, starts one for this run.
    """

    def __init__(self, port: int = PORT, scene: str = "rings"):
        self.port, self.scene = port, scene
        self.link = Link(port)
        self.own: Server | None = None

    def start(self) -> "Sheet":
        if not self.link.running():
            self.own = Server(self.port).start()
        self.link._call("/want", {"scene": self.scene, "args": {}})
        return self

    def stop(self):
        if self.own:
            self.own.stop()
            self.own = None

    def addresses(self) -> list[str]:
        return addresses(self.port)

    def connected(self, within: float = ALIVE_S) -> bool:
        return self.link.state()["silent_s"] < within

    def wait_connected(self, stop=lambda: False):
        while not self.connected() and not stop():
            time.sleep(0.2)

    def clear(self, timeout: float = 4.0) -> bool:
        return self.link.clear(timeout)

    def _all(self) -> list[dict]:
        return [dict(e, kind=e["k"]) for e in self.link.touches(max(0, self.link.last() - 3000))]

    @property
    def touches(self) -> list[dict]:
        return self._all()

    def touched(self, since: float) -> dict | None:
        """The newest touch reported after `since` (this computer's clock), or None."""
        late = [t for t in self._all() if t["got"] >= since]
        return late[-1] if late else None

    def holding(self) -> dict | None:
        """Where the stylus rests on the glass right now, or None if it is up."""
        every = self._all()
        return every[-1] if every and every[-1]["kind"] not in ("up", "cancel") else None


# ----------------------------------------------------------------------------- commands
def serve(args):
    server = Server(args.port).start()
    print("Page for the iPhone (iPhone and Mac on the same Wi-Fi):")
    for address in addresses(args.port):
        print(f"    {address}")
    print("Ctrl+C to quit.", flush=True)
    was = None
    try:
        while True:
            s = server.state()
            now = (s["connected"], (s["page"] or {}).get("scene"))
            if now != was:
                g = (s["page"] or {}).get("geometry") or {}
                print(f"{time.strftime('%H:%M:%S')}  " + (f"page open, scene {now[1]}, {g.get('w')} x {g.get('h')} points"
                                                          if now[0] else "the page does not report"), flush=True)
                was = now
            time.sleep(0.5)
    except KeyboardInterrupt:
        print()
    finally:
        server.stop()


def show_state(args):
    print(json.dumps(Link(args.port).state(), indent=1, ensure_ascii=False))


def watch(args):
    link = Link(args.port)
    seen = link.last()
    print("Touches (Ctrl+C to quit):", flush=True)
    try:
        while True:
            for e in link.events(seen, 5.0):
                seen = e["id"]
                if e.get("k") in ("down", "up"):
                    print(f"  {e['k']:>4}  ({e['x']:6.1f}, {e['y']:6.1f})  {time.strftime('%H:%M:%S', time.localtime(e['t']))}"
                          f".{int(e['t'] % 1 * 1000):03d}", flush=True)
                elif e.get("k") not in ("move", "scroll"):
                    print(f"  {json.dumps({k: v for k, v in e.items() if k not in ('id', 'got')}, ensure_ascii=False)}", flush=True)
    except KeyboardInterrupt:
        print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("serve", "Serve the page until Ctrl+C"), ("state", "What the page reported last"),
                       ("watch", "Follow the touches")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--port", type=int, default=PORT)
    args = p.parse_args()
    try:
        {"serve": serve, "state": show_state, "watch": watch}[args.command](args)
    except NoPhone as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
