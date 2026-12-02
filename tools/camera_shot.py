"""Take a full-resolution photo with the USB camera, with a live sharpness meter for aiming and focusing.

Answers one question before anything is built on it: is the text on the phone readable from the
planned camera position? tools/swipe.py uses the same camera code for the photo after every swipe.

Frames come from ffmpeg, which switches the camera to one of its real modes. OpenCV on macOS
instead scales whatever the camera delivers to the size you ask for, so a 720p camera would
"deliver" 1920x1080 without complaint. `--opencv N` stays as a fallback if ffmpeg cannot open the camera.

Usage:
    python tools/camera_shot.py                  # photo in the camera's largest mode -> outputs/camera/
    python tools/camera_shot.py --live 30        # 30 s sharpness meter first (aim, turn the lens)
    python tools/camera_shot.py --rotate 90      # turn the saved picture (camera mounted sideways)
    python tools/camera_shot.py --camera NexiGo  # pick by name when several USB cameras are attached
    python tools/camera_shot.py --list           # USB cameras and their modes
    python tools/camera_shot.py --serve          # camera service: own the camera, hand frames to the other tools

The default camera is the first USB camera, never the MacBook's or the iPhone's own: opening the
iPhone's Continuity Camera would switch the phone into camera mode.

macOS grants the camera per application. A tool started by a program without that grant (an editor, an
assistant) gets no picture. `--serve` runs in a terminal that has the grant and hands frames to every other
tool on this computer: while it runs, open_camera() uses it automatically (CAMERA_URL=off prevents that).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "camera"
WARMUP_S = 1.5         # exposure, white balance and autofocus settle before the first photo
START_TIMEOUT_S = 10.0  # camera start, including the macOS permission question the first time
OUT_FPS = 10           # frames per second handed to Python; photos need no more
ROTATIONS = (0, 90, 180, 270)
SERVE_PORT = 8768      # the camera service listens here, on this computer only
# ffmpeg must never get the terminal as its input (hence also stdin=DEVNULL at every call): it
# would switch the terminal to single-key mode and swallow the keys, and a prompt that waits for
# Enter while the camera runs, as in swipe.py, would then wait forever.
FFMPEG = ("ffmpeg", "-nostdin", "-hide_banner")
MODE_RE = re.compile(r"(\d+)x(\d+)@\[\s*[\d.]+\s+([\d.]+)\s*\]fps")


def parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


# ----------------------------------------------------------------------------- which camera
def system_cameras() -> list[dict]:
    """Cameras macOS knows. USB cameras are the ones whose model id starts with 'UVC Camera'."""
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15,
        ).stdout
        cams = json.loads(out).get("SPCameraDataType", [])
    except Exception:
        return []
    return [
        {"name": c.get("_name", "").strip(), "id": c.get("spcamera_unique-id", ""),
         "usb": c.get("spcamera_model-id", "").startswith("UVC Camera")}
        for c in cams
    ]


def pick_camera(wanted: str | None) -> str:
    cams = system_cameras()
    attached = ", ".join(c["name"] for c in cams) or "none"
    if wanted:
        hits = [c for c in cams if wanted.lower() in c["name"].lower()]
        if not hits:
            raise SystemExit(f"No camera with '{wanted}' in its name. Attached: {attached}")
        return hits[0]["name"]
    usb = [c for c in cams if c["usb"]]
    if not usb:
        raise SystemExit(f"No USB camera found. Attached: {attached}")
    if len(usb) > 1:
        print(f"Several USB cameras, taking '{usb[0]['name']}'. Pick another one with --camera NAME.")
    return usb[0]["name"]


def parse_modes(ffmpeg_stderr: str) -> list[tuple[int, int, float]]:
    """(width, height, highest frame rate) for every mode in ffmpeg's 'Supported modes' listing."""
    best: dict[tuple[int, int], float] = {}
    for w, h, fps in MODE_RE.findall(ffmpeg_stderr):
        key = (int(w), int(h))
        best[key] = max(best.get(key, 0.0), float(fps))
    return sorted(((w, h, f) for (w, h), f in best.items()), key=lambda m: m[0] * m[1], reverse=True)


def camera_modes(name: str) -> list[tuple[int, int, float]]:
    """The camera's real modes. ffmpeg prints them when asked for a size no camera has."""
    try:
        r = subprocess.run(
            [*FFMPEG, "-f", "avfoundation", "-framerate", "30", "-video_size", "2x2",
             "-i", f"{name}:none", "-frames:v", "1", "-f", "null", "-"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20,
        )
    except Exception:
        return []
    return parse_modes(r.stderr)


# ----------------------------------------------------------------------------- frames
class CameraError(RuntimeError):
    """The camera delivers no picture (any more)."""


class Camera:
    """Frames from an ffmpeg process; `fresh()` returns one captured after the call."""

    def __init__(self, source: list[str], size: tuple[int, int], label: str):
        self.size, self.label = size, label
        self._bytes = size[0] * size[1] * 3
        self._latest, self._count, self._lock = None, 0, threading.Lock()
        self._errors = tempfile.TemporaryFile()  # a file, not a pipe: nobody reads it while frames flow
        self.proc = subprocess.Popen(
            [*FFMPEG, "-loglevel", "error", *source, "-vf", f"fps={OUT_FPS}",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self._errors,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        self._wait_for(1, START_TIMEOUT_S)
        time.sleep(WARMUP_S)

    def _pump(self):
        while True:
            buf = self.proc.stdout.read(self._bytes)
            if len(buf) < self._bytes:
                return
            frame = np.frombuffer(buf, np.uint8).reshape(self.size[1], self.size[0], 3)
            with self._lock:
                self._latest, self._count = frame, self._count + 1

    def _wait_for(self, count: int, timeout: float):
        t_end = time.perf_counter() + timeout
        while self._count < count:
            dead = self.proc.poll() is not None
            if dead or time.perf_counter() > t_end:
                self._errors.seek(0)
                why = self._errors.read().decode(errors="replace").strip() if dead else ""
                self.release()
                raise CameraError(why or (f"{self.label}: the capture has ended." if dead
                                          else f"{self.label}: no picture for {timeout:.0f} s."))
            threading.Event().wait(0.01)

    def fresh(self, timeout: float = 3.0) -> np.ndarray:
        self._wait_for(self._count + 2, timeout)  # the next frame may have been exposed before the call
        with self._lock:
            return self._latest.copy()

    def release(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class OpenCVCamera:
    """Fallback. On macOS the returned size is what was asked for, not necessarily what the camera captured."""

    def __init__(self, index: int, size: tuple[int, int]):
        import cv2

        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
        if not self.cap.isOpened():
            raise CameraError(f"OpenCV cannot open camera {index}.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        t_end = time.perf_counter() + WARMUP_S
        while time.perf_counter() < t_end:
            if not self.cap.read()[0]:
                threading.Event().wait(0.05)
        h, w = self.fresh().shape[:2]
        self.size, self.label = (w, h), f"OpenCV camera {index} {w}x{h} (possibly scaled)"

    def fresh(self, timeout: float = 3.0) -> np.ndarray:
        frame = None
        for _ in range(3):  # the first reads may return a frame from before the call
            ok, f = self.cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            raise CameraError("The camera delivers no picture.")
        return frame

    def release(self):
        self.cap.release()


class RemoteCamera:
    """Frames from the camera service (`--serve`) instead of from the camera itself."""

    def __init__(self, url: str, timeout: float = 3.0):
        self.url = url.rstrip("/")
        info = json.loads(self._get("/info", timeout)[0])
        self.size = (int(info["size"][0]), int(info["size"][1]))
        self.label = f"{info['label']} through the camera service"

    def _get(self, path: str, timeout: float):
        import urllib.error
        import urllib.request

        try:
            with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            raise CameraError(e.read().decode(errors="replace").strip() or f"Camera service: error {e.code}") from None
        except (OSError, ValueError) as e:
            raise CameraError(f"The camera service does not answer ({e}). Is `camera_shot.py --serve` still running?") from None

    def fresh(self, timeout: float = 3.0) -> np.ndarray:
        raw, head = self._get(f"/frame?timeout={timeout:.1f}", timeout + 12.0)  # the service may reopen the camera
        w, h = int(head["X-Width"]), int(head["X-Height"])
        if len(raw) != w * h * 3:
            raise CameraError("The camera service sent an incomplete picture.")
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()

    def release(self):
        pass


def service_url() -> str | None:
    """The camera service's address if one is running on this computer (or named in CAMERA_URL)."""
    import socket

    url = os.environ.get("CAMERA_URL", "")
    if url.lower() in ("off", "aus", "0"):
        return None
    if url:
        return url
    try:
        socket.create_connection(("127.0.0.1", SERVE_PORT), timeout=0.3).close()
    except OSError:
        return None
    return f"http://127.0.0.1:{SERVE_PORT}"


def open_camera(name: str | None = None, size: tuple[int, int] | None = None, opencv: int | None = None,
                direct: bool = False):
    """The USB camera in its largest real mode (or `size`). Returns an object with fresh(), size, label, release().

    While the camera service runs, the frames come from it (unless `direct`): it owns the camera.
    """
    url = None if direct or opencv is not None else service_url()
    if url:
        try:
            return RemoteCamera(url)
        except RuntimeError as e:
            raise SystemExit(f"The camera cannot be opened: {e}") from None
    hint = ("\n  - The first time, macOS asks whether the terminal may use the camera: allow it, then start again"
            "\n    (System Settings > Privacy & Security > Camera)."
            "\n  - Fallback: --opencv 0 records through OpenCV.")
    try:
        if opencv is not None:
            return OpenCVCamera(opencv, size or (1920, 1080))
        if shutil.which("ffmpeg") is None:
            raise SystemExit("ffmpeg is missing (brew install ffmpeg)." + hint)
        cam = pick_camera(name)
        modes = camera_modes(cam)
        if size is None:
            w, h, fps = modes[0] if modes else (1280, 720, 30.0)
            if not modes:
                print(f"The modes of '{cam}' cannot be read, trying 1280x720.")
        else:
            fits = [m for m in modes if (m[0], m[1]) == tuple(size)]
            if modes and not fits:
                raise SystemExit(f"'{cam}' has no mode {size[0]}x{size[1]}. Available: "
                                 + ", ".join(f"{m[0]}x{m[1]}" for m in modes))
            (w, h), fps = size, (fits[0][2] if fits else 30.0)
        source = ["-f", "avfoundation", "-framerate", f"{fps:.6f}", "-video_size", f"{w}x{h}", "-i", f"{cam}:none"]
        return Camera(source, (w, h), f"{cam} {w}x{h}")
    except RuntimeError as e:
        raise SystemExit(f"The camera cannot be opened: {e}{hint}") from None


def grab(cam, rotate: int = 0) -> np.ndarray:
    """A fresh frame (BGR), optionally turned clockwise by `rotate` degrees."""
    frame = cam.fresh()
    if rotate:
        import cv2

        turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        frame = cv2.rotate(frame, turn[rotate])
    return frame


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: higher = more fine detail. Only comparable for the same scene and light."""
    import cv2

    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def live_meter(cam, seconds: float):
    print("Sharpness meter: aim the camera and turn the lens until the value is highest.")
    best, t_end = 0.0, time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        s = sharpness(cam.fresh())
        best = max(best, s)
        bar = "█" * int(round(30 * s / best)) if best > 0 else ""
        print(f"\r  sharpness {s:7.0f}  {bar:<30}  best so far {best:7.0f}  {max(0.0, t_end - time.perf_counter()):3.0f} s left ",
              end="", flush=True)
    print()


def serve(open_cam, port: int = SERVE_PORT, ready=None):
    """Own the camera and hand out frames to the other tools on this computer. Runs until Ctrl+C.

    `open_cam()` opens the camera. If the picture stops (a loose plug), the camera is opened again on the
    next request, so one hiccup does not end a long run.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    state = {"cam": open_cam(), "served": 0, "reopened": 0}
    lock = threading.Lock()

    def frame(timeout: float):
        for attempt in range(2):
            with lock:
                cam = state["cam"]
            try:
                if cam is None:
                    raise CameraError("The camera is not open.")
                return cam.fresh(timeout)
            except CameraError as e:
                if attempt:
                    raise
                print(f"{datetime.now():%H:%M:%S}  No picture ({e}). Opening the camera again ...", flush=True)
                with lock:
                    if state["cam"] is cam:  # nobody else has reopened it meanwhile
                        if cam is not None:
                            cam.release()
                        state["cam"] = None
                        try:
                            state["cam"] = open_cam()
                            state["reopened"] += 1
                        except SystemExit as failed:
                            raise CameraError(str(failed)) from None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code: int, body: bytes, kind: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/info":
                with lock:
                    cam = state["cam"]
                    body = {"label": cam.label if cam else "Camera", "size": list(cam.size) if cam else [0, 0],
                            "served": state["served"], "reopened": state["reopened"]}
                return self.send(200, json.dumps(body).encode(), "application/json")
            if url.path != "/frame":
                return self.send(404, b"", "text/plain")
            try:
                timeout = min(10.0, max(0.5, float(parse_qs(url.query).get("timeout", ["3"])[0])))
                img = frame(timeout)
            except (CameraError, ValueError) as e:
                return self.send(503, str(e).encode(), "text/plain; charset=utf-8")
            with lock:
                state["served"] += 1
            self.send(200, img.tobytes(), "application/octet-stream", {"X-Width": img.shape[1], "X-Height": img.shape[0]})

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as e:
        state["cam"].release()
        raise SystemExit(f"Port {port} is in use ({e}). Is the camera service already running?") from None
    print(f"Camera service: {state['cam'].label}")
    print(f"  Other tools on this Mac now get their photos from here (127.0.0.1:{port}, not reachable from outside).")
    print("  Ctrl+C stops the service.", flush=True)
    if ready is not None:
        ready(server)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCamera service stopped.")
    finally:
        server.server_close()
        with lock:
            if state["cam"] is not None:
                state["cam"].release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default=None, metavar="NAME", help="Part of the camera's name (default: the first USB camera)")
    p.add_argument("--size", default=None, help="Resolution, e.g. 1280x720 (default: the camera's largest mode)")
    p.add_argument("--rotate", type=int, default=0, choices=ROTATIONS, help="Turn the picture clockwise")
    p.add_argument("--live", type=float, default=0.0, metavar="SECONDS", help="Show the sharpness for this long first")
    p.add_argument("--opencv", type=int, default=None, metavar="NUMBER", help="Fallback: through OpenCV camera NUMBER")
    p.add_argument("--list", action="store_true", help="Show the USB cameras and their modes")
    p.add_argument("--serve", nargs="?", const=SERVE_PORT, type=int, default=None, metavar="PORT",
                   help=f"Camera service: this process owns the camera, other tools get their photos here (default port {SERVE_PORT})")
    args = p.parse_args()

    if args.serve is not None:
        size = parse_size(args.size) if args.size else None
        return serve(lambda: open_camera(args.camera, size, args.opencv, direct=True), args.serve)

    if args.list:
        for c in system_cameras():
            if not c["usb"]:
                print(f"{c['name']}: not a USB camera, is not opened")
                continue
            modes = camera_modes(c["name"])
            print(f"{c['name']}: " + (", ".join(f"{w}x{h}@{f:.0f}" for w, h, f in modes) or "modes cannot be read"))
        return

    cam = open_camera(args.camera, parse_size(args.size) if args.size else None, args.opencv)
    try:
        print(f"Camera: {cam.label}")
        if args.live > 0:
            live_meter(cam, args.live)
        img = grab(cam, args.rotate)
    finally:
        cam.release()

    import cv2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"photo_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(out), img)
    print(f"Saved: {out}")
    print(f"Resolution {img.shape[1]} x {img.shape[0]}, brightness {img.mean():.0f} / 255, sharpness {sharpness(img):.0f}")


if __name__ == "__main__":
    main()
