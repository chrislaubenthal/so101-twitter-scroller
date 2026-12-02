"""What belongs to one desk and one phone, in one place: gestures/rig.json.

The serial ports of the two arms, how the camera's picture has to be turned to stand upright, and the phone:
how large its screen is in points and in millimetres, how close to its lower edge a touch may begin, and
where the X app puts its buttons. tools/setup.py writes this file; the other tools read it.

Without the file everything is as it was measured on the rig these tools were built on: an iPhone 16 Pro.
The same values are in gestures/rig.example.json, as the pattern for another phone.

One entry is only ever written by hand: "lying_pose", six joint angles in degrees, the pose in which the arm
lies when its motors are off. tools/wake.py lays the arm down there after a run that had to be killed. Without
the entry it takes the pose in which the newest finished run found the arm, and without that it does not
move the arm at all.

    python tools/rig.py            # print what the tools use right now, and where it comes from

Environment: SO101_FOLLOWER_PORT and SO101_LEADER_PORT go before the ports in the file; SO101_RIG names
another file (the tests use that, so that they never read a real desk).
"""

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NO_PORT = {"follower": "/dev/tty.usbmodem-FOLLOWER", "leader": "/dev/tty.usbmodem-LEADER"}   # placeholders: not set yet

IPHONE_16_PRO = {
    "name": "iPhone 16 Pro",
    "screen_pt": [402, 874],         # the screen in points, as the test page reports it (screen.width, screen.height)
    "mm_per_pt": 0.1657,             # 460 pixels per inch at 3 pixels per point
    "bottom_mm": 20.0,               # no touch may begin closer to the lower edge of the display than this: a stroke
    #                                  that starts down there is the system's home gesture and closes the app
    "page_top_pt": [60, 0, 30, 95],  # how far below the top of the screen the test page may begin: in the browser,
    #                                  opened from the home screen, in between
    # Where the X app puts things, as shares of the display (of its width for x, of its height for y), at standard
    # text size. Measured on photos of this phone. tools/look.py finds the buttons with them.
    "x_app": {
        "row_first": 0.156,            # left edge of the reply button under a post: the first of the row
        "row_pitch": [0.160, 0.179],   # from one button to the next (reply, repost, like, views): tried within these limits
        "heart": 2,                    # the like button is the third of the row
        "heart_aim": 0.028,            # tap this far right of the heart's left edge
        "row_tol": 0.020,              # the first button counts as found if it starts this close to row_first
        "row_fit": 0.012,              # ... and every further one this close to its place, one pitch on
        "row_half": 0.017,             # half the height of the strip that is cut out around a row
        "back_arrow": [0.068, 0.087],  # the Back arrow of an opened post
    },
}
DEFAULTS = {"follower_port": "", "leader_port": "", "camera_rotate": 90, "phone": IPHONE_16_PRO}


def path() -> Path:
    return Path(os.environ.get("SO101_RIG") or ROOT / "gestures" / "rig.json")


def stored() -> dict:
    """The file as it is; {} if there is none (or it cannot be read: then the defaults hold)."""
    try:
        data = json.loads(path().read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def merged(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load() -> dict:
    """The rig: the file laid over the defaults, key by key."""
    return merged(DEFAULTS, stored())


def phone() -> dict:
    return load()["phone"]


def port(role: str) -> str:
    """The serial port of the "follower" or the "leader": environment first, then the file, then a placeholder."""
    return os.environ.get(f"SO101_{role.upper()}_PORT") or load().get(f"{role}_port") or NO_PORT[role]


def rotate() -> int:
    """Degrees (clockwise) by which the camera's picture is turned so that the phone stands upright in it."""
    return int(load().get("camera_rotate", 90))


def save(changes: dict) -> Path:
    """Lay `changes` over what the file holds and write it (the phone's values key by key, as in load())."""
    data = merged(stored(), changes)
    path().parent.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return path()


def mm_per_pt(screen_pt, diagonal_in: float | None = None, ppi: float | None = None, dpr: float | None = None,
              width_mm: float | None = None) -> float:
    """Millimetres per point of a screen, from one fact about it: its diagonal in inches (the spec sheet), its
    pixels per inch together with the pixels per point the page reports, or the width of the lit display in mm."""
    w, h = float(screen_pt[0]), float(screen_pt[1])
    if width_mm:
        return float(width_mm) / w
    if diagonal_in:
        return float(diagonal_in) * 25.4 / (w * w + h * h) ** 0.5
    if ppi and dpr:
        return 25.4 * float(dpr) / float(ppi)
    raise ValueError("One of diagonal_in, ppi with dpr, or width_mm is needed.")


def main():
    found = stored()
    print(f"{path()}: " + ("read" if found else "not there (or not readable): the values of the iPhone 16 Pro hold"))
    rig = load()
    for role in ("follower", "leader"):
        source = "environment" if os.environ.get(f"SO101_{role.upper()}_PORT") else "file" if found.get(f"{role}_port") else "not set"
        print(f"  {role} port: {port(role)}  ({source})")
    print(f"  camera_rotate: {rig['camera_rotate']}")
    print(f"  lying_pose: {found['lying_pose']}" if found.get("lying_pose") else
          "  lying_pose: not set (wake.py then takes the pose in which the newest finished run found the arm)")
    print("  phone: " + json.dumps(rig["phone"], indent=1, ensure_ascii=False).replace("\n", "\n  "))


if __name__ == "__main__":
    main()
