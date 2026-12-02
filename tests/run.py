"""Run the simulation tests: no arm, no camera, no phone, no API key.

    ./venv_so101/bin/python tests/run.py               # all of them, about nine minutes
    ./venv_so101/bin/python tests/run.py setup bench   # only these

Every test gets an empty folder of its own for the files the tools write, and prints one line per check.
This prints the tally. What is simulated: an arm with toy geometry that hangs below its command, a phone on
a table that reports touches through the real page server, a camera whose picture moves with the arm, and
a feed that scrolls, opens posts and turns hearts pink (sim_world.py, sim_feed.py; all posts are invented).
What is real: the tools themselves and the text recognition, so the tests need macOS with the Swift compiler.
Two tests do without the simulated world: lift (the stylus rises before the arm leaves the photo pose) and signs
(what look.py tells of a screen, and what scroll.py does with it) run on hand-made poses, lines of text and drawn
pictures.
"""

import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
TESTS = ["read", "live", "wake", "lift", "signs", "swipe", "tap", "free", "scroll", "bench", "feed", "setup"]


def main():
    names = sys.argv[1:] or TESTS
    unknown = [n for n in names if n not in TESTS]
    if unknown:
        raise SystemExit(f"No test named {', '.join(unknown)}. There are: {', '.join(TESTS)}")
    failed = 0
    for name in names:
        with tempfile.TemporaryDirectory(prefix=f"so101_{name}_") as tmp:
            t0 = time.time()
            done = subprocess.run([sys.executable, "-u", str(HERE / f"test_{name}.py"), str(TOOLS), tmp],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True)
            ok = len(re.findall(r"(?m)^\s*ok\b", done.stdout))
            bad = re.findall(r"(?m)^\s*FAIL\b.*$", done.stdout)
            good = done.returncode == 0 and not bad and ok > 0
            print(f"{name:7s} {ok:3d} checks passed" + ("" if good else f", {len(bad)} FAILED (exit code {done.returncode})")
                  + f"   [{time.time() - t0:.0f} s]", flush=True)
            if not good:
                failed += 1
                for line in bad[:10]:
                    print("    " + line.strip())
                if done.returncode and not bad:
                    print("    " + "\n    ".join((done.stderr or done.stdout).strip().splitlines()[-6:]))
    print("ALL OK" if not failed else f"{failed} of {len(names)} tests failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
