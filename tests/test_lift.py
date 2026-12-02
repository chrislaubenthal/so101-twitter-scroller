"""Test of swipe.leave_rest: out of the photo pose the stylus rises on the spot before it travels.

Run:  <venv>/bin/python test_lift.py <repo>/tools <tmpdir>

Why this test exists: on the real arm the photo pose is settled by the measured angles (tap_map.PhotoPose.enter,
Arm.settle), which leaves the command two to three degrees beside P["rest"]. leave_rest compared the command with
P["rest"] alone, found the arm "not in the photo pose" and returned: the lift never happened on the real arm (0 of
294 departures in the logs) until the first unattended run on 2 December 2026 brought that to light. The simulated
arm hangs below its command by the same amount every time, so there settling leaves the command at P["rest"]
itself, and the tests in the simulated world never saw it.

The way home at the end of a run was the one departure from the photo pose that still went without the lift
(tap_map.Session.__exit__). It is checked last: the lift comes first there too, and Ctrl+C cannot break it off.

No arm here, real or simulated: a stand-in that only remembers what it was told. The poses are invented.
"""

import contextlib
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TOOLS, TMP = Path(sys.argv[1]), Path(sys.argv[2])
os.environ["SO101_RIG"] = str(TMP / "gestures" / "rig.json")     # never the rig of a real desk
sys.path.insert(0, str(TOOLS))
import swipe  # noqa: E402
import tap_map  # noqa: E402

failed = 0


def check(cond, text):
    global failed
    failed += not cond
    print(("  ok   " if cond else "  FAIL ") + text)


class FakeArm:
    """An arm that only remembers what it was told."""

    def __init__(self, q):
        self.q = np.asarray(q, dtype=float).copy()
        self.rest_q = None
        self.told = []
        self.firm = []          # per move and hold: was it one that Ctrl+C cannot break off?
        self.contact = False
        self.stop = False
        self.home = np.asarray(q, dtype=float).copy()

    def move(self, q, seconds, tag=0, interruptible=True):
        self.told.append(("move", np.asarray(q, dtype=float).copy(), seconds))
        self.firm.append(not interruptible)
        self.q = np.asarray(q, dtype=float).copy()

    def arc(self, q, seconds, tag=0, bump=None):
        self.told.append(("arc", np.asarray(q, dtype=float).copy(), seconds))
        self.q = np.asarray(q, dtype=float).copy()

    def hold(self, seconds, tag=0, interruptible=True):
        self.told.append(("hold", None, seconds))
        self.firm.append(not interruptible)

    def settle(self, target, tag=0, **_):
        """As on the real arm: the command ends up beside the pose that was asked for (the shoulder sags)."""
        self.q = self.q + SAG
        self.told.append(("settle", self.q.copy(), 0.0))
        return 0.1

    def measured(self, seconds=0.2, tag=0):
        return TARGET.copy()


class FakeRobot:
    """What swipe.Arm asks of a robot when it is made (where the joints stand), and what a session does with it at
    its end (switch it off)."""

    def get_observation(self):
        return {f"{joint}.pos": float(v) for joint, v in zip(swipe.JOINTS, REST)}

    def disconnect(self):
        self.gone = True


REST = np.array([2.0, 24.0, -31.0, 96.0, 92.0, 4.0])              # the photo pose, by command
TARGET = np.array([1.9, 27.1, -30.4, 95.2, 91.7, 1.1])            # what the encoders showed when the pose was taught
DOWN = np.array([1.5, 12.0, -8.0, 0.0, 3.0, 0.0])                 # the lowering
SAG = np.array([0.0, 2.5, -2.4, 0.2, 0.4, 0.0])                   # how far settling moves the command: two to three degrees, as on the real arm
AWAY = np.array([9.0, -11.0, 8.0, 0.0, 2.0, 0.0])                 # from the photo pose to a spot over the glass
P = {"rest": REST, "down": DOWN, "park": REST + 30.0}
ARGS = SimpleNamespace(approach_s=0.7)


def lifted(arm) -> bool:
    """The first thing the arm was told: a move of the lift's length (where to is checked by each case)."""
    return bool(arm.told and arm.told[0][0] == "move" and arm.told[0][2] == swipe.LIFT_FIRST_S)


print("leave_rest")
arm = FakeArm(REST)
swipe.leave_rest(arm, P, 0)
check(lifted(arm) and np.allclose(arm.q, REST - swipe.LIFT_FIRST * DOWN), "from the commanded photo pose the stylus rises on the spot")
check(arm.told[1][0] == "hold" and arm.told[1][2] == swipe.LIFT_WAIT_S and len(arm.told) == 2, "... and waits for the shoulder")
check(arm.firm == [False, False], "... and Ctrl+C can break both off, as on every way out to a tap or a swipe")

arm = FakeArm(REST + SAG)
arm.rest_q = arm.q.copy()
swipe.leave_rest(arm, P, 0)
check(lifted(arm) and np.allclose(arm.q, REST + SAG - swipe.LIFT_FIRST * DOWN),
      "from the settled photo pose (command 2.5 degrees beside P['rest']) it rises too: the case of the real arm")

arm = FakeArm(REST + SAG)
swipe.leave_rest(arm, P, 0)
check(not arm.told, "without a settled pose on record, 2.5 degrees beside P['rest'] is not the photo pose (as before)")

arm = FakeArm(REST + AWAY)
arm.rest_q = REST + SAG
swipe.leave_rest(arm, P, 0)
check(not arm.told, "over the glass, away from the photo pose: no lift")

arm = FakeArm(REST)
swipe.leave_rest(arm, {"rest": REST}, 0)
check(not arm.told, "no lowering known (camera on a stand): no lift")

arm = FakeArm(REST + SAG)
del arm.rest_q
swipe.leave_rest(arm, P, 0)
check(not arm.told, "an arm that keeps no settled pose at all is judged by P['rest'] alone, and nothing breaks")

check(swipe.Arm(FakeRobot()).rest_q is None, "a new Arm has no settled photo pose on record")

print("PhotoPose.enter")
pose = object.__new__(tap_map.PhotoPose)
pose.P, pose.target, pose.measured, pose.reg = P, TARGET, None, None
arm = FakeArm(REST + AWAY)
pose.enter(arm, ARGS)
check(arm.rest_q is not None and np.allclose(arm.rest_q, arm.q), "entering the photo pose puts the settled command on record")
check(np.allclose(arm.rest_q, REST + SAG), "... and that is the command after settling, not P['rest']")
arm.q += 1.0
check(np.allclose(arm.rest_q, REST + SAG), "... as a copy: it stays where it is when the arm moves on")
arm.q -= 1.0
arm.told.clear()
tap_map.cross(arm, P, REST + AWAY, ARGS, 0)
check(arm.told[0][0] == "move" and np.allclose(arm.told[0][1], REST + SAG - swipe.LIFT_FIRST * DOWN) and arm.told[2][0] == "arc",
      "the next way out of it begins with the lift, then the arch")
arm.told.clear()
tap_map.cross(arm, P, REST, ARGS, 0)
check(arm.told[0][0] == "arc", "the way back from over the glass begins with the arch (no lift there)")
pose.enter(arm, ARGS)
arm.told.clear()
pose.enter(arm, ARGS)
check(arm.told[0][0] == "move" and arm.told[0][2] == swipe.LIFT_FIRST_S, "a second photo from the photo pose: up first, then round and in from above")

print("the way home (Session.__exit__)")
HOME = REST + 40.0                      # where the arm was found, lying


def way_home(arm, poses=P):
    """End a session of tap_map with this arm, which has been to the park pose: the moves it is told on its way home."""
    session = object.__new__(tap_map.Session)
    session.arm, session.P, session.robot, session.reached_park = arm, poses, FakeRobot(), True
    with contextlib.redirect_stdout(io.StringIO()):     # "Gliding back to the pose it started from ..."
        session.__exit__(None, None, None)
    return [m for m in arm.told if m[0] == "move"], session.robot


arm = FakeArm(HOME)                     # found lying, later settled in the photo pose
arm.q = REST + SAG
arm.rest_q = arm.q.copy()
arm.stop = True                         # the run was stopped with Ctrl+C: the way home must not be broken off by that
moves, robot = way_home(arm)
check(np.allclose(moves[0][1], REST + SAG - swipe.LIFT_FIRST * DOWN) and moves[0][2] == swipe.LIFT_FIRST_S,
      "from the photo pose the way home begins with the lift on the spot")
check(len(moves) == 3 and np.allclose(moves[1][1], P["park"]) and np.allclose(moves[2][1], HOME) and robot.gone,
      "... then to the park pose and home, where the arm is switched off")
check(len(arm.firm) == 4 and all(arm.firm), "none of it can be broken off by Ctrl+C: the lift, the wait after it, the way to park, the way home")

arm = FakeArm(HOME)
arm.q = REST + AWAY
arm.rest_q = REST + SAG
moves, robot = way_home(arm)
check(len(moves) == 2 and np.allclose(moves[0][1], P["park"]), "from over the glass (not in the photo pose) there is no lift: straight to the park pose")

arm = FakeArm(HOME)
arm.q = REST + SAG
arm.rest_q = arm.q.copy()
arm.contact = True
moves, robot = way_home(arm)
check(len(moves) == 3 and np.allclose(moves[0][1], REST + SAG - DOWN) and np.allclose(moves[1][1], P["park"]),
      "with the stylus possibly down it comes up by a whole lowering instead, as before, and the lift is not added on top")

STAND = {"rest": P["park"], "down": DOWN, "park": P["park"]}     # a camera on a stand: the arm rests in the park pose
arm = FakeArm(HOME)
arm.q = STAND["rest"].copy()
moves, robot = way_home(arm, STAND)
check(len(moves) == 2 and np.allclose(moves[0][1], STAND["park"]) and np.allclose(moves[1][1], HOME),
      "where the rest pose is the park pose (a camera on a stand) nothing is lifted: the arm is away from the phone there")

print("\nALL OK" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
