"""Trial executor state machine (protocol Section 4.6 / Phase 1).

WHAT THIS FILE DOES (plain English)
-----------------------------------
This is the "conductor" of a single experiment trial. One trial means:
the rig's spreader moves toward the books, touches them, slowly pushes
them apart to create a gap, holds that gap for a moment, then closes
back up and retracts to where it started. While all of that happens,
this file also collects the force/position sensor readings and saves
everything to a data file at the end.

The trial is organized as a STATE MACHINE. A state machine is a program
that is always in exactly one named "state" (a stage of the process)
and moves from state to state in a fixed order:

    IDLE -> APPROACH -> ENGAGE -> OPEN -> HOLD -> CLOSE -> RETRACT -> DONE

  IDLE     = not started yet
  APPROACH = move quickly to just in front of the books
  ENGAGE   = creep forward slowly until the force sensor feels the books
  OPEN     = the actual experiment: slowly spread the books apart
  HOLD     = pause with the gap open (lets forces settle)
  CLOSE    = bring the spreader back together
  RETRACT  = return to the starting position
  DONE     = finished successfully

Any state can jump to ABORTED (an emergency exit) for three reasons:
  (a) the pluggable "abort policy" decides to stop the trial,
  (b) the force goes above the hard safety limit set in the config,
  (c) the operator presses Ctrl-C on the keyboard.

WHAT IS AN "ABORT POLICY"?
--------------------------
It is a plain function that gets handed the list of sensor samples
collected so far and returns either:
  * None            -> "everything is fine, keep going", or
  * a short string  -> "stop now, and here is the reason why".
Phase 1 of the experiment uses `no_abort` (never stops early). Phase 4
will plug in a smarter function that watches the force curve — and
because the policy is just a function passed in, NOTHING in this file
has to change to support that. That is the whole point of making it
pluggable.

HOW TO TWEAK THIS FILE
----------------------
* Trial motion settings (speeds, gap size, timeouts) live in the
  `TrialParams` class below — change the default numbers there, or
  better, pass different values in when creating a TrialParams.
* The safety force ceiling is NOT here — it comes from the config file
  (`cfg.hard_force_limit_n`), so it can't be forgotten or accidentally
  overridden by a trial setting.
* To add a new stage, add it to the `State` enum and call
  `self._goto(State.YOUR_STATE)` at the right spot inside `run()`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, List, Optional

from .config import RigConfig
from .datalog import ConditionMeta, TrialOutcome, TrialWriter
from .drivers.base import RigInterface, Sample

# A "type alias": AbortPolicy is any function that takes the list of
# samples collected so far and returns either an abort reason (string)
# or None. This line doesn't DO anything by itself — it just gives that
# shape of function a readable name for the code below.
AbortPolicy = Callable[[List[Sample]], Optional[str]]


def no_abort(_: List[Sample]) -> Optional[str]:
    """The simplest possible abort policy: never abort.

    It ignores the samples (the `_` parameter name is a Python
    convention for "unused") and always returns None = "keep going".
    """
    return None


class State(Enum):
    """The named stages a trial can be in (see the diagram at the top).

    An `Enum` with `auto()` just gives each state a unique value so the
    code can compare them (e.g. `self.state == State.OPEN`) without
    caring what the underlying numbers are.
    """
    IDLE = auto()
    APPROACH = auto()
    ENGAGE = auto()
    OPEN = auto()
    HOLD = auto()
    CLOSE = auto()
    RETRACT = auto()
    DONE = auto()
    ABORTED = auto()


@dataclass
class TrialParams:
    """All the tunable numbers for one trial, gathered in one place.

    A `@dataclass` is a small container class: `TrialParams()` gives
    you all the defaults below, and you can override just the values
    you care about, e.g. `TrialParams(target_gap_mm=30.0)`.

    TWEAKING GUIDE — what each number means is on its line below.
    """
    start_mm: float = 0.0          # Home position: fully closed / clear of the seam.
    approach_mm: float = 2.0       # Where "fast travel" ends: just short of where
                                   #   we expect to first touch the books.
    engage_force_n: float = 0.5    # Force (newtons) that counts as "we are now
                                   #   touching the books". Raise this if sensor
                                   #   noise causes false contact detections.
    engage_timeout_s: float = 5.0  # Give up looking for contact after this many
                                   #   seconds and just continue the trial.
    target_gap_mm: float = 25.0    # How far to spread the books apart (protocol
                                   #   default g_target). The main experiment knob.
    open_speed_mm_s: float = 2.0   # Spreading speed. Kept slow ("quasi-static") so
                                   #   the physics stays simple; raising this changes
                                   #   the experiment itself, not just its duration.
    hold_s: float = 1.0            # How long to pause with the gap fully open.
    close_speed_mm_s: float = 5.0  # Closing/retract speed. Can be faster than
                                   #   opening because we aren't measuring then.
    control_hz: float = 50.0       # How many times per second the control loop
                                   #   runs (read sensors, nudge position).
                                   #   50 Hz = one step every 20 milliseconds.


class TrialRunner:
    """Runs one complete trial from start to finish.

    Build one with everything it needs (the rig hardware object, the
    config, the trial parameters, metadata describing the experimental
    condition, and optionally an abort policy), then call `.run()`
    once. It returns a TrialOutcome describing what happened.
    """

    def __init__(self, rig: RigInterface, cfg: RigConfig,
                 params: TrialParams, meta: ConditionMeta,
                 abort_policy: AbortPolicy = no_abort,
                 on_state: Optional[Callable[[State], None]] = None):
        # Store everything we were given so the other methods can use it.
        self.rig, self.cfg = rig, cfg
        self.p, self.meta = params, meta          # self.p = the TrialParams
        self.policy = abort_policy
        # `on_state` is an optional "callback": a function we call every
        # time the state changes (the CLI uses this to print progress).
        # If none was given, substitute a do-nothing function.
        self.on_state = on_state or (lambda s: None)
        # The writer saves samples + events into an HDF5 data file.
        self.writer = TrialWriter(cfg.data_dir, meta)
        self.state = State.IDLE
        # Every sensor sample from the whole trial accumulates here.
        self._all: List[Sample] = []

    # ------------------------------------------------------------------
    def run(self) -> TrialOutcome:
        """Execute the whole trial. This is the main script of the show.

        Read it top to bottom and you can see the state diagram from
        the file header playing out. The try/except/finally structure
        guarantees that no matter what goes wrong, we always stop the
        hardware safely and always save whatever data was collected.
        """
        outcome = TrialOutcome()
        # dt = seconds per control-loop step (e.g. 1/50 = 0.02 s).
        dt = 1.0 / self.p.control_hz
        try:
            # Tell the rig to start sending us sensor samples.
            self.rig.start_streaming()

            # 1) APPROACH: move to just in front of the books.
            self._goto(State.APPROACH)
            self._ramp_to(self.p.approach_mm, self.p.open_speed_mm_s, dt)

            # 2) ENGAGE: creep forward until the sensor feels contact.
            self._goto(State.ENGAGE)
            self._seek_contact(dt)

            # 3) OPEN: the actual measurement — spread to the target gap.
            #    This is the ONLY phase where the abort policy is checked
            #    (check_abort=True), because it is the only phase where
            #    stopping early is scientifically meaningful.
            self._goto(State.OPEN)
            aborted = self._ramp_to(self.p.target_gap_mm,
                                    self.p.open_speed_mm_s, dt,
                                    check_abort=True)
            if aborted:
                # The policy said stop: record why and when.
                outcome.aborted = True
                outcome.abort_reason = aborted
                outcome.abort_t_host = time.monotonic()
                self._goto(State.ABORTED)
            else:
                # 4) HOLD: pause with the gap open.
                self._goto(State.HOLD)
                self._dwell(self.p.hold_s, dt)

            # 5) CLOSE and 6) RETRACT run even after an abort — we
            #    always want to physically back away from the books.
            self._goto(State.CLOSE)
            self._ramp_to(self.p.approach_mm, self.p.close_speed_mm_s, dt)

            self._goto(State.RETRACT)
            self._ramp_to(self.p.start_mm, self.p.close_speed_mm_s, dt)

            if not outcome.aborted:
                outcome.completed = True
                self._goto(State.DONE)
        except KeyboardInterrupt:
            # The operator pressed Ctrl-C: treat it as an abort and
            # bring the rig to a safe position.
            outcome.aborted = True
            outcome.abort_reason = "operator_interrupt"
            self._safe_stop()
        except _HardLimit as e:
            # The force exceeded the hard safety ceiling (see _tick).
            outcome.aborted = True
            outcome.abort_reason = f"hard_force_limit:{e}"
            self._safe_stop()
        finally:
            # `finally` runs NO MATTER WHAT happened above — success,
            # abort, or crash. This is what makes sure the data from
            # this trial is never lost.
            self.rig.stop_streaming()
            self._collect()                       # grab any last samples
            self.writer.add_samples(self._all)
            self.writer.write(outcome)            # write the HDF5 file
        return outcome

    # ------------------------------------------------------------------
    # Helper methods. The leading underscore in the names is a Python
    # convention meaning "internal — only used inside this class".
    # ------------------------------------------------------------------

    def _goto(self, s: State) -> None:
        """Switch to a new state, and record/announce the change."""
        self.state = s
        self.writer.mark(s.name)   # timestamped event in the data file
        self.on_state(s)           # notify whoever is listening (the CLI)

    def _collect(self) -> None:
        """Pull all new sensor samples from the rig into our list."""
        self._all.extend(self.rig.drain_samples())

    def _tick(self, check_abort: bool) -> Optional[str]:
        """One control-loop step: gather samples, run safety + policy.

        This runs ~50 times per second (control_hz). It has two jobs:
        1. SAFETY: if the newest force reading is above the hard limit
           from the config, release the servo and raise _HardLimit.
           This runs on every tick and no abort policy can disable it.
        2. POLICY: if asked (check_abort=True), let the abort policy
           look at all samples so far and decide whether to stop.
        Returns the abort reason string, or None meaning "keep going".
        """
        self._collect()
        if self._all:
            f = self._all[-1].force_n              # newest force reading
            if f > self.cfg.hard_force_limit_n:
                self.rig.release()                 # let go of the servo NOW
                raise _HardLimit(f"{f:.1f} N")
        if check_abort:
            reason = self.policy(self._all)
            if reason:
                return reason
        return None

    def _ramp_to(self, target_mm: float, speed_mm_s: float, dt: float,
                 check_abort: bool = False) -> Optional[str]:
        """Move smoothly to `target_mm` at `speed_mm_s`; returns abort reason.

        Instead of telling the servo "jump to the target" (a violent
        lurch), we move it one tiny step per control-loop tick:
            step size = speed * dt   (e.g. 2 mm/s * 0.02 s = 0.04 mm)
        so the motion is a smooth, rate-limited ramp.
        """
        # Where are we now? Use the last commanded position if we have
        # any samples yet; otherwise assume the start position.
        cur = self._all[-1].commanded_mm if self._all else self.p.start_mm
        # +1 if we need to move toward larger mm values, -1 if smaller.
        direction = 1.0 if target_mm >= cur else -1.0
        # Loop until we're within a hair (0.001 mm) of the target.
        while (target_mm - cur) * direction > 1e-3:
            cur += direction * speed_mm_s * dt     # take one small step
            if (target_mm - cur) * direction < 0:  # don't overshoot:
                cur = target_mm                    #   clamp to the target
            self.rig.move_to(cur)
            reason = self._tick(check_abort)       # sensors + safety check
            if reason:
                self.rig.stop()
                return reason
            time.sleep(dt)                         # wait for the next tick
        return None

    def _seek_contact(self, dt: float) -> None:
        """Creep forward until force exceeds the engage threshold.

        Moves at 20% of the normal opening speed (extra gentle) while
        watching the force sensor. Two ways out of the loop:
        * force >= engage_force_n  -> we touched the books; mark CONTACT.
        * engage_timeout_s passes  -> mark ENGAGE_TIMEOUT and continue
          anyway (the analysis code later treats gap=0 at that point).
        """
        t0 = time.monotonic()          # monotonic = a stopwatch-style clock
        cur = self.p.approach_mm       #   that never jumps; good for timing
        while True:
            self._tick(check_abort=False)
            latest = self._all[-1] if self._all else None
            if latest and latest.force_n >= self.p.engage_force_n:
                self.writer.mark("CONTACT")
                return
            if time.monotonic() - t0 > self.p.engage_timeout_s:
                self.writer.mark("ENGAGE_TIMEOUT")
                return                      # proceed; g=0 fixed in analysis
            # The 0.2 below is the "gentleness factor": creep at 20% of
            # the opening speed. Raise it for faster contact-seeking
            # (risk: harder first touch) or lower it for gentler contact.
            cur += 0.2 * self.p.open_speed_mm_s * dt
            self.rig.move_to(cur)
            time.sleep(dt)

    def _dwell(self, seconds: float, dt: float) -> None:
        """Stay put for `seconds`, but keep collecting samples and keep
        the safety check running the whole time."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self._tick(check_abort=False)
            time.sleep(dt)

    def _safe_stop(self) -> None:
        """Emergency wind-down: try to stop and go home; if even that
        fails, release the servo entirely so nothing keeps pushing."""
        try:
            self.rig.stop()
            self.rig.move_to(self.p.start_mm)
        except Exception:
            self.rig.release()


class _HardLimit(Exception):
    """Raised when the force exceeds the hard safety limit.

    Giving this its own exception class lets run() tell "safety stop"
    apart from every other kind of error and record the right reason.
    """
    pass
