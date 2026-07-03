"""Sentinel drift control (protocol §4.5).

WHAT THIS FILE DOES (plain English)
-----------------------------------
Measurements taken over weeks can silently "drift": books wear out,
surfaces polish smooth, the sensor calibration creeps. If that happens
unnoticed, data from week 5 isn't comparable to week 1 and the whole
experiment is compromised. A "sentinel" is a canary-in-the-coal-mine
check that catches this early.

The idea: at the START of every experimental session, run the exact
same reference setup (by default: 10 N compression, matte surface,
4 books, hardcover) 5 times, and note the peak spreading force of each
run. If the rig, the books, and the sensor are all unchanged, today's
average peak force should look like every previous session's. If it
suddenly doesn't — something drifted, and no data should be collected
until the cause is found.

The pre-registered HALT RULE:
  * Compute today's session mean of the 5 peak forces.
  * Compare it to the "baseline": the mean and standard deviation (SD)
    of all PREVIOUS sessions' means.
  * The comparison uses a z-score: how many baseline SDs today's mean
    is away from the baseline mean. (SD is the natural yardstick for
    "how much do sessions normally bounce around anyway?")
  * If |z| > 2 (more than 2 SDs away — a lot), print HALT: re-measure
    friction, inspect/replace worn units, re-run the sentinel.
  * The first 3 sessions only BUILD the baseline; the rule can't fire
    yet because there's nothing solid to compare against.

Every session's result is appended to the sentinel history file, and a
simple ASCII bar chart of all session means is printed so a human can
SEE any trend at a glance without opening the analysis pipeline.

HOW TO TWEAK THIS FILE
----------------------
* The reference condition and rep count are keyword arguments of
  run_sentinel() — but changing them mid-experiment defeats the whole
  purpose (the sentinel only works if it's always the same test).
* BASELINE_MIN_SESSIONS (3) — how many sessions build the baseline
  before the halt rule arms.
* The halt threshold is the 2.0 in `abs(z) > 2.0`. It is
  pre-registered, so don't change it once data collection starts.
* Chart width: the `width=40` argument of _print_chart().
"""
from __future__ import annotations

from statistics import mean, stdev
from typing import List

from ..config import RigConfig
from ..datalog import ConditionMeta
from ..drivers.base import RigInterface
from ..trial import TrialParams, TrialRunner
from .store import JsonStore

# How many sessions must exist before the halt rule can fire.
BASELINE_MIN_SESSIONS = 3


def run_sentinel(rig: RigInterface, cfg: RigConfig, session_id: str,
                 reps: int = 5,
                 f_comp_n: float = 10.0, surface: str = "matte",
                 n_objects: int = 4, compliance_class: str = "hardcover",
                 target_gap_mm: float = 25.0) -> bool:
    """Run the session-start sentinel check.

    Returns True if it is OK to proceed with data collection,
    False on HALT (drift detected — fix the cause first).
    """
    print(f"Sentinel — session {session_id}: {reps} reps of the reference "
          f"condition ({f_comp_n:g} N, {surface}, n={n_objects}, "
          f"{compliance_class}).")
    input("Set up the reference configuration; Enter to start > ")

    # ---- run the reference trial `reps` times ----
    # Each rep is a full, ordinary trial executed by the same
    # TrialRunner state machine used for real experiments (see
    # trial.py) — the sentinel gets no special treatment, which is
    # exactly the point: it measures what a real trial would measure.
    peaks: List[float] = []
    for i in range(reps):
        meta = ConditionMeta(
            # Trial indices 9000+ mark these as sentinel runs, so they
            # can never be confused with real experiment trials.
            session_id=session_id, trial_index=9000 + i,   # sentinel range
            f_comp_set_n=f_comp_n, surface=surface, n_objects=n_objects,
            compliance_class=compliance_class, notes="sentinel")
        runner = TrialRunner(rig, cfg, TrialParams(target_gap_mm=target_gap_mm),
                             meta)
        outcome = runner.run()
        peaks.append(outcome.peak_force_n)
        print(f"  rep {i + 1}/{reps}: peak {outcome.peak_force_n:.2f} N"
              + ("  [ABORTED]" if outcome.aborted else ""))
        if i < reps - 1:
            # The books shift when spread; the operator restores the
            # setup between reps so each rep starts identically.
            input("  reset the array; Enter for next rep > ")

    # ---- summarize today's session ----
    session_mean = mean(peaks)
    session_sd = stdev(peaks) if len(peaks) > 1 else 0.0

    # ---- compare against the baseline (all previous sessions) ----
    store = JsonStore(cfg.data_dir, "sentinel")
    history = store.load()
    prior_means = [r["session_mean_n"] for r in history]

    status, z = "baseline", 0.0
    if len(prior_means) >= BASELINE_MIN_SESSIONS:
        base_mean = mean(prior_means)
        base_sd = stdev(prior_means) if len(prior_means) > 1 else 0.0
        if base_sd > 0:
            # z-score: how many "normal amounts of session-to-session
            # wobble" (baseline SDs) today is away from the baseline.
            z = (session_mean - base_mean) / base_sd
        # THE PRE-REGISTERED HALT RULE: more than 2 SDs = drift.
        status = "halt" if abs(z) > 2.0 else "ok"
    # else: still building the baseline; status stays "baseline".

    # Save today's session to the history (whatever the verdict —
    # halted sessions are part of the record too).
    store.append({
        "session_id": session_id, "peaks_n": peaks,
        "session_mean_n": session_mean, "session_sd_n": session_sd,
        "z_vs_baseline": z, "status": status,
    })

    # ---- report to the operator ----
    _print_chart(prior_means + [session_mean])
    print(f"\nsession mean {session_mean:.2f} N (sd {session_sd:.2f})  "
          f"z = {z:+.2f}  ->  {status.upper()}")
    if status == "halt":
        print("HALT: sentinel drift > 2 SD. Re-measure µ (rig friction-*), "
              "inspect/replace worn units, then re-run the sentinel before "
              "collecting data. (Protocol §4.5.)")
        return False
    if status == "baseline":
        print(f"(building baseline: {len(prior_means) + 1}/"
              f"{BASELINE_MIN_SESSIONS} sessions — halt rule not active yet)")
    return True


def _print_chart(means: List[float], width: int = 40) -> None:
    """Print a bar chart of session means using # characters.

    One row per session; a longer bar = a higher mean peak force.
    Bars are scaled so the lowest session mean gets zero '#' and the
    highest gets `width` of them — so the chart shows RELATIVE drift
    between sessions, which is exactly what the eye should look for:
    a slow slide up or down across the rows.
    """
    if not means:
        return
    lo, hi = min(means), max(means)
    # If all means are identical, hi-lo would be 0 and dividing by it
    # would crash; `or 1.0` substitutes 1.0 in that case.
    span = (hi - lo) or 1.0
    print("\ncontrol chart (session peak-force means):")
    for i, m in enumerate(means):
        # Map this mean onto 0..width '#' characters.
        bar = int((m - lo) / span * width)
        print(f"  s{i + 1:02d} {m:7.2f} N |{'#' * bar}")
