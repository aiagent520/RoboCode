"""Sentinel drift control (protocol §4.5).

At the start of every experimental session: run the fixed reference
configuration (default 10 N, matte, n=4, hardcover) 5 times, take the
session mean of peak spreading force, and compare it against the
running baseline built from all previous sentinel sessions.

Halt rule (pre-registered): if the session mean deviates from the
baseline mean by more than 2 baseline SDs, print HALT — re-measure µ,
inspect/replace worn units — and record the flag. The first 3 sessions
only build the baseline (no halt possible yet).

Also prints an ASCII control chart of session means so drift is
visible at a glance without opening the analysis pipeline.
"""
from __future__ import annotations

from statistics import mean, stdev
from typing import List

from ..config import RigConfig
from ..datalog import ConditionMeta
from ..drivers.base import RigInterface
from ..trial import TrialParams, TrialRunner
from .store import JsonStore

BASELINE_MIN_SESSIONS = 3


def run_sentinel(rig: RigInterface, cfg: RigConfig, session_id: str,
                 reps: int = 5,
                 f_comp_n: float = 10.0, surface: str = "matte",
                 n_objects: int = 4, compliance_class: str = "hardcover",
                 target_gap_mm: float = 25.0) -> bool:
    """Returns True if OK to proceed, False on HALT."""
    print(f"Sentinel — session {session_id}: {reps} reps of the reference "
          f"condition ({f_comp_n:g} N, {surface}, n={n_objects}, "
          f"{compliance_class}).")
    input("Set up the reference configuration; Enter to start > ")

    peaks: List[float] = []
    for i in range(reps):
        meta = ConditionMeta(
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
            input("  reset the array; Enter for next rep > ")

    session_mean = mean(peaks)
    session_sd = stdev(peaks) if len(peaks) > 1 else 0.0

    store = JsonStore(cfg.data_dir, "sentinel")
    history = store.load()
    prior_means = [r["session_mean_n"] for r in history]

    status, z = "baseline", 0.0
    if len(prior_means) >= BASELINE_MIN_SESSIONS:
        base_mean = mean(prior_means)
        base_sd = stdev(prior_means) if len(prior_means) > 1 else 0.0
        if base_sd > 0:
            z = (session_mean - base_mean) / base_sd
        status = "halt" if abs(z) > 2.0 else "ok"

    store.append({
        "session_id": session_id, "peaks_n": peaks,
        "session_mean_n": session_mean, "session_sd_n": session_sd,
        "z_vs_baseline": z, "status": status,
    })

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
    if not means:
        return
    lo, hi = min(means), max(means)
    span = (hi - lo) or 1.0
    print("\ncontrol chart (session peak-force means):")
    for i, m in enumerate(means):
        bar = int((m - lo) / span * width)
        print(f"  s{i + 1:02d} {m:7.2f} N |{'#' * bar}")
