"""Damage-tolerance calibration (protocol §4.3).

WHAT THIS FILE DOES (plain English)
-----------------------------------
Before the robot can promise "I will never push hard enough to damage
a book", we have to measure how much force it actually takes to damage
one. That threshold is called F_damage, and it anchors every safety and
feasibility claim in the project.

The measurement (`run_damage_press`), one sacrificial unit at a time:
  1. The operator positions the unit's vulnerable feature (a page edge
     or a cover corner) against the presser.
  2. The rig ramps forward very slowly while the operator watches
     closely and the live force reading prints on screen.
  3. The moment the operator sees the FIRST visible damage (a page
     fold with a crease longer than 5 mm, or a mark on the cover),
     they press ENTER. The script records the force at that instant
     and immediately backs off.
  4. If nothing gets damaged before the force cap (30 N) or the travel
     limit (20 mm), the press stops anyway and the unit is recorded as
     having SURVIVED — in statistics jargon, "right-censored", meaning
     "its damage force is somewhere above what we tested, we just
     don't know where."

Every press appends one record to calibration/damage.json. Then
`summarize_class` looks at all records for a class (e.g. "paperback")
and computes F_damage as the 10th percentile of the damage forces —
the force that only the most fragile 10% of units would be damaged by.
Using a low percentile rather than the average is deliberate and
pre-registered: it makes the safety threshold protective of the
fragile units, not just the typical one.

A HUMAN-MARKED MEASUREMENT + A BACKGROUND THREAD
------------------------------------------------
The tricky programming bit: the script must move the rig AND listen
for the operator's ENTER press at the same time. `input()` normally
freezes the whole program until ENTER arrives — so instead we run
`input()` on a separate background thread. That thread sits frozen
waiting for ENTER, while the main loop keeps ramping; when ENTER
arrives, the thread sets a shared flag (`marked`, a threading.Event)
that the main loop checks on every step.

HOW TO TWEAK THIS FILE
----------------------
* speed_mm_s (0.5) — ramp speed. Slower = more precise force-at-damage
  (the operator's ~0.3 s reaction time translates to less force change).
* force_cap_n (30.0) / max_travel_mm (20.0) — the auto-stop limits.
* feature ("page_edge") — which vulnerable part is being pressed;
  it's just a label stored with the record.
* The 10th-percentile definition of F_damage is in `summarize_class`
  (np.percentile(arr, 10)) — but note it is pre-registered, so it
  should NOT be changed once real data collection starts.
"""
from __future__ import annotations

import threading
import time
from typing import List, Optional

import numpy as np

from ..drivers.base import RigInterface
from .store import JsonStore


def run_damage_press(rig: RigInterface, data_dir: str,
                     compliance_class: str, unit_id: str,
                     feature: str = "page_edge",
                     speed_mm_s: float = 0.5,
                     force_cap_n: float = 30.0,
                     max_travel_mm: float = 20.0,
                     control_hz: float = 50.0) -> Optional[float]:
    """Press one unit. Returns the force at the damage mark, or None if
    the press hit a cap with no damage (the unit survived)."""
    print(f"Damage press — {compliance_class} unit '{unit_id}', "
          f"feature '{feature}'.")
    print("Position the unit against the presser. The ramp starts on Enter;")
    print("press ENTER AGAIN at first visible damage. "
          f"(auto-stop at {force_cap_n:g} N or {max_travel_mm:g} mm)\n")
    input("ready > ")

    # Start the background ENTER-listener (see the file header).
    # The lambda runs input() (freezes until ENTER) then sets the flag.
    # daemon=True: if the program exits, don't wait for this thread.
    marked = threading.Event()
    threading.Thread(target=lambda: (input(), marked.set()),
                     daemon=True).start()

    dt = 1.0 / control_hz          # seconds per control-loop step
    rig.start_streaming()
    rig.drain_samples()            # discard stale samples
    # Remember the starting position so we can back off to it.
    start = rig.latest().commanded_mm if rig.latest() else 0.0
    pos = start
    force_at_mark: Optional[float] = None
    stop_reason = "cap"            # will be overwritten by whichever stop fires
    # try/finally: the back-off ALWAYS happens, even on Ctrl-C.
    try:
        # ---- the ramp: tiny step, read force, check stops, repeat ----
        while pos - start < max_travel_mm:
            pos += speed_mm_s * dt
            rig.move_to(pos)
            time.sleep(dt)
            latest = rig.latest()
            f = latest.force_n if latest else 0.0
            # Live readout. The "\r" returns to the start of the same
            # line so the numbers update in place instead of scrolling.
            print(f"\r  travel {pos - start:5.2f} mm   force {f:6.2f} N   ",
                  end="", flush=True)
            # Stop condition 1: the operator saw damage and hit ENTER.
            if marked.is_set():
                force_at_mark = f
                stop_reason = "damage_marked"
                break
            # Stop condition 2: the safety force cap.
            if f >= force_cap_n:
                stop_reason = "force_cap"
                break
            # Stop condition 3 is the while-condition itself (travel cap).
    finally:
        print()                     # move off the live-readout line
        rig.move_to(start)          # back off immediately
        # Give the servo time to get home (moving 4x the press speed).
        time.sleep((pos - start) / max(speed_mm_s * 4, 1e-6))
        rig.stop_streaming()

    # Record the press — including survivals. "No damage up to 30 N"
    # is real information and the summary needs to know about it.
    JsonStore(data_dir, "damage").append({
        "class": compliance_class, "unit_id": unit_id, "feature": feature,
        "force_at_damage_n": force_at_mark, "stop_reason": stop_reason,
        "speed_mm_s": speed_mm_s, "force_cap_n": force_cap_n,
    })
    if force_at_mark is not None:
        print(f"damage at {force_at_mark:.2f} N — recorded.")
    else:
        print(f"stopped ({stop_reason}) with no damage marked — recorded "
              "as right-censored (unit survived to the cap).")
    return force_at_mark


def summarize_class(data_dir: str, compliance_class: str) -> None:
    """Recompute the damage-force distribution for one class and print
    the pre-registered F_damage (10th percentile). Also saves the
    summary so downstream feasibility code can read it from file."""
    # Load every damage record, keep only this class.
    recs = [r for r in JsonStore(data_dir, "damage").load()
            if r["class"] == compliance_class]
    # Split into "actually damaged" (a force number) vs "survived to
    # the cap" (force_at_damage_n is None).
    forces = [r["force_at_damage_n"] for r in recs
              if r["force_at_damage_n"] is not None]
    censored = len(recs) - len(forces)
    print(f"Class '{compliance_class}': {len(recs)} tests "
          f"({len(forces)} damaged, {censored} survived to cap).")
    if len(forces) < 5:
        print("Fewer than 5 damage points — F_damage not yet reliable "
              "(protocol wants 15 units per class).")
    if not forces:
        return

    arr = np.array(forces)
    # THE key number: 10% of tested units were damaged at or below this
    # force. Keeping the robot's forces under it protects even the
    # fragile end of the population.
    f_damage = float(np.percentile(arr, 10))
    # ddof=1 = the "sample" standard deviation (the usual choice when
    # the data is a sample of a larger population, as here).
    print(f"  mean {arr.mean():.2f} N | sd {arr.std(ddof=1) if len(arr) > 1 else 0:.2f}"
          f" | min {arr.min():.2f} | median {np.median(arr):.2f}"
          f" | max {arr.max():.2f}")
    print(f"  F_damage (10th percentile) = {f_damage:.2f} N")
    if censored:
        # Survivors were excluded from the percentile above. That is
        # fine (even conservative) as long as the caps were HIGH — the
        # excluded units were sturdy ones. If any press was capped at
        # an unusually LOW force, this warning says to go check.
        print(f"  NOTE: {censored} right-censored unit(s) make this "
              "10th percentile conservative-biased LOW only if caps were "
              "below typical damage forces; review stop_reason entries.")
    JsonStore(data_dir, "damage_summary").append({
        "class": compliance_class, "n_damaged": len(forces),
        "n_censored": censored, "f_damage_p10_n": f_damage,
        "mean_n": float(arr.mean()),
        "sd_n": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    })
    print("  summary saved to calibration/damage_summary.json")
