"""Compliance quantification (protocol §4.4).

WHAT THIS FILE DOES (plain English)
-----------------------------------
"Compliance" is how squishy an object is; its opposite is "stiffness".
A paperback is squishy (low stiffness), a hardcover is rigid (high
stiffness). Instead of only labelling each book with a rough category
("hardcover" / "paperback"), this script measures an actual NUMBER for
each individual unit: its stiffness in newtons per millimetre (N/mm) —
how many newtons of force it pushes back with for every millimetre you
squeeze it.

The measurement ("face-on light press"):
  1. The rig presses very slowly (0.5 mm/s) into the flat face of the
     object.
  2. It notes the position where it first feels contact (force rises
     past a small threshold).
  3. It keeps pressing until EITHER the force reaches 5 N OR it has
     pressed 3 mm past the contact point — whichever comes first. Both
     limits exist to keep the press gentle and non-damaging.
  4. It backs off, then fits a straight line to the force-vs-position
     data from the pressing phase (least squares — the standard
     best-fit line). The SLOPE of that line is the stiffness:
     "for each extra mm, the force rose by <slope> newtons."

The result is appended to calibration/compliance.json per unit. In the
statistical models this measured number replaces the coarse category
bins, which makes the model fits much more informative.

HOW TO TWEAK THIS FILE
----------------------
All knobs are keyword arguments of run_compliance_probe(), so you can
change them per-call without editing the code:
* contact_threshold_n (0.3 N) — force that counts as "touching".
  Raise it if sensor noise triggers false contacts.
* depth_mm (3.0) and force_cap_n (5.0) — how deep/hard the press may
  go. Lower them for delicate objects.
* speed_mm_s (0.5) — press speed. Keep slow: the model assumes a
  gentle, "quasi-static" press.
* max_travel_mm (15.0) — give-up distance if contact is never found.
* interactive (True) — set False when another script calls this
  automatically and no human is at the keyboard.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from ..drivers.base import RigInterface
from .store import JsonStore


def run_compliance_probe(rig: RigInterface, data_dir: str,
                         compliance_class: str, unit_id: str,
                         contact_threshold_n: float = 0.3,
                         depth_mm: float = 3.0,
                         force_cap_n: float = 5.0,
                         speed_mm_s: float = 0.5,
                         max_travel_mm: float = 15.0,
                         control_hz: float = 50.0,
                         interactive: bool = True) -> Optional[float]:
    """Measure one unit. Returns fitted stiffness in N/mm
    (None if contact was never found or the fit wasn't possible)."""
    if interactive:
        print(f"Compliance probe — {compliance_class} unit '{unit_id}'.")
        input("Position the unit face-on to the presser; Enter to start > ")

    # dt = seconds per control-loop step (1/50 = 0.02 s at the default).
    dt = 1.0 / control_hz
    rig.start_streaming()
    rig.drain_samples()            # discard stale samples from before now
    # Remember where we started so we can return there afterwards.
    start = rig.latest().commanded_mm if rig.latest() else 0.0
    pos = start
    contact_mm: Optional[float] = None    # position where contact happened

    # ---- the press: creep forward until a stop condition fires ----
    # try/finally guarantees the back-off and stream shutdown happen
    # even if the operator hits Ctrl-C mid-press.
    try:
        while pos - start < max_travel_mm:
            pos += speed_mm_s * dt         # one tiny step forward
            rig.move_to(pos)
            time.sleep(dt)
            latest = rig.latest()
            f = latest.force_n if latest else 0.0
            # First time the force crosses the threshold = contact.
            # We record the MEASURED position, not the commanded one.
            if contact_mm is None and f >= contact_threshold_n:
                contact_mm = latest.position_mm
            # After contact: stop at the force cap or the target depth,
            # whichever comes first.
            if contact_mm is not None and (
                    f >= force_cap_n or
                    (latest.position_mm - contact_mm) >= depth_mm):
                break
        # Collect every sample recorded during the press for the fit.
        samples = rig.drain_samples()
    finally:
        # Back off to the start. The sleep gives the servo time to get
        # there (distance / speed, moving 4x faster than the press;
        # max(..., 1e-6) just avoids a divide-by-zero).
        rig.move_to(start)
        time.sleep((pos - start) / max(speed_mm_s * 4, 1e-6))
        rig.stop_streaming()

    if contact_mm is None:
        if interactive:
            print("No contact detected within travel — nothing saved.")
        return None

    # ---- the fit: force vs position, straight line, keep the slope ----
    # Turn the samples into two numpy arrays: g = positions, f = forces.
    g = np.array([s.position_mm for s in samples])
    f = np.array([s.force_n for s in samples])
    # Keep only the samples that belong to the press itself:
    #   at or past the contact point,
    #   not deeper than the target depth,
    #   with a force clearly above the noise floor (half the threshold).
    # `mask` is an array of True/False, one per sample.
    mask = (g >= contact_mm) & (g <= contact_mm + depth_mm) & \
           (f >= contact_threshold_n * 0.5)
    if mask.sum() < 10:                    # fewer than 10 usable points?
        if interactive:
            print("Too few post-contact samples to fit — nothing saved.")
        return None
    # np.polyfit(..., 1) fits a degree-1 polynomial, i.e. a straight
    # line f = slope*g + intercept. The slope IS the stiffness.
    slope, intercept = np.polyfit(g[mask], f[mask], 1)
    # RMSE (root-mean-square error) = the typical distance between the
    # data points and the fitted line. Small RMSE = the press really
    # was a clean straight line = trustworthy stiffness number.
    resid = f[mask] - (slope * g[mask] + intercept)
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    # Save the result plus the settings used, so any measurement can be
    # audited or reproduced later.
    JsonStore(data_dir, "compliance").append({
        "class": compliance_class, "unit_id": unit_id,
        "stiffness_n_per_mm": float(slope),
        "fit_rmse_n": rmse, "n_samples": int(mask.sum()),
        "contact_threshold_n": contact_threshold_n,
        "depth_mm": depth_mm, "force_cap_n": force_cap_n,
    })
    if interactive:
        print(f"stiffness = {slope:.3f} N/mm  (fit RMSE {rmse:.3f} N, "
              f"{int(mask.sum())} samples) — saved.")
    return float(slope)
