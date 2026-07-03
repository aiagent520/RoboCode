"""Damage-tolerance calibration (protocol §4.3).

Quasi-static press against the vulnerable feature (page edge, cover
corner) of one unit at a time. The rig ramps position slowly while the
operator watches; the operator presses ENTER at the first visible
damage (page fold > 5 mm crease, cover mark). The script records the
force at the mark, backs off immediately, and appends the point to
calibration/damage.json.

The class summary command recomputes the per-class distribution and
F_damage = 10th percentile (the pre-registered definition). All
downstream feasibility work reads F_damage from this file.

Run this with the load cell if at all possible: F_damage is the anchor
of every feasibility claim, and FSR error propagates straight into it.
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
    """One unit. Returns force at damage mark (None if capped/undamaged)."""
    print(f"Damage press — {compliance_class} unit '{unit_id}', "
          f"feature '{feature}'.")
    print("Position the unit against the presser. The ramp starts on Enter;")
    print("press ENTER AGAIN at first visible damage. "
          f"(auto-stop at {force_cap_n:g} N or {max_travel_mm:g} mm)\n")
    input("ready > ")

    marked = threading.Event()
    threading.Thread(target=lambda: (input(), marked.set()),
                     daemon=True).start()

    dt = 1.0 / control_hz
    rig.start_streaming()
    rig.drain_samples()
    start = rig.latest().commanded_mm if rig.latest() else 0.0
    pos = start
    force_at_mark: Optional[float] = None
    stop_reason = "cap"
    try:
        while pos - start < max_travel_mm:
            pos += speed_mm_s * dt
            rig.move_to(pos)
            time.sleep(dt)
            latest = rig.latest()
            f = latest.force_n if latest else 0.0
            print(f"\r  travel {pos - start:5.2f} mm   force {f:6.2f} N   ",
                  end="", flush=True)
            if marked.is_set():
                force_at_mark = f
                stop_reason = "damage_marked"
                break
            if f >= force_cap_n:
                stop_reason = "force_cap"
                break
    finally:
        print()
        rig.move_to(start)          # back off immediately
        time.sleep((pos - start) / max(speed_mm_s * 4, 1e-6))
        rig.stop_streaming()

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
    """Per-class distribution and the pre-registered F_damage (10th pct)."""
    recs = [r for r in JsonStore(data_dir, "damage").load()
            if r["class"] == compliance_class]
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
    f_damage = float(np.percentile(arr, 10))
    print(f"  mean {arr.mean():.2f} N | sd {arr.std(ddof=1) if len(arr) > 1 else 0:.2f}"
          f" | min {arr.min():.2f} | median {np.median(arr):.2f}"
          f" | max {arr.max():.2f}")
    print(f"  F_damage (10th percentile) = {f_damage:.2f} N")
    if censored:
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
