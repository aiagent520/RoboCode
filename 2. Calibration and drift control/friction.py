"""Friction measurement (protocol §4.2): tilt test + pull test.

WHAT THIS FILE DOES (plain English)
-----------------------------------
Friction is how much two surfaces resist sliding against each other,
described by the friction coefficient µ (the Greek letter "mu"). The
force model at the heart of this project needs µ as an input, so we
measure it for every batch of book-cover surfaces. Two independent
methods are implemented here:

TILT TEST (no electronics needed):
  Put one object on top of the other and slowly tilt them until the top
  one starts to slide. Physics says the tangent of that angle IS the
  static friction coefficient:  µ_static = tan(θ). The operator reads
  the angle off a protractor and types it in; the script does the math.
  Repeated 10 times per batch and averaged.

PULL TEST (needs the load cell — an FSR can only measure a push, not
an in-line pull):
  A sled of known mass, faced with one surface, sits on the other
  surface. A string connects it through the force sensor. The sled is
  dragged at roughly constant speed (by hand, or by the rig actuator
  with --motorized) while the script records the force. Then:
    µ_static  = breakaway peak force / normal force
                (the big spike needed to get it MOVING)
    µ_kinetic = mean plateau force  / normal force
                (the steady force to KEEP it moving)
  where normal force = sled mass × g (its weight in newtons). The
  "plateau" is taken as the samples after the peak, with 10% trimmed
  off each end to skip the messy transitions.

Both tests append their results to calibration/friction.json together
with the surface batch id and date, so later analysis can look up (or
interpolate between) the µ measurements that bracket any given trial.

HOW TO TWEAK THIS FILE
----------------------
* Number of repetitions: the `reps` argument (default 10).
* Recording window for a hand pull: `window_s` (default 5 seconds).
* Motorized pull distance/speed: `pull_distance_mm`, `pull_speed_mm_s`.
* The "did anything actually happen?" check and the plateau trimming
  live in `_analyze_pull()` at the bottom — the 0.05 and the //10 are
  the numbers to adjust if reps get wrongly discarded or wrongly kept.
"""
from __future__ import annotations

import math
import time
from statistics import mean, stdev
from typing import List, Optional

from ..drivers.base import RigInterface
from .store import JsonStore

# Standard gravity in m/s². Used to convert the sled's mass (grams)
# into its weight (newtons): weight = mass_kg * G.
G = 9.80665


# ---------------------------------------------------------------- tilt
def run_tilt_test(data_dir: str, surface: str, batch: str,
                  reps: int = 10) -> None:
    """Interactive tilt test: the operator tilts and types in angles;
    the script converts each angle to µ and saves the batch summary."""
    print(f"Tilt test — surface '{surface}', batch '{batch}'.")
    print("Raise until sliding starts; enter the angle in degrees.")
    print(f"{reps} repetitions (blank line to stop early).\n")

    # Collect one angle per repetition from the keyboard.
    angles: List[float] = []
    while len(angles) < reps:
        entry = input(f"  rep {len(angles) + 1}/{reps} angle [deg] > ").strip()
        if entry == "":
            break                      # blank line = operator wants to stop
        try:
            angles.append(float(entry))
        except ValueError:
            print("   not a number, try again")   # typo: re-ask, don't crash
    if not angles:
        print("No data; nothing saved.")
        return

    # The physics step: µ = tan(angle). math.tan wants radians, so
    # convert degrees -> radians first.
    mus = [math.tan(math.radians(a)) for a in angles]
    mu_mean = mean(mus)
    # stdev needs at least 2 values; with 1 rep the spread is just 0.
    mu_sd = stdev(mus) if len(mus) > 1 else 0.0

    # Save a record of this batch to calibration/friction.json.
    # The raw angles are stored too, so results can be re-checked later.
    JsonStore(data_dir, "friction").append({
        "method": "tilt", "surface": surface, "batch": batch,
        "n": len(mus), "angles_deg": angles,
        "mu_static_mean": mu_mean, "mu_static_sd": mu_sd,
    })
    print(f"\nµ_static = {mu_mean:.3f} ± {mu_sd:.3f}  (n={len(mus)}) — saved.")


# ---------------------------------------------------------------- pull
def run_pull_test(rig: RigInterface, data_dir: str, surface: str,
                  batch: str, sled_mass_g: float, reps: int = 10,
                  window_s: float = 5.0,
                  motorized: bool = False,
                  pull_distance_mm: float = 20.0,
                  pull_speed_mm_s: float = 4.0) -> None:
    """Interactive pull test. For each rep: record a window of force
    readings while the sled is dragged, then compute µ_static and
    µ_kinetic from the force trace (see the file header for the idea).
    """
    # Normal force = the sled's weight in newtons (grams -> kg -> N).
    normal_n = sled_mass_g / 1000.0 * G
    print(f"Pull test — surface '{surface}', batch '{batch}', "
          f"sled {sled_mass_g:g} g (N = {normal_n:.2f} N), {reps} reps.")
    print("NOTE: requires the in-line load cell; FSR readings of a pull "
          "are not valid.\n")
    store = JsonStore(data_dir, "friction")
    statics: List[float] = []      # one µ_static per successful rep
    kinetics: List[float] = []     # one µ_kinetic per successful rep

    rig.start_streaming()
    # try/finally guarantees streaming gets turned off at the end even
    # if the operator hits Ctrl-C halfway through.
    try:
        for i in range(reps):
            # Wait for the operator to set the sled up, then start.
            input(f"  rep {i + 1}/{reps}: ready sled, press Enter, then pull "
                  f"steadily for ~{window_s:.0f}s..."
                  if not motorized else
                  f"  rep {i + 1}/{reps}: ready sled, press Enter for "
                  f"motorized pull...")
            # Throw away samples that piled up while we were waiting, so
            # the recording contains only THIS pull.
            rig.drain_samples()
            if motorized:
                # Let the rig actuator do the pulling: move out by
                # pull_distance_mm, wait for the move to finish
                # (distance / speed = time), collect the force samples,
                # then move back to where we started.
                start = rig.latest().commanded_mm if rig.latest() else 0.0
                rig.move_to(start + pull_distance_mm)
                time.sleep(pull_distance_mm / pull_speed_mm_s)
                forces = [s.force_n for s in rig.drain_samples()]
                rig.move_to(start)
                time.sleep(pull_distance_mm / pull_speed_mm_s)
            else:
                # Hand pull: just record for window_s seconds while the
                # operator drags the sled.
                time.sleep(window_s)
                forces = [s.force_n for s in rig.drain_samples()]

            # Turn the recorded force trace into the two µ values.
            mu_s, mu_k = _analyze_pull(forces, normal_n)
            if mu_s is None:
                # The analysis couldn't find a believable breakaway
                # peak (sled never moved? recording missed it?).
                print("   no clear breakaway detected — rep discarded")
                continue
            statics.append(mu_s)
            kinetics.append(mu_k)
            print(f"   µ_static {mu_s:.3f}   µ_kinetic {mu_k:.3f}")
    finally:
        rig.stop_streaming()

    if not statics:
        print("No valid reps; nothing saved.")
        return

    # Average across reps and save one summary record for the batch.
    rec = {
        "method": "pull", "surface": surface, "batch": batch,
        "sled_mass_g": sled_mass_g, "n": len(statics),
        "mu_static_mean": mean(statics),
        "mu_static_sd": stdev(statics) if len(statics) > 1 else 0.0,
        "mu_kinetic_mean": mean(kinetics),
        "mu_kinetic_sd": stdev(kinetics) if len(kinetics) > 1 else 0.0,
        "motorized": motorized,
    }
    store.append(rec)
    print(f"\nµ_static  = {rec['mu_static_mean']:.3f} ± {rec['mu_static_sd']:.3f}"
          f"\nµ_kinetic = {rec['mu_kinetic_mean']:.3f} ± "
          f"{rec['mu_kinetic_sd']:.3f}   (n={rec['n']}) — saved.")


def _analyze_pull(forces: List[float], normal_n: float
                  ) -> tuple[Optional[float], Optional[float]]:
    """Breakaway peak -> µ_static; trimmed post-peak plateau -> µ_kinetic.

    Takes the list of force readings from one pull and returns the two
    friction coefficients, or (None, None) if the trace doesn't look
    like a real pull. A real pull looks like this:

        force
          |        peak  <- breakaway: the spike to get it moving
          |        /\\
          |       /  \\_______________   <- plateau: steady sliding
          |      /
          |_____/________________________ time

    Sanity checks (each returns None = "discard this rep"):
    * fewer than 20 samples          -> recording too short to trust
    * peak < 5% of the sled's weight -> nothing actually moved
    * fewer than 10 samples after the peak -> no plateau to measure
    """
    if len(forces) < 20 or normal_n <= 0:
        return None, None
    peak = max(forces)
    if peak < 0.05 * normal_n:              # nothing actually happened
        return None, None
    i_peak = forces.index(peak)             # where in the list the peak is
    tail = forces[i_peak + 1:]              # everything after the peak
    if len(tail) < 10:
        return None, None
    # Trim 10% off each end of the tail: right after the peak the force
    # is still settling, and at the very end the pull is stopping —
    # neither belongs to the steady-sliding plateau. The `or tail`
    # fallback keeps something to average if trimming ate everything.
    trim = max(1, len(tail) // 10)
    plateau = tail[trim:-trim] or tail
    # friction coefficient = friction force / normal force
    return peak / normal_n, mean(plateau) / normal_n
