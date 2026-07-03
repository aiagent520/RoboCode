# Shelving Rig — Control & Data Acquisition (Software item #1)

Rig control and logging layer for the gap-creation experiments: Arduino
bridge firmware, hardware-abstracted Python drivers (real + simulated),
the trial-executor state machine, the per-trial HDF5 data writer, the
weekly sync check, and an operator CLI.

## Layout

```
firmware/rig_firmware.ino    Arduino bridge: FSR/HX711 in, Axon servo out
rig/config.py                JSON config: port, servo kinematics, calibration
rig/drivers/base.py          Hardware abstraction (RigInterface, Sample)
rig/drivers/serial_bridge.py Real hardware driver (talks to the firmware)
rig/drivers/simulated.py     Full software sim — run everything with no rig
rig/trial.py                 Trial state machine (APPROACH→ENGAGE→OPEN→HOLD→CLOSE→RETRACT)
rig/datalog.py               One HDF5 file per trial + JSON sidecar (protocol §4.6 schema)
rig/sync_check.py            Weekly step-input skew check (protocol §4.6)
rig/calibrate.py             Interactive force calibration (known masses)
rig/cli.py                   Operator commands
config.example.json          Copy to config.json and edit
```

## Setup

```bash
pip install -r requirements.txt        # pyserial, h5py, numpy
cp config.example.json config.json     # then edit the port
```

Windows ports look like `COM3`; on Mac, `/dev/tty.usbmodem*`.

## Wiring (Arduino Uno/Nano)

| Signal | Pin | Notes |
|---|---|---|
| FSR | A0 | FSR in series with a 10 kΩ resistor to GND (voltage divider from 5 V; A0 at the junction). Pick the resistor so your working force range spans most of 0–1023. |
| Axon servo signal | D9 | Servo powered from a separate 5–6 V supply (never the Arduino 5 V pin); common ground with the Arduino. |
| Axon feedback (optional) | A1 | If your Axon model exposes analog position feedback, wire it here and set `feedback.enabled: true` after calibrating `adc_at_zero` / `mm_per_count`. |
| HX711 load cell (later) | D4 (DT), D5 (SCK) | Set `ENABLE_HX711 1` in the firmware and install the bogde/HX711 library. Note HX711 samples at 10 or 80 Hz — force stream slows accordingly. |

Flash `firmware/rig_firmware.ino` with the Arduino IDE.

## First run — no hardware needed

Every command accepts `--sim`, which runs against a simulated shelf that
follows the paper's candidate force model:

```bash
python -m rig.cli --sim stream
python -m rig.cli --sim trial --fcomp 10 --n 4 --compliance hardcover
python -m rig.cli --sim sync-check
```

A sim trial writes a real HDF5 file into `data/`, so the analysis
pipeline (software item #4/#9) can be developed against these files
immediately — that's also how you satisfy pre-registration item 10
(freeze analysis code against simulated data).

## With hardware

```bash
python -m rig.cli calibrate            # known masses -> adc->N table (saved to config)
python -m rig.cli stream               # sanity check: push on the FSR, watch force
python -m rig.cli sync-check           # weekly; log the report
python -m rig.cli trial --session S001 --index 1 --fcomp 10 --surface matte --n 4 --compliance hardcover
```

The trial command prints per-state transitions, summarizes peak force /
gap / work integrals, prompts for the damage outcome, and writes
`data/S001_trial0001_<timestamp>.h5` plus a JSON sidecar.

## Data file schema (per trial)

- `/samples/` — `t_host`, `t_device`, `force_n`, `force_raw`,
  `position_mm`, `position_raw`, `commanded_mm` (gzip-compressed arrays)
- `/events/` — state transitions and contact/abort marks with timestamps
- attrs — full condition metadata (`session_id`, `f_comp_set_n`,
  `surface`, `n_objects`, `compliance_class`, …) and outcome summary
  (`peak_force_n`, `gap_achieved_mm`, loading/unloading work, abort,
  damage). Raw ADC counts are always stored so trials can be
  re-calibrated retroactively.

## Design decisions to know about

**Abort policy is a plug-in.** `TrialRunner` takes any callable
`policy(samples) -> Optional[str]`. Phase 1 runs with `no_abort`; the
Phase 4 curve-identification abort drops into the same slot with zero
changes to this layer. A hard force ceiling (`hard_force_limit_n`)
always runs underneath regardless of policy.

**Position truth.** With `feedback.enabled: false`, `position_mm` is
the *commanded* position mapped through the servo kinematics — fine for
bring-up, but under load a hobby servo lags/deflects, which corrupts
F(g). Before Phase 1 data collection, either enable the Axon feedback
wire or add an external sensor on the plate, and fill
`servo.table` with a measured mm↔µs calibration (calipers at ~6 pulse
widths) instead of trusting the linear map.

**Sensor upgrade path.** The FSR is adequate for contact detection,
pipeline bring-up, and the sync check. It is NOT adequate for fitting
H1 (repeatability ±10%+, drift, hysteresis — larger than the 15%-of-
F_damage error budget by itself). Recommended upgrade: a 5 kg or 10 kg
beam load cell (TAL220-class, ~$10) + HX711 amp — the firmware hook is
already in place. HX711 tops out at 80 Hz; for quasi-static spreading
at 2 mm/s that's ~40 samples/mm, which is sufficient, but note the
deviation from the protocol's 500 Hz spec in your methods section. If
budget later allows, a Phidgets bridge or ATI Mini40 restores margin.
