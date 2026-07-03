"""Serial driver: talks to firmware/rig_firmware.ino over USB serial.

WHAT THIS FILE DOES (plain English)
-----------------------------------
This is the "translator" between the Python side of the project and the
Arduino that actually reads the sensors and moves the servo. The two
sides talk over the USB cable using short text lines (the exact
commands are documented at the top of rig_firmware.ino). This class
hides all of that: the rest of the Python code just calls friendly
methods like `move_to(12.5)` or `drain_samples()` and never sees the
raw text protocol.

Three ideas in this file are worth understanding before reading on:

1. BACKGROUND THREAD. The Arduino streams sensor readings hundreds of
   times per second, and someone has to be reading them constantly or
   the data piles up and is lost. So this class starts a second thread
   (a mini-program running at the same time as the main one) whose only
   job is `_read_loop`: read each incoming line, parse it, and store it
   in a buffer. The main program then grabs the buffered samples
   whenever it likes with `drain_samples()`.

2. LOCKS. When two threads touch the same list at the same time you
   can get corrupted data. `self._lock` is a mutual-exclusion lock:
   any code that touches the sample buffer first does
   `with self._lock:` — which means "wait until nobody else is in
   here, then let me in and keep everyone else out until I'm done."

3. CLOCK SYNC. The Arduino has its own clock (milliseconds since it
   powered on) and the computer has another. To put both on one
   timeline we "ping" the Arduino several times, measure how long each
   round trip takes, and trust the fastest ping the most (least delay
   = most accurate). That gives a single offset number used to convert
   Arduino time into computer time.

HOW TO TWEAK THIS FILE
----------------------
* The serial port name, baud rate, sample rate, and all sensor
  calibration numbers come from the config file (RigConfig) — change
  them there, not here.
* If commands seem to time out on a slow machine, raise the `timeout`
  default in `_command()`.
* `ping_clock(n=10)` — raise n for a slightly better clock estimate at
  the cost of a slower connect.
"""
from __future__ import annotations

import threading
import time
from typing import List, Optional

try:
    import serial  # pyserial — the library that talks to USB serial ports
except ImportError:  # allow sim-only use without pyserial installed
    serial = None


from ..config import RigConfig
from .base import RigInterface, Sample


class SerialRig(RigInterface):
    """The real-hardware driver. Implements the same RigInterface as the
    simulator, so the rest of the code can't tell (and doesn't care)
    which one it is using."""

    def __init__(self, cfg: RigConfig):
        # Fail early with a helpful message if pyserial isn't installed.
        if serial is None:
            raise RuntimeError("pyserial is not installed: pip install pyserial")
        self.cfg = cfg
        self.ser: Optional["serial.Serial"] = None   # the open USB port (later)
        self._buf: List[Sample] = []      # samples waiting to be collected
        self._latest: Optional[Sample] = None   # most recent single sample
        self._lock = threading.Lock()     # guards _buf and _latest (see header)
        self._reader: Optional[threading.Thread] = None  # background thread
        self._running = False             # flag telling the thread to keep going
        self._clock_offset = 0.0          # host_s = device_ms/1000 + offset
        self._commanded_mm = 0.0          # last position we told the servo to go to
        # An Event is a thread-safe flag: the reader thread "sets" it when
        # an acknowledgement arrives, and _command() waits for that.
        self._ack = threading.Event()
        self._last_ack = ""
        self.has_position_feedback = cfg.feedback.enabled

    # ---------------- lifecycle ----------------
    # Opening and closing the connection to the Arduino.

    def connect(self) -> None:
        """Open the USB port, start the reader thread, and check that
        the thing on the other end really is our firmware."""
        self.ser = serial.Serial(self.cfg.port, self.cfg.baud, timeout=0.1)
        # Opening the port makes most Arduinos reboot; give the board
        # two seconds to finish starting up before we talk to it.
        time.sleep(2.0)                    # Arduino auto-reset on open
        self.ser.reset_input_buffer()      # throw away any startup garbage
        self._running = True
        # daemon=True means "don't let this thread keep the program
        # alive if the main program exits".
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        # "I" asks the firmware to identify itself; it must answer "RIG,...".
        ident = self._command("I", expect="RIG")
        if not ident.startswith("RIG"):
            raise RuntimeError(f"Unexpected identity from firmware: {ident!r}")
        # "R,<hz>" sets how many sensor samples per second to stream.
        self._command(f"R,{self.cfg.sample_rate_hz}", expect="K")
        self.ping_clock()                  # line up the two clocks

    def close(self) -> None:
        """Shut down cleanly: e-stop the servo, stop the reader thread,
        close the port. Safe to call even if things half-failed."""
        try:
            if self.ser:
                self._send("E")            # soft e-stop / detach the servo
        finally:
            self._running = False          # tells _read_loop to exit
            if self._reader:
                self._reader.join(timeout=1.0)   # wait for it to finish
            if self.ser:
                self.ser.close()
                self.ser = None

    # ---------------- streaming ----------------
    # Turning the flow of sensor samples on/off and collecting them.

    def start_streaming(self) -> None:
        """Clear old samples and tell the firmware to start streaming."""
        with self._lock:
            self._buf.clear()
        self._command("G", expect="K")     # G = "go"

    def stop_streaming(self) -> None:
        self._command("X", expect="K")     # X = "stop"

    def drain_samples(self) -> List[Sample]:
        """Hand over everything in the buffer and empty it.

        The swap trick below (`out, self._buf = self._buf, []`) replaces
        the buffer with a fresh empty list in one step, so the lock is
        held for as short a time as possible.
        """
        with self._lock:
            out, self._buf = self._buf, []
        return out

    def latest(self) -> Optional[Sample]:
        """Just the single most recent sample (or None before any arrive)."""
        with self._lock:
            return self._latest

    # ---------------- motion ----------------
    # Telling the servo where to go.

    def move_to(self, position_mm: float) -> None:
        """Move the spreader to a position given in millimetres.

        The servo itself doesn't understand millimetres — it understands
        pulse widths in microseconds (µs). The conversion between the
        two (the "servo kinematics") lives in the config, so fixing the
        calibration never requires touching this file.
        """
        us = self.cfg.servo.mm_to_us(position_mm)
        self._commanded_mm = position_mm
        self._command(f"M,{int(round(us))}", expect="K")

    def stop(self) -> None:
        # A hobby servo has no real "stop" — it always pushes toward its
        # last commanded position. So "stop" = re-send the current
        # target, i.e. "hold right where you were told to be".
        self._command(f"M,{int(round(self.cfg.servo.mm_to_us(self._commanded_mm)))}",
                      expect="K")

    def release(self) -> None:
        """Detach the servo so it goes limp (used by the safety stop)."""
        self._command("D", expect="K")

    # ---------------- clock sync ----------------
    def ping_clock(self, n: int = 10) -> float:
        """Estimate host<->device clock offset from n pings (best-RTT wins).

        For each ping we note the time just before sending (t0) and just
        after the reply arrives (t1). The Arduino's reply contains ITS
        clock reading, which happened roughly midway between t0 and t1.
        So:  offset = midpoint(t0, t1) - arduino_time.
        Pings with a small round-trip time (RTT) had little delay, so
        their midpoint guess is most trustworthy — we keep the offset
        from the fastest ping only.
        """
        best_rtt = float("inf")            # infinity: any real RTT beats it
        best_offset = 0.0
        for _ in range(n):
            t0 = time.monotonic()
            reply = self._command("P", expect="A")   # reply is "A,<millis>"
            t1 = time.monotonic()
            rtt = t1 - t0
            device_ms = float(reply.split(",")[1])
            mid = (t0 + t1) / 2.0
            if rtt < best_rtt:
                best_rtt = rtt
                best_offset = mid - device_ms / 1000.0
        self._clock_offset = best_offset
        return best_offset

    # ---------------- internals ----------------
    # Low-level plumbing. The leading underscores mean "used only
    # inside this class".

    def _send(self, line: str) -> None:
        """Write one text line to the Arduino (adds the newline)."""
        assert self.ser is not None
        self.ser.write((line + "\n").encode("ascii"))

    def _command(self, line: str, expect: str, timeout: float = 1.0) -> str:
        """Send a command and wait for its acknowledgement line.

        `expect` is the prefix the reply must start with (e.g. "K" for
        a normal OK). The reader thread is the one that actually sees
        the reply; it sets the `_ack` event, which wakes us up here.
        If no reply arrives within `timeout` seconds, something is
        wrong (unplugged cable? crashed firmware?) and we raise an
        error rather than hang forever.
        """
        self._ack.clear()                  # reset the flag before sending
        self._expect_prefix = expect
        self._send(line)
        if not self._ack.wait(timeout):    # block until reply or timeout
            raise TimeoutError(f"No ack for command {line!r}")
        return self._last_ack

    def _read_loop(self) -> None:
        """THE BACKGROUND THREAD. Runs continuously from connect() to
        close(), reading one line at a time from the Arduino.

        Two kinds of lines can arrive:
        * "S,..."  = a sensor sample  -> parsed by _handle_sample()
        * anything else = a reply to a command (ack/identity/error)
          -> if it starts with the prefix _command() is waiting for,
          store it and set the event so _command() wakes up.
        """
        assert self.ser is not None
        while self._running:
            try:
                raw = self.ser.readline()
            except Exception:
                break                      # port closed/unplugged: thread ends
            if not raw:
                continue                   # timeout with no data: try again
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith("S,"):
                self._handle_sample(line)
            elif line:
                # ack / identity / error lines
                if getattr(self, "_expect_prefix", None) and \
                        line.startswith(self._expect_prefix):
                    self._last_ack = line
                    self._ack.set()        # wake up the waiting _command()

    def _handle_sample(self, line: str) -> None:
        """Turn one raw sample line into a Sample object.

        The line looks like:  S,<millis>,<fsr_raw>,<feedback_raw>,<pulse_us>
        (plus an extra field at the end if the HX711 load cell is on).
        Bad or truncated lines are silently skipped — with a serial
        stream running at full speed, an occasional garbled line is
        normal and not worth crashing over.
        """
        parts = line.split(",")
        if len(parts) < 5:
            return
        try:
            dev_ms = float(parts[1])       # Arduino clock, milliseconds
            fsr_raw = float(parts[2])      # force sensor, raw ADC counts
            fb_raw = float(parts[3])       # servo position feedback, raw
            pulse_us = float(parts[4])     # pulse width we sent the servo
            # If HX711 is enabled the raw load-cell count replaces the FSR
            # as the force channel (parts[5]).
            force_raw = float(parts[5]) if len(parts) > 5 else fsr_raw
        except ValueError:
            return                         # garbled numbers: skip this line
        # Convert Arduino time to host time using the ping_clock offset.
        t_dev = dev_ms / 1000.0 + self._clock_offset
        if self.cfg.feedback.enabled:
            # Real measured position: convert raw ADC counts to mm using
            # the calibration values from the config.
            pos_mm = (fb_raw - self.cfg.feedback.adc_at_zero) * \
                     self.cfg.feedback.mm_per_count
            pos_raw = fb_raw
        else:
            # No feedback wire: fall back to where we TOLD the servo to
            # go. Fine for bring-up; see the README for why this is not
            # good enough for real data collection.
            pos_mm = self.cfg.servo.us_to_mm(pulse_us)   # commanded as proxy
            pos_raw = pulse_us
        s = Sample(
            t_host=time.monotonic(),       # when the host received it
            t_device=t_dev,                # when the Arduino measured it
            force_n=self.cfg.force.to_newtons(force_raw),  # calibrated force
            force_raw=force_raw,           # raw counts kept for re-calibration
            position_mm=pos_mm,
            position_raw=pos_raw,
            commanded_mm=self._commanded_mm,
        )
        with self._lock:                   # see "LOCKS" in the file header
            self._buf.append(s)
            self._latest = s
