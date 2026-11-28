#!/usr/bin/env python3
"""
Live camera stream + book-border detection, viewable in any browser.

Run on the Pi (book_borders.py must be in the same folder):
    python3 stream.py

Then open on your Mac:
    http://robotPi5.local:8000

Version 2:
  * Video and detection run in separate threads, so the video stays smooth
    (~30 fps) even though detection is slower.
  * Borders are tracked over time: steadier lines, and the red target no
    longer jumps between borders.
  * Camera autofocus is set to continuous, and you can force a short
    shutter speed to stop motion blur (SHUTTER_US below).
  * The top-right corner shows video fps and detection fps.
"""

import threading
import time

import cv2
from flask import Flask, Response

from book_borders import BorderDetector, BorderTracker, draw, plan_approach, _label

# ============================================================================
# SETTINGS
# ============================================================================
WIDTH, HEIGHT = 640, 480
JPEG_QUALITY = 80
SHUTTER_US = None        # e.g. 8000 = 1/125 s: less motion blur, darker/noisier.
                         # None = camera decides.
TARGET_X = 0.5           # where to look for the target border (0 = left, 1 = right edge)
# ============================================================================

app = Flask(__name__)


# ---------- Camera setup ----------
class Camera:
    def __init__(self):
        self.picam = None
        self.usb = None
        try:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            # "RGB888" in Picamera2 is BGR byte order, which is what OpenCV expects
            config = self.picam.create_video_configuration(
                main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
                controls={"FrameRate": 30},
            )
            self.picam.configure(config)
            self.picam.start()
            self._set_controls()
            print("Using Pi Camera Module")
        except Exception as e:
            print(f"Pi camera not available ({e}); trying USB webcam...")
            self.usb = cv2.VideoCapture(0)
            self.usb.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            self.usb.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            if not self.usb.isOpened():
                raise RuntimeError("No camera found. Check the ribbon cable or USB connection.")
            print("Using USB webcam")

    def _set_controls(self):
        ctrl = {}
        try:
            from libcamera import controls
            ctrl["AfMode"] = controls.AfModeEnum.Continuous      # Camera Module 3 only
        except Exception:
            pass
        if SHUTTER_US:
            ctrl["ExposureTime"] = int(SHUTTER_US)                # gain still adjusts
        for k, v in ctrl.items():
            try:
                self.picam.set_controls({k: v})
            except Exception as e:
                print(f"(camera control {k} not supported: {e})")

    def read(self):
        if self.picam:
            return self.picam.capture_array()
        ok, frame = self.usb.read()
        return frame if ok else None


camera = Camera()

# shared state between threads
frame_lock = threading.Lock()
latest_frame, frame_no = None, 0
result_lock = threading.Lock()
latest_result = None          # (borders, info, target, plan)
latest_plan = None            # read this from your motor-control code
latest_jpeg = None
jpeg_lock = threading.Lock()
stats = {"video_fps": 0.0, "det_fps": 0.0, "det_ms": 0.0}


# ---------- Detection thread: as fast as it can, always on the newest frame ----------
def detect_loop():
    global latest_result, latest_plan
    detector, tracker = BorderDetector(), BorderTracker()
    last_no, t_last = -1, time.time()
    while True:
        with frame_lock:
            frame, no = latest_frame, frame_no
        if frame is None or no == last_no:
            time.sleep(0.005)
            continue
        last_no = no
        t0 = time.time()
        borders, info = detector.detect(frame)
        w = frame.shape[1]
        shown = tracker.update(borders, info, w)
        target = tracker.select_target(shown, TARGET_X * w, w)
        plan = plan_approach(info["pose"], target)
        with result_lock:
            latest_result = (shown, info, target, plan)
            latest_plan = plan
        now = time.time()
        stats["det_ms"] = 0.9 * stats["det_ms"] + 0.1 * (now - t0) * 1000
        stats["det_fps"] = 0.9 * stats["det_fps"] + 0.1 / max(now - t_last, 1e-3)
        t_last = now


# ---------- Video thread: grab every frame, draw the newest results ----------
def capture_loop():
    global latest_frame, frame_no, latest_jpeg
    t_last = time.time()
    while True:
        frame = camera.read()
        if frame is None:
            time.sleep(0.01)
            continue
        with frame_lock:
            latest_frame, frame_no = frame, frame_no + 1
        with result_lock:
            res = latest_result
        out = frame
        if res is not None:
            shown, info, target, plan = res
            out = draw(frame, shown, info, target)
            if plan:
                h = out.shape[0]
                _label(out, f"turn {plan.turn_deg:+.0f}  drive {plan.drive_mm:.0f}mm  "
                            f"final {plan.final_turn_deg:+.0f}  claw {plan.claw_roll_deg:+.0f}",
                       (10, h - 12), (0, 255, 255))
        now = time.time()
        stats["video_fps"] = 0.9 * stats["video_fps"] + 0.1 / max(now - t_last, 1e-3)
        t_last = now
        _label(out, time.strftime("%H:%M:%S"), (10, 22), (0, 255, 0))
        _label(out, f"video {stats['video_fps']:.0f} fps | detect {stats['det_fps']:.0f} fps "
                    f"({stats['det_ms']:.0f} ms)", (out.shape[1] - 290, 22), (255, 255, 255))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with jpeg_lock:
                latest_jpeg = buf.tobytes()


def mjpeg_generator():
    last = None
    while True:
        with jpeg_lock:
            jpeg = latest_jpeg
        if jpeg is not None and jpeg is not last:
            last = jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        time.sleep(1 / 60)


@app.route("/")
def index():
    return ("<html><head><title>Bookbot Camera</title></head>"
            "<body style='margin:0;background:#111;display:flex;justify-content:center'>"
            "<img src='/video' style='max-width:100%;height:auto'></body></html>")


@app.route("/video")
def video():
    return Response(mjpeg_generator(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=detect_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=8000, threaded=True)
