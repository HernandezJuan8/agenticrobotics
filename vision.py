"""
vision.py - camera + AI HAT object detection for the robot.

Runs YOLOv8 (COCO, 80 classes) on the Hailo NPU in a background thread and
keeps a brain.SceneState up to date with a short summary such as
"1 person (center), 1 cup (right)". Detections are smoothed over the last
second so one flickery frame doesn't change what Gemma is told.

Test on its own (prints what the camera sees once a second):
    python vision.py

Use from your main program:
    scene = SceneState()
    vision = Vision(scene); vision.start()
    ...
    scene.get()                       # -> "1 person (center), 1 laptop (left)"
    vision.snapshot("turn_001.jpg")   # save the frame the detector is looking at

Settings (environment variables):
    HAILO_MODEL   path to the .hef  (default: YOLOv8s built for the Hailo-8L / 13 TOPS HAT)
    SCORE_THRESH  minimum confidence (default 0.5)
    VISION_FPS    detection rate (default 10)
    PREVIEW_PORT  live view for demos (see preview.py); 0 = off (default)
"""

import os
import threading
import time
from collections import Counter, deque

import numpy as np

MODEL = os.environ.get("HAILO_MODEL", "/usr/share/hailo-models/yolov8s_h8l.hef")
SCORE_THRESH = float(os.environ.get("SCORE_THRESH", "0.5"))
VISION_FPS = float(os.environ.get("VISION_FPS", "10"))
MAIN_SIZE = (1280, 960)     # full-quality stream, used for snapshots
SMOOTH_SECONDS = 1.0        # how much history to smooth over
PREVIEW_PORT = int(os.environ.get("PREVIEW_PORT", "0"))
MIN_PRESENCE = 0.4         # object must appear in 40% of recent frames to count

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def extract_boxes(hailo_output, class_names=COCO_CLASSES, threshold=SCORE_THRESH):
    """Like extract_detections, but keeps the box: (label, score, x0, y0, x1, y1) in 0..1."""
    if len(hailo_output) == 1 and len(class_names) > 1:
        hailo_output = hailo_output[0]
    results = []
    for class_id, detections in enumerate(hailo_output):
        if class_id >= len(class_names):
            break
        for det in detections:
            score = float(det[4])
            if score >= threshold:
                y0, x0, y1, x1 = (float(v) for v in det[:4])
                results.append((class_names[class_id], score, x0, y0, x1, y1))
    return results


def extract_detections(hailo_output, class_names=COCO_CLASSES, threshold=SCORE_THRESH):
    """Parse the Hailo NMS output into (label, score, x_center) tuples.

    The YOLOv8 .hef files have NMS built in: the output is one list per class,
    and each detection is [y_min, x_min, y_max, x_max, score] in 0..1 units.
    x_center is therefore 0 (left edge) .. 1 (right edge) of the camera view.
    """
    if len(hailo_output) == 1 and len(class_names) > 1:
        hailo_output = hailo_output[0]          # older HailoRT wraps it once more
    results = []
    for class_id, detections in enumerate(hailo_output):
        if class_id >= len(class_names):
            break
        for det in detections:
            score = float(det[4])
            if score >= threshold:
                y0, x0, y1, x1 = (float(v) for v in det[:4])
                results.append((class_names[class_id], score, (x0 + x1) / 2))
    return results


def stable_detections(history, min_presence=MIN_PRESENCE):
    """Smooth detections over recent frames.

    history: sequence of per-frame detection lists (oldest first).
    An object type counts only if it shows up in at least `min_presence` of the
    frames; its count is the most common count among those frames, and its
    positions come from the most recent frame that contains it.
    """
    frames = list(history)
    if not frames:
        return []
    labels = {d[0] for frame in frames for d in frame}
    out = []
    for label in labels:
        counts = [sum(1 for d in frame if d[0] == label) for frame in frames]
        present = [c for c in counts if c > 0]
        if len(present) < min_presence * len(frames):
            continue
        count = Counter(present).most_common(1)[0][0]
        latest = next(f for f in reversed(frames) if any(d[0] == label for d in f))
        best = sorted((d for d in latest if d[0] == label), key=lambda d: -d[1])
        out.extend(best[:count])
    return out


class Vision(threading.Thread):
    """Background thread: camera -> Hailo YOLOv8 -> SceneState."""

    def __init__(self, scene, model=MODEL, fps=VISION_FPS, threshold=SCORE_THRESH):
        super().__init__(daemon=True)
        self.scene = scene
        self.model = model
        self.period = 1.0 / fps
        self.threshold = threshold
        self.history = deque(maxlen=max(1, int(SMOOTH_SECONDS * fps)))
        self.latest = []                # smoothed detections from the last frame
        self.fps_measured = 0.0
        self.error = None
        self.ready = threading.Event()  # set once the camera is running (or failed)
        self._halt = threading.Event()
        self._snap_lock = threading.Lock()
        self._snap_path = None
        self._snap_done = threading.Event()
        # live view (preview.py): latest frame + raw boxes; robot.py fills `overlay`
        self.overlay = {"mood": "", "heard": "", "says": ""}
        self.preview_frame = None
        self.preview_boxes = []

    def snapshot(self, path, timeout=2.0):
        """Save the full-resolution frame the detector is currently using.
        Returns True if the file was written."""
        if not self.is_alive() or self.error:
            return False
        with self._snap_lock:
            self._snap_done.clear()
            self._snap_path = str(path)
            ok = self._snap_done.wait(timeout)
            self._snap_path = None
            return ok

    def stop(self):
        self._halt.set()

    def run(self):
        try:
            from picamera2 import Picamera2
            from picamera2.devices import Hailo

            with Hailo(self.model) as hailo:
                model_h, model_w, _ = hailo.get_input_shape()
                with Picamera2() as picam2:
                    config = picam2.create_preview_configuration(
                        main={"size": MAIN_SIZE, "format": "XRGB8888"},
                        lores={"size": (model_w, model_h), "format": "RGB888"},
                        controls={"FrameRate": 30},
                    )
                    picam2.configure(config)
                    picam2.start()
                    print(f"[vision] camera running, model {os.path.basename(self.model)} "
                          f"({model_w}x{model_h})")
                    self.ready.set()
                    if PREVIEW_PORT:
                        try:
                            import preview
                            preview.start(self, PREVIEW_PORT)
                        except Exception as e:
                            print(f"[vision] live view off: {e!r}")
                    self._loop(picam2, hailo)
        except Exception as e:
            self.error = e
            print(f"[vision] stopped: {e!r}")
        finally:
            self.ready.set()

    def _loop(self, picam2, hailo):
        last = time.monotonic()
        while not self._halt.is_set():
            started = time.monotonic()
            request = picam2.capture_request()
            try:
                frame = request.make_array("lores")
                if self._snap_path:
                    request.save("main", self._snap_path)
                    self._snap_done.set()
            finally:
                request.release()

            # Picamera2's "RGB888" is stored B,G,R; the model wants R,G,B.
            rgb = np.ascontiguousarray(frame[:, :, :3][:, :, ::-1])
            boxes = extract_boxes(hailo.run(rgb), COCO_CLASSES, self.threshold)
            raw = [(b[0], b[1], (b[2] + b[4]) / 2) for b in boxes]   # same as extract_detections
            self.preview_frame, self.preview_boxes = frame, boxes
            self.history.append(raw)
            self.latest = stable_detections(self.history)
            self.scene.update(self.latest, frame_width=1.0)

            now = time.monotonic()
            inst = 1.0 / max(now - last, 1e-6)
            self.fps_measured = inst if not self.fps_measured else 0.9 * self.fps_measured + 0.1 * inst
            last = now
            time.sleep(max(0.0, self.period - (now - started)))


if __name__ == "__main__":
    from brain import SceneState

    scene = SceneState()
    vision = Vision(scene)
    vision.start()
    vision.ready.wait(20)
    if vision.error:
        raise SystemExit(1)
    print("Watching (Ctrl+C to stop)...")
    try:
        while vision.is_alive():
            time.sleep(1)
            print(f"{vision.fps_measured:4.1f} fps | {scene.get()}")
    except KeyboardInterrupt:
        vision.stop()
        vision.join(2)
