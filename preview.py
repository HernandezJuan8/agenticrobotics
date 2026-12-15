#!/usr/bin/env python3
# AI-use note: this file was written with the help of an AI coding assistant
# (Claude by Anthropic, used through Claude Code) under the direction of
# Juan Hernandez, who designed the system, tested this code on the robot and
# reviewed the changes. CS 678 final project, Fall 2026.
"""
preview.py - live view of what the robot sees, for demos.

Shows the camera frame the detector uses, with YOLO boxes, the scene line
Gemma is told, the robot's mood, and what it last heard / said.

Off by default. Turn on with PREVIEW_PORT=8000. It listens on 127.0.0.1 only
(never the network), so view it from your laptop through an SSH tunnel:
    ssh -L 8000:localhost:8000 uriel@<pi>
    then open http://localhost:8000/
Frames are only drawn while a browser is watching. If anything fails here,
the robot carries on without the preview.
"""

import threading
import time

import numpy as np


def _ascii(text):
    text = (text or "").replace("’", "'").replace("“", '"').replace("”", '"')
    return text.encode("ascii", "replace").decode()


def _wrap(text, width):
    lines, line = [], ""
    for w in _ascii(text).split():
        if line and len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        lines.append(line)
    return lines


def render(vision, size=(800, 600)):
    """Current frame with boxes and captions, as JPEG bytes (None if no frame yet)."""
    import cv2
    frame = vision.preview_frame
    if frame is None:
        return None
    W, H = size
    # lores frame is the model input: stored B,G,R (what cv2 wants), squashed to square
    img = cv2.resize(np.ascontiguousarray(frame[:, :, :3]), (W, H))
    for label, score, x0, y0, x1, y1 in list(vision.preview_boxes):
        p0, p1 = (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H))
        color = (60, 200, 60) if label == "person" else (40, 170, 255)
        cv2.rectangle(img, p0, p1, color, 2)
        tag = f"{label} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(p0[1], th + 8)
        cv2.rectangle(img, (p0[0], ty - th - 8), (p0[0] + tw + 8, ty), color, -1)
        cv2.putText(img, tag, (p0[0] + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    def band(lines, y_top):
        h = 12 + 26 * len(lines)
        img[y_top:y_top + h] = (img[y_top:y_top + h] * 0.35).astype(np.uint8)
        for i, (txt, col) in enumerate(lines):
            cv2.putText(img, txt, (12, y_top + 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, col, 1, cv2.LINE_AA)

    ov = vision.overlay
    top = [(f"Gemma is told: {_ascii(vision.scene.get())}", (255, 255, 255))]
    if ov.get("mood"):
        top.append((f"[{ov['mood']}]  {vision.fps_measured:.0f} fps", (180, 180, 180)))
    band(top, 0)
    bottom = []
    for key, col in (("heard", (255, 220, 120)), ("says", (140, 255, 140))):
        if ov.get(key):
            bottom += [(l, col) for l in _wrap(f"{key}: {ov[key]}", 70)[:3]]
    if bottom:
        band(bottom, H - 12 - 26 * len(bottom))
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpg.tobytes() if ok else None


PAGE = (b"<html><head><title>Robot view</title></head><body style='margin:0;background:#111'>"
        b"<img src='/stream' style='width:100vw;height:100vh;object-fit:contain'></body></html>")


def start(vision, port):
    """Serve the live view on 127.0.0.1:port in a daemon thread. Never raises."""
    try:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if not self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(PAGE)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while vision.is_alive():
                        jpg = render(vision)
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                             + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                                             + jpg + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    print(f"[preview] stream stopped: {e!r}")

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"[preview] live view on this Pi at http://localhost:{port}/ "
              f"(from your laptop: ssh -L {port}:localhost:{port} <pi>)")
    except Exception as e:
        print(f"[preview] off: {e!r}")
