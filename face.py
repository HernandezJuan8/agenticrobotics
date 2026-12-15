"""
face.py - cartoon eyes on the Pirate Audio's 240x240 screen.

Moods:
    awake      eyes open, looking toward the person the camera sees, blinking
    sleepy     nobody around for a while - eyes closed, little z's
    surprised  big eyes for a moment when someone arrives or a new object appears
    listening  teal eyes after the wake word (you're being recorded)
    thinking   squinting, looking up while Whisper works
    talking    mouth moves while the robot speaks

Needs SPI turned on (sudo raspi-config nonint do_spi 0, then reboot) and the
st7789 library (pip install st7789). If the screen can't be opened, the robot
just carries on without it.

Try it on its own (cycles through the moods):
    python face.py

Settings:
    FACE_MIRROR=0   flip which way the eyes look, if they look away from you
                    instead of at you (depends on how camera and screen are mounted)
"""

import gc
import math
import os
import random
import threading
import time

from PIL import Image, ImageDraw, ImageFont

SIZE = 240
FPS = 20
MIRROR = os.environ.get("FACE_MIRROR", "1") == "1"

BG = (0, 0, 0)
EYE = (225, 238, 255)
EYE_LISTEN = (70, 225, 195)
PUPIL = (14, 20, 34)
SHINE = (255, 255, 255)

LEFT_EYE_X, RIGHT_EYE_X, EYE_Y = 70, 170, 100
MOUTH_Y = 192


def _print_diagnostics():
    """Print what the Pi reports about SPI and GPIO chips, to debug the screen."""
    import glob
    if not os.path.exists("/dev/spidev0.1"):
        print("    /dev/spidev0.1 is missing: SPI is off "
              "(sudo raspi-config nonint do_spi 0, then reboot)")
    try:
        import gpiod
        for path in sorted(glob.glob("/dev/gpiochip*")):
            with gpiod.Chip(path) as chip:
                info = chip.get_info()
                print(f"    {path}: {info.label} ({info.num_lines} lines)")
                for pin in (9, 13):
                    if pin < info.num_lines and info.label == "pinctrl-rp1":
                        li = chip.get_line_info(pin)
                        print(f"        line {pin}: name={li.name!r} used={li.used} "
                              f"consumer={li.consumer!r}")
    except Exception as e:
        print(f"    (couldn't list GPIO chips: {e!r})")


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:           # older Pillow
        return ImageFont.load_default()


class Face(threading.Thread):
    def __init__(self, display="auto"):
        super().__init__(daemon=True)
        self.display = self._open_display() if display == "auto" else display
        self.enabled = self.display is not None
        self.mood = "awake"
        self.gaze_target = None          # camera x of the person (0..1) or None
        self._gx, self._gy = 0.0, 0.0    # smoothed pupil direction, -1..1
        self._wander = (0.0, 0.0)
        self._next_wander = 0.0
        self._next_blink = time.monotonic() + 2
        self._blink_until = 0.0
        self._surprised_until = 0.0
        self._halt = threading.Event()
        self._font = _font(26)
        if self.enabled:
            self.start()

    @staticmethod
    def _open_display():
        try:
            import st7789
        except ImportError as e:
            print(f"[face] st7789 library not installed ({e}) - continuing without the screen")
            return None
        # Pirate Audio: SPI0 CE1, data/command on GPIO 9, backlight on GPIO 13.
        # Pin *names* make the library pick the right GPIO chip on a Pi 5; with
        # plain numbers it can grab the wrong chip and fail with "Invalid argument".
        errors = []
        for dc, bl in (("GPIO9", "GPIO13"), (9, 13)):
            try:
                return st7789.ST7789(port=0, cs=1, dc=dc, backlight=bl, width=SIZE,
                                     height=SIZE, rotation=90,
                                     spi_speed_hz=80 * 1000 * 1000)
            except (Exception, SystemExit) as e:   # the GPIO helper raises SystemExit on some errors
                errors.append(f"dc={dc!r}, backlight={bl!r}: {e!r}")
            gc.collect()                            # release half-claimed pins before the next try
        print("[face] screen not available - continuing without it")
        for err in errors:
            print(f"    {err}")
        _print_diagnostics()
        return None

    # ---- called by robot.py ----
    def set(self, mood=None, gaze=None):
        if mood:
            self.mood = mood
        self.gaze_target = gaze

    def surprise(self, seconds=1.5):
        self._surprised_until = time.monotonic() + seconds

    def stop(self):
        self._halt.set()

    # ---- drawing ----
    def render(self, now):
        img = Image.new("RGB", (SIZE, SIZE), BG)
        d = ImageDraw.Draw(img)
        mood = self.mood
        if mood == "awake" and now < self._surprised_until:
            mood = "surprised"

        # where to look
        if mood == "thinking":
            tx, ty = 0.6, -0.9
        elif self.gaze_target is not None:
            tx = (0.5 - self.gaze_target) * 2 if MIRROR else (self.gaze_target - 0.5) * 2
            ty = 0.0
        else:                                   # nobody there: look around now and then
            if now > self._next_wander:
                self._wander = (random.uniform(-0.8, 0.8), random.uniform(-0.4, 0.3))
                self._next_wander = now + random.uniform(1.5, 4.0)
            tx, ty = self._wander
        self._gx += (max(-1, min(1, tx)) - self._gx) * 0.25
        self._gy += (max(-1, min(1, ty)) - self._gy) * 0.25

        # blinking
        if now > self._next_blink:
            self._blink_until = now + 0.12
            self._next_blink = now + random.uniform(2.5, 6.0)
        blinking = now < self._blink_until and mood not in ("sleepy", "surprised")

        # eye shape per mood
        w, h, pupil_r, color = 80, 96, 20, EYE
        if mood == "surprised":
            w, h, pupil_r = 92, 116, 13
        elif mood == "listening":
            w, h, color = 84, 102, EYE_LISTEN
        elif mood == "thinking":
            h = 58
        elif mood == "sleepy":
            h = 8
        if blinking:
            h = 8

        for cx in (LEFT_EYE_X, RIGHT_EYE_X):
            box = (cx - w // 2, EYE_Y - h // 2, cx + w // 2, EYE_Y + h // 2)
            d.rounded_rectangle(box, radius=min(w, h) // 2, fill=color)
            if h > 2 * pupil_r + 6:
                max_dx = w / 2 - pupil_r - 6
                max_dy = h / 2 - pupil_r - 6
                px = cx + self._gx * max_dx
                py = EYE_Y + self._gy * max_dy
                d.ellipse((px - pupil_r, py - pupil_r, px + pupil_r, py + pupil_r), fill=PUPIL)
                s = max(3, pupil_r // 4)
                sx, sy = px - pupil_r * 0.4, py - pupil_r * 0.4
                d.ellipse((sx - s, sy - s, sx + s, sy + s), fill=SHINE)

        # mouth
        if mood == "talking":
            mh = 6 + 16 * abs(math.sin(now * 11)) * random.uniform(0.6, 1.0)
            d.rounded_rectangle((120 - 24, MOUTH_Y - mh / 2, 120 + 24, MOUTH_Y + mh / 2),
                                radius=int(min(mh, 48) // 2), fill=color)
        elif mood == "surprised":
            d.ellipse((120 - 10, MOUTH_Y - 13, 120 + 10, MOUTH_Y + 13), fill=color)
        elif mood == "sleepy":
            for i in range(3):                  # drifting z's
                phase = (now * 0.5 + i / 3) % 1
                x = 175 + phase * 40
                y = 75 - phase * 55
                if phase > 0.1:
                    d.text((x, y), "z", fill=(120, 140, 170), font=self._font)
        else:
            d.arc((96, MOUTH_Y - 18, 144, MOUTH_Y + 6), 25, 155, fill=color, width=5)
        return img

    def run(self):
        period = 1.0 / FPS
        try:
            while not self._halt.is_set():
                t = time.monotonic()
                self.display.display(self.render(t))
                time.sleep(max(0.0, period - (time.monotonic() - t)))
            self.display.display(Image.new("RGB", (SIZE, SIZE), BG))
            self.display.set_backlight(False)
        except Exception as e:
            print(f"[face] stopped: {e!r}")


if __name__ == "__main__":
    face = Face()
    if not face.enabled:
        raise SystemExit(1)
    demo = [("awake", 0.2), ("awake", 0.8), ("surprised", None), ("listening", 0.5),
            ("thinking", None), ("talking", 0.5), ("sleepy", None)]
    try:
        while True:
            for mood, gaze in demo:
                print(mood)
                if mood == "surprised":
                    face.set("awake", 0.5)
                    face.surprise(2.5)
                else:
                    face.set(mood, gaze)
                time.sleep(3)
    except KeyboardInterrupt:
        face.stop()
        face.join(1)
