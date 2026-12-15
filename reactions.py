#!/usr/bin/env python3
# AI-use note: this file was written with the help of an AI coding assistant
# (Claude by Anthropic, used through Claude Code) under the direction of
# Juan Hernandez, who designed the system, tested this code on the robot and
# reviewed the changes. CS 678 final project, Fall 2026.
"""
reactions.py - turns what the camera sees into events the robot can react to.

Events:
    person_arrived   someone walks into view (after being away a while)
    new_object       an object appears that wasn't there recently (e.g. you hold up a cup)
    person_left      nobody in view any more (used by the face, not spoken)

The detections coming in are already smoothed by vision.py. On top of that an
object has to stay in view for CONFIRM_SECONDS before it counts, and the robot
won't re-greet a person or re-announce an object it saw recently.

Tune with environment variables:
    PERSON_AWAY_SECONDS   how long someone must be gone before being greeted again (default 30)
    OBJECT_AWAY_SECONDS   same for objects (default 120)
"""

import os
from dataclasses import dataclass

CONFIRM_SECONDS = 1.0        # must be in view this long to count
GONE_SECONDS = 3.0           # must be out of view this long to count as gone
STARTUP_QUIET = 4.0          # whatever is visible at startup is not "new"
PERSON_AWAY = float(os.environ.get("PERSON_AWAY_SECONDS", "30"))
OBJECT_AWAY = float(os.environ.get("OBJECT_AWAY_SECONDS", "120"))

# things that are usually just part of the room - never announced
BORING = {
    "chair", "couch", "bed", "dining table", "toilet", "tv", "refrigerator",
    "oven", "microwave", "sink", "toaster", "potted plant", "clock", "bench",
    "car", "truck", "bus", "train", "airplane", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter",
}


def side_of_view(x):
    if x < 1 / 3:
        return "on the left side of your view"
    if x > 2 / 3:
        return "on the right side of your view"
    return "right in front of you"


@dataclass
class Event:
    kind: str        # person_arrived | new_object | person_left
    label: str
    x: float         # 0 = left edge of the camera view, 1 = right edge
    prompt: str      # what to tell Gemma ("" = don't speak)


class SceneWatcher:
    def __init__(self):
        self.tracks = {}         # label -> {"start", "last", "x", "confirmed"}
        self.last_end = {}       # label -> when it was last seen before going away
        self.started = None
        self.last_person = None  # last time a person was in view

    def update(self, detections, now):
        """detections: [(label, score, x_center)] from vision.latest. Returns new events."""
        if self.started is None:
            self.started = now
            self.last_person = now
        quiet = now - self.started < STARTUP_QUIET
        events = []

        best = {}
        for label, score, x in detections:
            if label not in best or score > best[label][0]:
                best[label] = (score, x)

        for label, (_, x) in best.items():
            tr = self.tracks.setdefault(
                label, {"start": now, "last": now, "x": x, "confirmed": False})
            tr["last"], tr["x"] = now, x
            if label == "person":
                self.last_person = now
            if tr["confirmed"] or now - tr["start"] < CONFIRM_SECONDS:
                continue
            tr["confirmed"] = True
            if quiet:
                continue
            ended = self.last_end.get(label)
            away = None if ended is None else tr["start"] - ended
            if label == "person":
                if away is None or away >= PERSON_AWAY:
                    events.append(Event(
                        "person_arrived", label, x,
                        f"[camera, nobody spoke] Someone just came into view "
                        f"{side_of_view(x)}. Greet them in one short, friendly sentence."))
            elif label not in BORING and (away is None or away >= OBJECT_AWAY):
                events.append(Event(
                    "new_object", label, x,
                    f"[camera, nobody spoke] A {label} just appeared {side_of_view(x)}. "
                    f"React to it in one short, playful sentence."))

        for label in list(self.tracks):
            tr = self.tracks[label]
            if label in best or now - tr["last"] < GONE_SECONDS:
                continue
            self.last_end[label] = tr["last"]
            del self.tracks[label]
            if label == "person" and tr["confirmed"]:
                events.append(Event("person_left", label, tr["x"], ""))

        # people first: a greeting matters more than an object
        events.sort(key=lambda e: e.kind != "person_arrived")
        return events

    def person_x(self):
        """Horizontal position of the person in view (0 = left, 1 = right), or None."""
        tr = self.tracks.get("person")
        return tr["x"] if tr and tr["confirmed"] else None

    def seconds_since_person(self, now):
        return 0.0 if self.last_person is None else now - self.last_person
