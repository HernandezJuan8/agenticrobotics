"""
tools.py - actions Gemma can choose to take (Ollama tool calling).

Instead of only writing a reply, Gemma decides when to use one of these:
    watch_for(object, when)   keep watching the camera and speak up when it appears/leaves
    where_is(object)          when and where the camera last saw something
    set_timer(minutes, label) speak a reminder later
    list_goals / cancel_goal  manage its own active goals
    look_closely(question)    send the real camera photo to Gemma's vision
                              (handled in brain.py, because it needs the model)

Goals are checked by robot.py's 5 Hz loop through Agent.update(); when one is
met, the robot speaks up on its own. Every tool call goes to tool_log.csv.
A bad tool name or bad arguments never crash anything: Gemma gets an error
message back and can try again or explain.

Turn off with TOOLS=0.
"""

import csv
import os
import time
from datetime import datetime
from pathlib import Path

from vision import COCO_CLASSES

TOOLS_ON = os.environ.get("TOOLS", "1") == "1"
TOOL_LOG = Path(os.environ.get("TOOL_LOG", "tool_log.csv"))
CONFIRM_SECONDS = 1.0      # object must be in view this long to count as "appeared"
GONE_SECONDS = 3.0         # ... and out of view this long to count as "left"
GOAL_LIFETIME = 30 * 60    # watch goals expire after 30 minutes

# what people say -> the detector's COCO label
ALIASES = {
    "phone": "cell phone", "cellphone": "cell phone", "mobile": "cell phone",
    "smartphone": "cell phone", "iphone": "cell phone",
    "mug": "cup", "coffee": "cup", "glass": "cup", "coffee cup": "cup",
    "water bottle": "bottle", "can": "bottle",
    "computer": "laptop", "macbook": "laptop", "notebook": "laptop",
    "television": "tv", "monitor": "tv", "screen": "tv",
    "remote control": "remote", "tv remote": "remote",
    "bag": "backpack", "purse": "handbag",
    "sofa": "couch", "table": "dining table", "desk": "dining table",
    "plant": "potted plant", "teddy": "teddy bear", "stuffed animal": "teddy bear",
    "ball": "sports ball", "kitty": "cat", "puppy": "dog",
    "someone": "person", "somebody": "person", "anyone": "person",
    "anybody": "person", "people": "person", "man": "person", "woman": "person",
    "roommate": "person", "friend": "person", "me": "person", "human": "person",
}
_SKIP_WORDS = ("my ", "the ", "a ", "an ", "your ", "some ")


def to_label(name):
    """Map a spoken object name to a COCO label, or None if YOLO can't see it."""
    n = str(name).lower().strip().rstrip(".!?")
    for w in _SKIP_WORDS:
        if n.startswith(w):
            n = n[len(w):]
    if n in COCO_CLASSES:
        return n
    if n in ALIASES:
        return ALIASES[n]
    if n.endswith("s") and n[:-1] in COCO_CLASSES:       # "cups" -> "cup"
        return n[:-1]
    for alias, label in ALIASES.items():                  # "my roommate jake" -> person
        if alias in n.split():
            return label
    return None


def side(x):
    if x < 1 / 3:
        return "on the left"
    if x > 2 / 3:
        return "on the right"
    return "in the middle"


def ago(seconds):
    s = int(seconds)
    if s < 10:
        return "just now"
    if s < 60:
        return f"{s} seconds ago"
    if s < 3600:
        m = round(s / 60)
        return f"{m} minute{'s' if m != 1 else ''} ago"
    h = round(s / 3600)
    return f"{h} hour{'s' if h != 1 else ''} ago"


# --------------------------------------------------------------------------
# Tool definitions sent to Gemma
# --------------------------------------------------------------------------
def _tool(name, description, props=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {},
                       "required": list(required)}}}


TOOL_SPECS = [
    _tool("watch_for",
          "Keep watching the camera in the background and speak up as soon as an "
          "object or person appears (or leaves). Use when the person asks you to "
          "tell them, let them know, or alert them when something shows up or goes away.",
          {"object": {"type": "string", "description": "what to watch for, e.g. 'person', 'cup', 'cat'"},
           "when": {"type": "string", "enum": ["appears", "leaves"],
                    "description": "'appears' (default) or 'leaves'"}},
          ["object"]),
    _tool("where_is",
          "Check your memory of when and where you last saw an object. Use when "
          "asked where something is, where they left something, or whether you saw something earlier.",
          {"object": {"type": "string"}}, ["object"]),
    _tool("set_timer",
          "Set a timer; when it runs out you will speak a reminder out loud.",
          {"minutes": {"type": "number", "description": "how long, in minutes (0.5 = 30 seconds)"},
           "label": {"type": "string", "description": "what to remind them about"}},
          ["minutes", "label"]),
    _tool("list_goals", "List the things you are currently watching for and the timers that are running."),
    _tool("cancel_goal",
          "Stop watching for something or cancel a timer.",
          {"what": {"type": "string", "description": "the object or timer label, or 'all'"}},
          ["what"]),
]

LOOK_SPEC = _tool(
    "look_closely",
    "Take a real photo with your camera and look at it carefully. Use when the "
    "question needs details the object list can't give: colors, text, brands, "
    "what someone is holding or wearing, gestures, or when you're unsure what "
    "an object really is. Don't use it for simple 'what do you see' questions.",
    {"question": {"type": "string", "description": "what to look for in the photo"}},
    ["question"])

TOOL_PROMPT = (
    " You can also take real actions with your tools, and you must use them "
    "instead of pretending. Rules: (1) When the person asks where something is, "
    "where they left it, or whether you saw it earlier, always call where_is: "
    "you remember what you saw before, even if it's not in view now. (2) When "
    "they want to be told when something or someone appears or leaves, call "
    "watch_for. (3) For any reminder or timer, call set_timer. (4) When asked "
    "what you're watching for or what timers are running, call list_goals; you "
    "can't know otherwise. (5) To stop one, call cancel_goal. (6) When the "
    "question needs details beyond the object list (colors, text, brands, what "
    "someone holds or wears, or things the list can't name such as walls, the "
    "room, light, or clothes), call look_closely instead of saying you don't see it, and you may describe what it "
    "found. Never say you set a timer, are watching for something, or remember "
    "something unless the tool was actually called. For ordinary chat and simple "
    "'what do you see' questions, don't use a tool. After using a tool, say in "
    "one short sentence what you did or found."
)


# --------------------------------------------------------------------------
# State: goals, timers, object memory
# --------------------------------------------------------------------------
class Agent:
    def __init__(self, log_path=TOOL_LOG):
        self.log_path = log_path
        self.goals = []          # dicts: id, kind (watch|timer), label, when, note, ...
        self.next_id = 1
        self.present_since = {}  # label -> monotonic time it came into view
        self.absent_since = {}   # label -> monotonic time it went out of view
        self.last_seen = {}      # label -> (wall-clock time, x 0..1)
        self.visible = {}        # label -> x, what's in view right now

    # ---- called ~5 times a second by robot.py ----
    def update(self, detections, now=None):
        """detections: [(label, score, x)]. Returns a list of prompts for goals
        that were just met (robot.py speaks them)."""
        now = time.monotonic() if now is None else now
        wall = time.time()
        seen = {}
        for label, score, x in detections:
            if label not in seen or score > seen[label][0]:
                seen[label] = (score, x)
        for label, (_, x) in seen.items():
            self.present_since.setdefault(label, now)
            self.absent_since.pop(label, None)
            self.last_seen[label] = (wall, x)
        for label in list(self.present_since):
            if label not in seen:
                del self.present_since[label]
                self.absent_since[label] = now
        self.visible = {label: x for label, (_, x) in seen.items()}

        fired = []
        for g in list(self.goals):
            msg = None
            if g["kind"] == "timer":
                if now >= g["fire_at"]:
                    msg = (f"[a timer you set earlier just ran out] The "
                           f"{g['minutes_text']} timer for '{g['note']}' is done. "
                           f"Remind the person in one short sentence.")
            elif now - g["created"] > GOAL_LIFETIME:
                self.goals.remove(g)
                continue
            elif g["when"] == "appears":
                since = self.present_since.get(g["label"])
                if g["armed"] and since is not None and now - since >= CONFIRM_SECONDS:
                    x = self.visible.get(g["label"], 0.5)
                    msg = (f"[a goal you set earlier was just met] You were asked to "
                           f"watch for: {g['note']}. A {g['label']} just came into view "
                           f"{side(x)}. Tell the person in one short sentence.")
                elif since is None and self._gone_for(g["label"], now) >= GONE_SECONDS:
                    g["armed"] = True     # it has to be out of view first
            else:   # leaves
                if g["label"] in self.present_since:
                    g["armed"] = True
                elif g["armed"] and self._gone_for(g["label"], now) >= GONE_SECONDS:
                    msg = (f"[a goal you set earlier was just met] You were asked to "
                           f"watch for: {g['note']}. The {g['label']} just left your "
                           f"view. Tell the person in one short sentence.")
            if msg:
                msg = "[camera, nobody spoke] " + msg    # evaluate.py leaves these out of latency
                self.goals.remove(g)
                self._log("goal_met", {"id": g["id"], "label": g["label"],
                                       "note": g["note"]}, msg, "robot")
                fired.append(msg)
        return fired

    def _gone_for(self, label, now):
        t = self.absent_since.get(label)
        if t is None:
            return float("inf") if label not in self.present_since else 0.0
        return now - t

    # ---- tool implementations ----
    def watch_for(self, object, when="appears"):
        label = to_label(object)
        if label is None:
            return (f"Can't watch for '{object}': your camera's detector only knows "
                    f"common objects like person, cup, bottle, cell phone, laptop, cat, "
                    f"dog, book. Tell the person you can't recognize that.")
        when = "leaves" if str(when).lower().startswith("leav") else "appears"
        now = time.monotonic()
        in_view = label in self.present_since
        armed = (not in_view) if when == "appears" else in_view
        gid = self.next_id
        self.next_id += 1
        self.goals.append({"id": gid, "kind": "watch", "label": label, "when": when,
                           "note": str(object), "created": now, "armed": armed})
        result = f"Goal #{gid} set: watching for a {label} to {'appear' if when == 'appears' else 'leave'}."
        if when == "appears" and in_view:
            result += (f" Note: a {label} is already in view right now; you'll speak up "
                       f"the next time one comes into view.")
        if when == "leaves" and not in_view:
            result += f" Note: no {label} is in view right now."
        return result

    def where_is(self, object):
        label = to_label(object)
        if label is None:
            return f"'{object}' is not something your detector can recognize, so you have no memory of it."
        if label in self.visible:
            return f"A {label} is in view right now, {side(self.visible[label])}."
        if label not in self.last_seen:
            return f"You haven't seen a {label} since you started."
        wall, x = self.last_seen[label]
        return (f"You last saw a {label} {side(x)} of your view {ago(time.time() - wall)} "
                f"(at {datetime.fromtimestamp(wall):%I:%M %p}). It's not in view now.")

    def set_timer(self, minutes, label="timer"):
        try:
            minutes = float(minutes)
        except (TypeError, ValueError):
            return "Error: minutes must be a number."
        if not 0 < minutes <= 24 * 60:
            return "Error: minutes must be between 0 and 1440."
        secs = minutes * 60
        text = f"{round(secs)} second" if secs < 60 else f"{minutes:g} minute"
        gid = self.next_id
        self.next_id += 1
        self.goals.append({"id": gid, "kind": "timer", "label": str(label),
                           "note": str(label), "minutes_text": text,
                           "created": time.monotonic(),
                           "fire_at": time.monotonic() + secs})
        return f"Timer #{gid} set for {text}s: '{label}'."

    def list_goals(self):
        if not self.goals:
            return "You have no active goals or timers."
        now = time.monotonic()
        out = []
        for g in self.goals:
            if g["kind"] == "timer":
                out.append(f"timer '{g['note']}' with {ago(g['fire_at'] - now).replace(' ago', '')} left")
            else:
                out.append(f"watching for a {g['label']} to {'appear' if g['when'] == 'appears' else 'leave'}")
        return "Active: " + "; ".join(out) + "."

    def cancel_goal(self, what):
        w = str(what).lower().strip()
        if w in ("all", "everything"):
            n = len(self.goals)
            self.goals.clear()
            return f"Cancelled all {n} goals and timers."
        label = to_label(w)
        keep = [g for g in self.goals
                if not (g["label"] == label or w in g["note"].lower() or w == str(g["id"]))]
        n = len(self.goals) - len(keep)
        self.goals = keep
        return f"Cancelled {n} goal(s)." if n else f"No active goal matched '{what}'."

    # ---- dispatcher used by brain.py ----
    def run(self, name, args, source=""):
        fn = {"watch_for": self.watch_for, "where_is": self.where_is,
              "set_timer": self.set_timer, "list_goals": self.list_goals,
              "cancel_goal": self.cancel_goal}.get(name)
        if fn is None:
            result = f"Error: there is no tool called {name}."
        else:
            try:
                result = fn(**(args or {}))
            except TypeError as e:
                result = f"Error: wrong arguments for {name}: {e}"
            except Exception as e:                       # never crash the robot
                result = f"Error: {name} failed: {e!r}"
        self._log(name, args, result, source)
        return result

    def _log(self, tool, args, result, source):
        try:
            new = not self.log_path.exists()
            with self.log_path.open("a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "source", "tool", "arguments", "result"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), source,
                            tool, args, result])
        except OSError as e:
            print(f"[tools] couldn't write {self.log_path}: {e}")
        print(f"  [tool] {tool}({args}) -> {result}")
