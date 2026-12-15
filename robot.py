#!/usr/bin/env python3
# AI-use note: this file was written with the help of an AI coding assistant
# (Claude by Anthropic, used through Claude Code) under the direction of
# Juan Hernandez, who designed the system, tested this code on the robot and
# reviewed the changes. CS 678 final project, Fall 2026.
"""
robot.py - main program: wake word + Whisper + camera/AI HAT + Gemma 4 + speech,
plus reactions to what the camera sees.

Talking to it: say "hey jarvis", wait for the beep, ask your question. After it
answers it keeps listening for a few seconds, so you can ask a follow-up
without the wake word.

Reacting on its own (while it's waiting for the wake word):
  - greets someone who walks into view
  - comments when a new object shows up (e.g. you hold up a cup)
  - eyes on the Pirate Audio screen follow the person, look surprised at new
    things, turn teal while listening, and fall asleep when nobody's around

Every turn (spoken or spontaneous) is saved to robot_logs/turns.csv with the
audio and camera frame, for the WER, latency and grounding evaluation.

Run:
    GEMMA_HOST=http://Juans-MacBook-Pro.local:11434 ~/CS687/bin/python robot.py
    ... robot.py --type        # keyboard instead of microphone (commands: scene, quit)

Settings (environment variables):
    REACTIONS=0               don't speak up on its own (face still reacts)
    REACTION_GAP_SECONDS=20   minimum time between spontaneous comments
    SLEEP_AFTER_SECONDS=20    eyes close after this long with nobody in view
    FOLLOW_UP_SECONDS=4       how long to wait for a follow-up question
"""

import asyncio
import csv
import os
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

from brain import Brain, SceneState, robot_tools
from face import Face
from reactions import SceneWatcher
from vision import Vision

LOG_DIR = Path(os.environ.get("ROBOT_LOG_DIR", "robot_logs"))
SAVE_SNAPSHOTS = os.environ.get("SAVE_SNAPSHOTS", "1") == "1"
FOLLOW_UP_SECONDS = float(os.environ.get("FOLLOW_UP_SECONDS", "4"))
REACTIONS = os.environ.get("REACTIONS", "1") == "1"
REACTION_GAP = float(os.environ.get("REACTION_GAP_SECONDS", "20"))
SLEEP_AFTER = float(os.environ.get("SLEEP_AFTER_SECONDS", "20"))


def save_wav(path, audio, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.tobytes())


def log_turn(row):
    log = LOG_DIR / "turns.csv"
    new = not log.exists()
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "heard", "whisper_s", "audio_file", "scene",
                        "reply", "snapshot",
                        "what_you_actually_said (fill in, for WER)",
                        "matches_camera (fill in)"])
        w.writerow(row + ["", ""])


class Robot:
    def __init__(self, typed):
        self.typed = typed
        self.scene = SceneState()
        self.vision = Vision(self.scene)
        self.watcher = SceneWatcher()
        self.face = Face()
        self.ears = None
        self.brain = None
        # goals, timers and object memory that Gemma's tools act on (TOOLS=0 turns off)
        self.agent = robot_tools.Agent() if robot_tools and robot_tools.TOOLS_ON else None
        self.goal_queue = []              # prompts for goals that were met, waiting to be spoken
        self.talk_lock = asyncio.Lock()   # only one reply at a time
        self.talking = False
        self.turn_no = 0

    async def start(self):
        LOG_DIR.mkdir(exist_ok=True)
        self.vision.start()
        await asyncio.to_thread(self.vision.ready.wait, 20)
        if self.vision.error:
            print("[robot] camera/AI HAT not available - continuing without vision. "
                  "Run `python vision.py` on its own to see the error.")
        if not self.typed:
            from ears import Ears
            self.ears = await asyncio.to_thread(Ears)
        self.brain = Brain(agent=self.agent,
                           snapshot=None if self.vision.error else self.vision.snapshot)
        if self.brain.agent:
            print("[robot] tools on: watch_for, where_is, set_timer, list/cancel goals"
                  + (", look_closely" if self.brain.snapshot else ""))
        await self.brain.warm_up()

    # ---------- one reply, from a question or from a camera event ----------
    async def reply(self, text, speech_end, audio=None, whisper_s="", use_tools=True):
        self.turn_no += 1
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}_{self.turn_no:03d}"
        current = self.scene.get()
        print(f"  [scene] {current}")
        self.vision.overlay.update(heard=text, says="...")

        snap_task = snap_path = None
        if SAVE_SNAPSHOTS and not self.vision.error:
            snap_path = LOG_DIR / f"turn_{stamp}.jpg"
            snap_task = asyncio.create_task(asyncio.to_thread(self.vision.snapshot, snap_path))

        self.talking = True
        try:
            answer = await self.brain.respond(text, current, speech_end=speech_end,
                                              use_tools=use_tools)
        finally:
            self.talking = False
        print(f"robot: {answer}")
        self.vision.overlay["says"] = answer

        audio_file = ""
        if audio is not None:
            audio_file = f"turn_{stamp}.wav"
            save_wav(LOG_DIR / audio_file, audio)
        snap = snap_path.name if snap_task and await snap_task else ""
        log_turn([datetime.now().isoformat(timespec="seconds"), text, whisper_s,
                  audio_file, current, answer, snap])

    # ---------- background: face + spontaneous reactions ----------
    def _mood(self, now):
        if self.talking:
            return "talking"
        if self.ears and self.ears.state == "listening":
            return "listening"
        if self.ears and self.ears.state == "transcribing":
            return "thinking"
        if self.watcher.seconds_since_person(now) > SLEEP_AFTER:
            return "sleepy"
        return "awake"

    def _free_to_react(self):
        if self.talk_lock.locked():
            return False
        return self.ears is None or self.ears.state == "waiting_wake"

    async def watch(self):
        while True:
            try:
                await self._watch_loop()
            except asyncio.CancelledError:
                raise
            except Exception as e:                    # keep the robot running
                print(f"[robot] reaction loop error: {e!r} - restarting it")
                await asyncio.sleep(1)

    async def _watch_loop(self):
        last_reaction = 0.0
        while True:
            await asyncio.sleep(0.2)
            now = time.monotonic()
            detections = [] if self.vision.error else list(self.vision.latest)
            events = self.watcher.update(detections, now)
            if self.agent:
                self.goal_queue += self.agent.update(detections, now)

            self.face.set(self._mood(now), self.watcher.person_x())
            self.vision.overlay["mood"] = self._mood(now)
            if any(e.kind in ("person_arrived", "new_object") for e in events):
                self.face.surprise()

            # a goal Gemma set earlier was met: speak up (beats reactions, no cooldown)
            if self.goal_queue and self._free_to_react():
                prompt = self.goal_queue.pop(0)
                async with self.talk_lock:
                    if self.ears:
                        self.ears.muted = True
                        if self.ears.state != "waiting_wake":
                            self.ears.muted = False
                            self.goal_queue.insert(0, prompt)   # try again next tick
                            continue
                    print("[robot] goal met, speaking up")
                    self.face.surprise()
                    try:
                        await self.reply(prompt, speech_end=now, use_tools=False)
                    finally:
                        if self.ears:
                            self.ears.muted = False
                    last_reaction = time.monotonic()
                continue

            speakable = [e for e in events if e.prompt]
            if not (REACTIONS and speakable):
                continue
            if now - last_reaction < REACTION_GAP or not self._free_to_react():
                continue
            event = speakable[0]
            async with self.talk_lock:
                if self.ears:
                    self.ears.muted = True            # don't let its own voice trigger the wake word
                    if self.ears.state != "waiting_wake":
                        self.ears.muted = False       # someone said the wake word meanwhile
                        continue
                print(f"[robot] reacting to: {event.kind} ({event.label})")
                try:
                    await self.reply(event.prompt, speech_end=now, use_tools=False)
                finally:
                    if self.ears:
                        self.ears.muted = False
                last_reaction = time.monotonic()

    # ---------- foreground: listening and answering ----------
    async def converse(self):
        if self.typed:
            print("Type to talk ('scene' = what the camera sees, 'quit' = exit).")
        need_wake = True
        while True:
            whisper_s, audio = "", None
            if self.typed:
                text = (await asyncio.to_thread(input, "> ")).strip()
                if not text:
                    continue
                if text.lower() in ("quit", "exit"):
                    return
                if text.lower() == "scene":
                    print(f"  [scene] {self.scene.get()}")
                    continue
                speech_end = time.monotonic()
            else:
                if need_wake:
                    print("[robot] waiting for wake word...")
                    utt = await asyncio.to_thread(self.ears.listen, True)
                else:
                    utt = await asyncio.to_thread(self.ears.listen, False, FOLLOW_UP_SECONDS)
                if utt is None:
                    need_wake = True          # nothing said - back to the wake word
                    continue
                text, speech_end, audio = utt.text, utt.speech_end, utt.audio
                whisper_s = f"{utt.transcribe_seconds:.2f}"
                print(f"you: {text}   (Whisper {whisper_s} s)")

            async with self.talk_lock:
                await self.reply(text, speech_end, audio, whisper_s)
            need_wake = False                 # allow a follow-up without the wake word

    def stop(self):
        self.vision.stop()
        self.face.stop()
        if self.ears:
            self.ears.close()


async def main(typed):
    robot = Robot(typed)
    await robot.start()
    watcher = asyncio.create_task(robot.watch())
    try:
        await robot.converse()
    finally:
        watcher.cancel()
        robot.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main(typed="--type" in sys.argv))
    except (KeyboardInterrupt, EOFError):
        print()
