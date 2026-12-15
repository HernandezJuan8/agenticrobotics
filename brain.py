"""
brain.py - the Pi side of the Agentic Robotics project.

What it does
  1. Takes what the person said (from Whisper/Vosk) plus a short scene summary
     (from YOLOv8 on the AI HAT).
  2. Sends both over the local network to Gemma 4 running in Ollama on the Mac.
  3. Streams the reply back and speaks it sentence by sentence through Piper on
     the Pirate Audio speaker, so the robot starts talking before Gemma finishes.
  4. If the Mac can't be reached, a small Gemma running in Ollama on the Pi
     answers instead. When the Mac comes back, big Gemma gets the whole
     conversation, including the turns the backup model handled.
  5. Logs response latency for every turn to latency_log.csv (for section 3.4).

Quick test (type instead of talking):
    python brain.py
    NO_AUDIO=1 python brain.py          # print replies instead of speaking

From your main program:
    brain = Brain()
    await brain.warm_up()
    reply = await brain.respond(transcript, scene.get(), speech_end=time.monotonic())

From a Whisper thread that is not running in the asyncio loop:
    asyncio.run_coroutine_threadsafe(
        brain.respond(text, scene.get(), speech_end=t_end), loop)

Settings come from environment variables (see the block below), e.g.
    GEMMA_HOST=http://192.168.1.50:11434 GEMMA_MODEL=gemma4:31b python brain.py
"""

import asyncio
import csv
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx
from ollama import AsyncClient

try:
    import tools as robot_tools        # Gemma's actions (watch_for, where_is, ...)
except Exception as e:                # tools are optional: the robot still talks without them
    print(f"[brain] tools unavailable: {e!r}")
    robot_tools = None

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
MAC_HOST = os.environ.get("GEMMA_HOST", "http://YOUR-MAC.local:11434")
BIG_MODEL = os.environ.get("GEMMA_MODEL", "gemma4:26b")
PI_HOST = os.environ.get("LOCAL_HOST", "http://127.0.0.1:11434")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "gemma4:e2b")

VOICE_PATH = Path(os.environ.get(
    "PIPER_VOICE", "~/piper-voices/en_US-hfc_male-medium.onnx")).expanduser()
ALSA_DEVICE = os.environ.get("ALSA_DEVICE", "plughw:CARD=sndrpihifiberry")
TTS_VOLUME = float(os.environ.get("TTS_VOLUME", "0.7"))  # board has no hw volume
NO_AUDIO = os.environ.get("NO_AUDIO") == "1"

LATENCY_LOG = Path(os.environ.get("LATENCY_LOG", "latency_log.csv"))
KEEP_ALIVE = "30m"      # keep big Gemma loaded on the Mac between questions
CONNECT_TIMEOUT = 2.0   # seconds before we decide the Mac is unreachable
RETRY_SECONDS = 15      # after a failure, wait this long before trying the Mac again
SMALL_HISTORY = 8       # messages of history the Pi model sees (keeps it quick)
MAX_TOOL_ROUNDS = 3     # tool calls Gemma may chain in one turn before it must answer
LOOK_TIMEOUT = 25.0     # seconds for look_closely (photo -> Gemma vision on the Mac)

SYSTEM_PROMPT = (
    "You are a small home robot assistant with a camera. Each user message "
    "starts with a line 'Scene:' listing the objects your camera's object "
    "detector currently sees, followed by what the person said. Only claim to "
    "see objects listed on the Scene line; if asked about something that is "
    "not listed, say you don't see it. Talk about it naturally in the first "
    "person, as what you see with your own eyes: 'I see a cup on the left', "
    "'I don't see a clock', 'I don't see anything right now'. Never say the "
    "words 'scene', 'detector', 'listed' or 'Scene line'. Only mention what you "
    "see when the person asks about it or it really matters to the answer; for "
    "other questions just answer them. If the person only says something short "
    "like 'okay', 'thanks' or 'sorry', reply briefly and naturally without "
    "describing what you see. Your reply is spoken aloud, so answer "
    "in one to three short sentences of plain speech: no lists, markdown, or "
    "emoji."
)


# --------------------------------------------------------------------------
# Scene summary (YOLO thread writes, brain reads)
# --------------------------------------------------------------------------
_PLURALS = {"person": "people", "mouse": "mice", "knife": "knives",
            "bus": "buses", "wine glass": "wine glasses", "couch": "couches",
            "bench": "benches", "sandwich": "sandwiches"}


def summarize_detections(detections, frame_width=640, min_conf=0.5):
    """Turn detector output into a short phrase for Gemma.

    detections: iterable of (label, confidence, x_center_px)
    returns e.g. "2 people (center, left), 1 cup (right)"
    """
    groups = {}
    for label, conf, x in detections:
        if conf < min_conf:
            continue
        if x < frame_width / 3:
            pos = "left"
        elif x > 2 * frame_width / 3:
            pos = "right"
        else:
            pos = "center"
        groups.setdefault(label, []).append(pos)
    if not groups:
        return "nothing detected"
    parts = []
    for label, positions in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(positions)
        name = label if n == 1 else _PLURALS.get(label, label + "s")
        where = ", ".join(sorted(set(positions)))
        parts.append(f"{n} {name} ({where})")
    return ", ".join(parts)


class SceneState:
    """Thread-safe holder for the latest scene summary."""

    def __init__(self):
        self._lock = threading.Lock()
        self._summary = "nothing detected"
        self._stamp = 0.0

    def update(self, detections, frame_width=640):
        summary = summarize_detections(detections, frame_width)
        with self._lock:
            self._summary, self._stamp = summary, time.monotonic()

    def get(self, max_age=2.0):
        with self._lock:
            if time.monotonic() - self._stamp > max_age:
                return "camera feed unavailable"
            return self._summary


# --------------------------------------------------------------------------
# Speech output
# --------------------------------------------------------------------------
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_MARKDOWN = re.compile(r"[*_#`>~\[\]]")


def clean_for_speech(text):
    return _MARKDOWN.sub("", text).strip()


class SentenceSplitter:
    """Collects streamed tokens and hands back complete sentences."""

    def __init__(self):
        self.buf = ""

    def feed(self, text):
        self.buf += text
        sentences = []
        while (m := _SENTENCE_END.search(self.buf)):
            sentence = self.buf[:m.start()].strip()
            self.buf = self.buf[m.end():]
            if sentence:
                sentences.append(sentence)
        return sentences

    def flush(self):
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


@dataclass
class Turn:
    started: float                    # time.monotonic() when the user stopped talking
    source: str = "none"              # "mac", "pi" or "none"
    first_token: float | None = None
    first_audio: float | None = None
    done: threading.Event = field(default_factory=threading.Event)


class Speaker(threading.Thread):
    """Speaks sentences with Piper through one aplay process per reply, so the
    next sentence is synthesized while the current one is playing."""

    _END = object()

    def __init__(self, voice_path=VOICE_PATH, device=ALSA_DEVICE, volume=TTS_VOLUME):
        super().__init__(daemon=True)
        try:
            from piper_tts import PiperVoice, SynthesisConfig   # piper-tts >= 1.9
        except ImportError:
            from piper import PiperVoice, SynthesisConfig       # older piper-tts
        self.voice = PiperVoice.load(str(voice_path))           # loaded once, stays in memory
        self.syn = SynthesisConfig(volume=volume)
        self.rate = self.voice.config.sample_rate
        self.device = device
        self.q = queue.Queue()
        self.start()

    def say(self, sentence, turn):
        if sentence:
            self.q.put((sentence, turn))

    def end(self, turn):
        self.q.put((self._END, turn))

    def _open_player(self):
        player = subprocess.Popen(
            ["aplay", "-q", "-D", self.device, "-r", str(self.rate),
             "-f", "S16_LE", "-c", "1", "-t", "raw"],
            stdin=subprocess.PIPE)
        # 150 ms of silence so the amp is awake before the first word
        player.stdin.write(b"\x00\x00" * int(self.rate * 0.15))
        return player

    def run(self):
        player = None
        while True:
            item, turn = self.q.get()
            if item is self._END:
                if player:
                    try:
                        player.stdin.close()
                    except BrokenPipeError:
                        pass
                    player.wait()
                    player = None
                turn.done.set()
                continue
            try:
                if player is None:
                    player = self._open_player()
                for chunk in self.voice.synthesize(item, syn_config=self.syn):
                    if turn.first_audio is None:
                        turn.first_audio = time.monotonic()
                    player.stdin.write(chunk.audio_int16_bytes)
                player.stdin.flush()
            except BrokenPipeError:
                print("[speaker] aplay stopped - is the sound device busy or missing?")
                player = None


class PrintSpeaker:
    """Stand-in for Speaker when NO_AUDIO=1 (e.g. testing on a laptop)."""

    def say(self, sentence, turn):
        if sentence:
            if turn.first_audio is None:
                turn.first_audio = time.monotonic()
            print(f"  [says] {sentence}")

    def end(self, turn):
        turn.done.set()


# --------------------------------------------------------------------------
# The brain: big Gemma on the Mac, small Gemma on the Pi as backup
# --------------------------------------------------------------------------
class Brain:
    def __init__(self, speaker=None, mac_host=MAC_HOST, pi_host=PI_HOST,
                 big_model=BIG_MODEL, small_model=SMALL_MODEL, agent=None, snapshot=None):
        """agent: tools.Agent (goals, timers, object memory), or None for no tools.
        snapshot: function(path) -> bool that saves a camera photo (for look_closely)."""
        # read timeout = longest silence allowed between streamed chunks
        timeout = httpx.Timeout(30.0, connect=CONNECT_TIMEOUT)
        self.mac = AsyncClient(host=mac_host, timeout=timeout)
        self.pi = AsyncClient(host=pi_host, timeout=timeout)
        self.mac_host = mac_host
        self.big_model, self.small_model = big_model, small_model
        self.speaker = speaker or (PrintSpeaker() if NO_AUDIO else Speaker())
        if agent is None and robot_tools and robot_tools.TOOLS_ON:
            agent = robot_tools.Agent()
        self.agent = agent if (robot_tools and robot_tools.TOOLS_ON) else None
        self.snapshot = snapshot
        prompt = SYSTEM_PROMPT + (robot_tools.TOOL_PROMPT if self.agent else "")
        self.history = [{"role": "system", "content": prompt}]
        self.offline_turns = 0   # replies the Pi model gave while the Mac was away
        self.mac_ok = False
        self.retry_at = 0.0

    # ---- connection handling ----
    async def _probe_mac(self):
        try:
            await asyncio.wait_for(self.mac.list(), timeout=CONNECT_TIMEOUT + 1)
            return True
        except Exception:
            return False

    async def _mac_available(self):
        if self.mac_ok:
            return True
        if time.monotonic() < self.retry_at:
            return False
        self.mac_ok = await self._probe_mac()
        if self.mac_ok:
            print("[brain] Mac reachable")
        else:
            self.retry_at = time.monotonic() + RETRY_SECONDS
        return self.mac_ok

    def _mark_mac_down(self):
        if self.mac_ok:
            print("[brain] lost the Mac, using the Pi model")
        self.mac_ok = False
        self.retry_at = time.monotonic() + RETRY_SECONDS

    async def warm_up(self):
        """Load big Gemma into memory on the Mac so the first question is fast."""
        if await self._mac_available():
            try:
                await self.mac.chat(model=self.big_model, messages=[],
                                    keep_alive=KEEP_ALIVE)
                print(f"[brain] {self.big_model} loaded on the Mac")
            except Exception as e:
                print(f"[brain] couldn't preload {self.big_model}: {e}")
        else:
            print(f"[brain] Mac not reachable at {self.mac_host}; "
                  f"will use {self.small_model} on the Pi")

    # ---- one model call, streamed into the speaker ----
    async def _stream(self, client, model, messages, turn, source, tools=None):
        """Returns (text, failed, tool_calls). text is None if nothing was said
        and no tool was called."""
        splitter = SentenceSplitter()
        parts, calls = [], []
        think = False if model.startswith("gemma4") else None   # skip thinking = lower latency
        try:
            stream = await client.chat(model=model, messages=messages, stream=True,
                                       think=think, keep_alive=KEEP_ALIVE, tools=tools)
            finished = False
            async for chunk in stream:
                finished = finished or bool(chunk.done)
                if chunk.message.tool_calls:
                    calls.extend(chunk.message.tool_calls)
                    if turn.first_token is None:
                        turn.first_token = time.monotonic()
                        turn.source = source
                piece = chunk.message.content or ""
                if not piece:
                    continue
                if turn.first_token is None:
                    turn.first_token = time.monotonic()
                    turn.source = source
                parts.append(piece)
                for sentence in splitter.feed(piece):
                    self.speaker.say(clean_for_speech(sentence), turn)
            if not finished:   # connection dropped without Ollama's final message
                raise ConnectionError("reply stream ended early")
        except Exception as e:
            print(f"[brain] {source} ({model}) failed: {e!r}")
            if not parts:
                return None, True, []
            for sentence in splitter.flush():
                self.speaker.say(clean_for_speech(sentence), turn)
            apology = "Sorry, I lost my connection."
            self.speaker.say(apology, turn)
            return "".join(parts).strip() + " " + apology, True, []
        for sentence in splitter.flush():
            self.speaker.say(clean_for_speech(sentence), turn)
        if not parts and not calls:
            return None, False, []
        return "".join(parts).strip(), False, calls

    # ---- one model round: Mac first, Pi as backup ----
    def _recent(self):
        """Short history for the Pi model; never starts in the middle of a tool exchange."""
        recent = self.history[1:][-SMALL_HISTORY:]
        while recent and recent[0]["role"] != "user":
            recent.pop(0)
        system = dict(self.history[0])
        if self.agent:   # the small model misuses tools, so it gets none
            system["content"] = SYSTEM_PROMPT + (
                " Right now you are running as a small backup brain, so you can't "
                "set timers, watch for things, look closely, or check your memory "
                "of earlier. If asked to, say you can do that once your main brain "
                "is back online. Never claim you did it.")
        return [system] + recent

    def _tool_specs(self, source):
        if not self.agent or source != "mac":   # tools only on the big model
            return None
        specs = list(robot_tools.TOOL_SPECS)
        if source == "mac" and self.snapshot:     # vision only on the big model
            specs.append(robot_tools.LOOK_SPEC)
        return specs

    async def _call(self, turn, use_mac, with_tools):
        """Returns (text, tool_calls, source); text is None if both models failed."""
        if use_mac and self.mac_ok:
            text, failed, calls = await self._stream(
                self.mac, self.big_model, self.history, turn, "mac",
                self._tool_specs("mac") if with_tools else None)
            if failed:
                self._mark_mac_down()
            if text is not None:
                return text, calls, "mac"
        text, _, calls = await self._stream(
            self.pi, self.small_model, self._recent(), turn, "pi",
            self._tool_specs("pi") if with_tools else None)
        return text, calls, "pi"

    # ---- tools ----
    async def _run_tool(self, name, args, turn, source, said_something):
        if name == "look_closely":
            return await self._look_closely((args or {}).get("question", "Describe what you see."),
                                            turn, said_something)
        return self.agent.run(name, args, source)

    async def _look_closely(self, question, turn, said_something):
        if not self.snapshot or not self.mac_ok:
            result = "Couldn't take a photo right now (camera or vision model unavailable)."
            self.agent._log("look_closely", {"question": question}, result, "")
            return result
        if not said_something:
            self.speaker.say("Let me take a closer look.", turn)
        path = Path(os.environ.get("ROBOT_LOG_DIR", "robot_logs")) / \
            f"look_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        try:
            ok = await asyncio.to_thread(self.snapshot, path)
            if not ok:
                raise RuntimeError("snapshot failed")
            from PIL import Image
            import io
            img = Image.open(path).convert("RGB")
            img.thumbnail((768, 768))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=85)
            answer = await asyncio.wait_for(self.mac.chat(
                model=self.big_model, think=False, keep_alive=KEEP_ALIVE,
                messages=[{"role": "user", "images": [buf.getvalue()], "content":
                           f"{question}\nAnswer in one or two short sentences. Only "
                           f"describe what is actually visible in this photo."}]),
                timeout=LOOK_TIMEOUT)
            result = f"The photo ({path.name}) shows: {answer.message.content.strip()}"
        except Exception as e:
            result = f"Couldn't look closely: {e!r}"
        self.agent._log("look_closely", {"question": question}, result, "mac")
        return result

    # ---- public entry point ----
    async def respond(self, transcript, scene, speech_end=None, use_tools=True):
        """Answer one utterance. speech_end = time.monotonic() when the user
        stopped talking (used for the latency log). use_tools=False for the
        robot's own spontaneous comments."""
        turn = Turn(started=speech_end if speech_end is not None else time.monotonic())
        use_mac = await self._mac_available()

        content = f"Scene: {scene}\n{transcript}"
        if use_mac and self.offline_turns:
            content = (f"(Note: your previous {self.offline_turns} replies were "
                       "given by a small backup model while you were offline. "
                       "Correct anything important it got wrong.)\n" + content)
            self.offline_turns = 0
        self.history.append({"role": "user", "content": content})

        spoken, final, used_pi, tools_ran = [], None, False, False
        with_tools = use_tools and self.agent is not None
        for rnd in range(MAX_TOOL_ROUNDS + 1):
            last_round = rnd == MAX_TOOL_ROUNDS
            text, calls, source = await self._call(turn, use_mac, with_tools and not last_round)
            used_pi = used_pi or source == "pi"
            if text is None:
                break
            if text:
                spoken.append(text)
            final = text
            if not calls:
                break
            self.history.append({"role": "assistant", "content": text, "tool_calls": [
                {"function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls]})
            tools_ran = True
            for c in calls:
                result = await self._run_tool(c.function.name, c.function.arguments,
                                              turn, source, bool(spoken))
                self.history.append({"role": "tool", "tool_name": c.function.name,
                                     "content": result})
            final = None
        if used_pi and spoken:
            self.offline_turns += 1

        if final is None or final == "":
            if spoken:                  # it spoke before the tool and had nothing to add
                final = spoken[-1]
            elif tools_ran:             # tools ran but Gemma said nothing at all
                final = "Okay, done."
                self.speaker.say(final, turn)
                spoken.append(final)
            else:
                final = "Sorry, my brain is offline right now."
                self.speaker.say(final, turn)
                spoken.append(final)
        reply = " ".join(spoken).strip()

        self.history.append({"role": "assistant", "content": final})
        self.speaker.end(turn)
        await asyncio.to_thread(turn.done.wait)
        self._log(turn, transcript)
        return reply

    # ---- latency log ----
    def _log(self, turn, transcript):
        def since(t):
            return "" if t is None else f"{t - turn.started:.3f}"
        new = not LATENCY_LOG.exists()
        with LATENCY_LOG.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "source", "first_token_s",
                            "first_audio_s", "transcript"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), turn.source,
                        since(turn.first_token), since(turn.first_audio), transcript])
        print(f"  [latency] {turn.source}: first token {since(turn.first_token) or '-'} s, "
              f"first audio {since(turn.first_audio) or '-'} s")


# --------------------------------------------------------------------------
# Typed demo: lets you test the Mac link before Whisper and YOLO are wired in
# --------------------------------------------------------------------------
async def main():
    brain = Brain()
    print(f"Mac:    {MAC_HOST}  ({BIG_MODEL})")
    print(f"Backup: {PI_HOST}  ({SMALL_MODEL})")
    await brain.warm_up()
    scene = "1 person (center), 1 cup (right), 1 laptop (left)"
    print("Type a question (Ctrl+C to quit). "
          "Start a line with 'scene:' to change what the robot sees.")
    print(f"Scene: {scene}")
    while True:
        line = (await asyncio.to_thread(input, "> ")).strip()
        if not line:
            continue
        if line.lower().startswith("scene:"):
            scene = line[6:].strip() or "nothing detected"
            print(f"Scene: {scene}")
            continue
        reply = await brain.respond(line, scene, speech_end=time.monotonic())
        print(f"robot: {reply}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print()

