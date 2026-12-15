"""
ears.py - listening for the robot.

    wake word ("hey jarvis") -> beep -> record until you stop talking -> Whisper -> text

Pieces:
  - microphone: sounddevice (works with any USB mic; resamples if the mic
    doesn't do 16 kHz itself)
  - wake word:  openWakeWord, running on the Pi's CPU (~a few % of one core)
  - end of speech: WebRTC voice activity detection - stops after END_SILENCE
    seconds of silence
  - speech to text: faster-whisper (Whisper, int8 on the CPU)

Test on its own:
    python ears.py            # say the wake word, then a sentence; prints the text
    python -m sounddevice     # list microphones if the wrong one is picked

Use from your main program:
    ears = Ears()
    utt = ears.listen()                                  # wait for wake word, then record
    utt = ears.listen(require_wake=False, timeout=4)     # follow-up, no wake word
    utt.text, utt.speech_end, utt.audio                  # or None if nothing was said

Settings (environment variables):
    WAKE_WORD       hey_jarvis | alexa | hey_mycroft | hey_rhasspy | path to a custom .onnx
    WAKE_THRESHOLD  0..1, higher = fewer false wakes (default 0.5)
    WHISPER_MODEL   tiny.en (fastest) | base.en (default) | small.en (most accurate, slow on a Pi)
    WHISPER_BEAM    1 = fastest (default); 5 = a bit more accurate, slower
    MIC_DEVICE      microphone name (part of it is fine, e.g. "USB") or index
    END_SILENCE     seconds of silence that end your sentence (default 1.2)
"""

import os
import queue
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from math import gcd

import numpy as np

RATE = 16000                 # everything downstream wants 16 kHz mono
CHUNK = 1280                 # 80 ms - the chunk size openWakeWord expects
CHUNK_SECONDS = CHUNK / RATE

WAKE_WORD = os.environ.get("WAKE_WORD", "hey_jarvis")
WAKE_THRESHOLD = float(os.environ.get("WAKE_THRESHOLD", "0.5"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")
WHISPER_BEAM = int(os.environ.get("WHISPER_BEAM", "1"))
MIC_DEVICE = os.environ.get("MIC_DEVICE") or None
END_SILENCE = float(os.environ.get("END_SILENCE", "1.2"))  # was 0.8: cut testers off mid-sentence
NO_SPEECH_TIMEOUT = 5.0      # after the wake word, give up if nobody starts talking
MAX_UTTERANCE = 15.0         # hard cap on one sentence
MIN_SPEECH = 0.3             # ignore blips shorter than this (door knocks, clicks)
PREROLL_CHUNKS = 4           # keep 320 ms before speech starts so the first word isn't cut
VAD_MODE = 2                 # 0 (lenient) .. 3 (strict) - how sure WebRTC must be it's speech

ALSA_DEVICE = os.environ.get("ALSA_DEVICE", "plughw:CARD=sndrpihifiberry")
NO_AUDIO = os.environ.get("NO_AUDIO") == "1"


@dataclass
class Utterance:
    text: str
    speech_end: float        # time.monotonic() when the person stopped talking
    audio: np.ndarray        # int16, 16 kHz mono (for saving / WER evaluation)
    transcribe_seconds: float


# --------------------------------------------------------------------------
# Microphone
# --------------------------------------------------------------------------
class Mic:
    """Streams the microphone as 80 ms chunks of 16 kHz int16 audio.

    Many USB mics only support 44.1 or 48 kHz. In that case we record at the
    mic's own rate, resample each chunk quickly for the wake word / VAD, and
    keep the original audio so Whisper gets one clean resample of the whole
    sentence.
    """

    def __init__(self, device=MIC_DEVICE):
        import sounddevice as sd

        if isinstance(device, str) and device.isdigit():
            device = int(device)
        self.device = device
        try:
            sd.check_input_settings(device=device, samplerate=RATE, channels=1, dtype="int16")
            self.rate = RATE
        except Exception:
            self.rate = int(sd.query_devices(device, "input")["default_samplerate"])
        g = gcd(RATE, self.rate)
        self.up, self.down = RATE // g, self.rate // g
        self.block = CHUNK * self.rate // RATE
        self.q = queue.Queue(maxsize=400)          # ~30 s of audio
        name = sd.query_devices(device, "input")["name"]
        self.stream = sd.InputStream(device=device, samplerate=self.rate, channels=1,
                                     dtype="int16", blocksize=self.block,
                                     callback=self._callback)
        self.stream.start()
        print(f"[ears] mic: {name} @ {self.rate} Hz")

    def _callback(self, indata, frames, time_info, status):
        try:
            self.q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def to_16k(self, x):
        if self.rate == RATE:
            return x
        from scipy.signal import resample_poly
        y = resample_poly(x.astype(np.float32), self.up, self.down)
        return np.clip(y, -32768, 32767).astype(np.int16)

    def read(self):
        """Next chunk as (16 kHz int16 for detection, original-rate int16)."""
        raw = self.q.get()
        return self.to_16k(raw), raw

    def flush(self):
        """Drop buffered audio (e.g. the robot's own voice while it was talking)."""
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def close(self):
        self.stream.stop()
        self.stream.close()


def beep(freq=880, seconds=0.12):
    """Short 'I'm listening' tone on the Pirate Audio speaker."""
    if NO_AUDIO:
        print("  *beep*")
        return
    t = np.arange(int(RATE * seconds)) / RATE
    tone = 0.35 * np.sin(2 * np.pi * freq * t) * np.hanning(len(t))
    pad = np.zeros(int(RATE * 0.1))                 # let the amp wake up first
    pcm = (np.concatenate([pad, tone]) * 32767).astype(np.int16)
    subprocess.run(["aplay", "-q", "-D", ALSA_DEVICE, "-r", str(RATE), "-f", "S16_LE",
                    "-c", "1", "-t", "raw"], input=pcm.tobytes(), check=False)


# --------------------------------------------------------------------------
# Ears
# --------------------------------------------------------------------------
class Ears:
    def __init__(self, mic=None, wake_word=WAKE_WORD, whisper_model=WHISPER_MODEL):
        import webrtcvad
        from faster_whisper import WhisperModel
        from openwakeword.model import Model
        from openwakeword.utils import download_models

        # wake word (ONNX, since tflite-runtime has no Python 3.13 build)
        if not os.path.exists(wake_word):
            download_models(model_names=[wake_word])  # no-op once downloaded
        self.wake = Model(wakeword_models=[wake_word], inference_framework="onnx")
        self.wake_key = next(iter(self.wake.models))
        self.vad = webrtcvad.Vad(VAD_MODE)

        print(f"[ears] loading Whisper {whisper_model} (first run downloads it)...")
        self.whisper = WhisperModel(whisper_model, device="cpu", compute_type="int8")
        self.transcribe(np.zeros(RATE, dtype=np.int16))  # warm-up so the first real one is fast

        self.mic = mic or Mic()
        # what the ears are doing right now (robot.py uses this for the face and
        # to know when it's OK to talk on its own):
        #   idle | waiting_wake | listening | transcribing
        self.state = "idle"
        self.muted = False       # True while the robot speaks on its own: ignore the wake word
        print(f"[ears] ready - say \"{self.wake_key.replace('_', ' ')}\"")

    # ---- building blocks ----
    def _is_speech(self, chunk16):
        """True if most of this 80 ms chunk is speech (checked in 20 ms frames)."""
        usable = len(chunk16) // 320 * 320
        frames = chunk16[:usable].reshape(-1, 320)   # 4 x 20 ms
        hits = sum(self.vad.is_speech(f.tobytes(), RATE) for f in frames)
        return hits >= 2

    def wait_for_wake_word(self):
        self.wake.reset()
        while True:
            chunk, _ = self.mic.read()
            if self.muted:                        # robot is talking on its own - don't wake on it
                self.wake.reset()
                continue
            score = self.wake.predict(chunk)[self.wake_key]
            if score >= WAKE_THRESHOLD:
                self.wake.reset()
                return score

    def record(self, start_timeout=NO_SPEECH_TIMEOUT):
        """Record one sentence. Returns (audio_16k_int16, speech_end) or (None, None)."""
        preroll = deque(maxlen=PREROLL_CHUNKS)
        kept = []                    # original-rate chunks
        started = False
        waited = 0.0
        silence = 0.0
        speech_time = 0.0
        speech_end = None
        while True:
            chunk, raw = self.mic.read()
            voiced = self._is_speech(chunk)
            if not started:
                preroll.append(raw)
                waited += CHUNK_SECONDS
                if voiced:
                    started = True
                    kept.extend(preroll)
                    speech_end = time.monotonic()
                    speech_time = CHUNK_SECONDS
                elif waited >= start_timeout:
                    return None, None
                continue
            kept.append(raw)
            if voiced:
                silence = 0.0
                speech_time += CHUNK_SECONDS
                speech_end = time.monotonic()
            else:
                silence += CHUNK_SECONDS
            if silence >= END_SILENCE or len(kept) * CHUNK_SECONDS >= MAX_UTTERANCE:
                break
        if speech_time < MIN_SPEECH:
            return None, None
        audio = self.mic.to_16k(np.concatenate(kept))   # one clean resample for Whisper
        return audio, speech_end

    def transcribe(self, audio16):
        audio = audio16.astype(np.float32) / 32768.0
        segments, _ = self.whisper.transcribe(
            audio, language="en", beam_size=WHISPER_BEAM,
            condition_on_previous_text=False, without_timestamps=True)
        # drop segments Whisper itself thinks are not speech (stops "Thank you." hallucinations)
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()

    # ---- what robot.py calls ----
    def listen(self, require_wake=True, timeout=NO_SPEECH_TIMEOUT):
        """Wait for (optionally) the wake word, then one sentence. Returns an
        Utterance, or None if nobody spoke / nothing intelligible."""
        try:
            self.mic.flush()                      # forget the robot's own voice
            if require_wake:
                self.state = "waiting_wake"
                self.wait_for_wake_word()
                self.state = "listening"
                beep()
                self.mic.flush()                  # don't record the beep
            self.state = "listening"
            audio, speech_end = self.record(start_timeout=timeout)
            if audio is None:
                return None
            self.state = "transcribing"
            t = time.monotonic()
            text = self.transcribe(audio)
            took = time.monotonic() - t
            if not text:
                return None
            return Utterance(text, speech_end, audio, took)
        finally:
            self.state = "idle"

    def close(self):
        self.mic.close()


if __name__ == "__main__":
    ears = Ears()
    try:
        while True:
            utt = ears.listen()
            if utt is None:
                print("  (didn't catch anything)")
                continue
            secs = len(utt.audio) / RATE
            print(f"  heard: {utt.text!r}  ({secs:.1f} s of speech, "
                  f"Whisper took {utt.transcribe_seconds:.2f} s)")
    except KeyboardInterrupt:
        ears.close()
