"""
test_wer.py - automatic speech-recognition (WER) test. Nobody has to talk.

Piper (the robot's own voice) reads a fixed list of typical requests, and
Whisper transcribes them with the exact code robot.py uses (ears.Ears.transcribe).
The known text is the reference, so WER is computed without hand labels.

Conditions (combine freely):
    --snr 20 10 5        also test with white noise mixed in at these SNRs (dB)
    --speeds 0.8 1.3     also test faster (0.8) / slower (1.3) speech (Piper length_scale)
    --models tiny.en base.en small.en
                         compare Whisper models (accuracy and transcription time)
    --air                play each sentence on the Pirate Audio speaker and record it
                         with the USB mic (the real acoustic path, VAD included).
                         Make sure robot.py is not running; keep the room quiet.
    --from-logs          instead of Piper, re-transcribe your real recordings
                         (robot_logs/*.wav) against the "what_you_actually_said"
                         column you filled in - useful for comparing --models on
                         your own voice.

Run:
    ~/CS687/bin/python test_wer.py                       # clean speech, base.en
    ~/CS687/bin/python test_wer.py --snr 20 10 5 --speeds 0.8 1.3
    ~/CS687/bin/python test_wer.py --models tiny.en base.en --air

Results: printed, plus eval_results/wer_<time>.csv (one row per sentence) and
eval_results/wer_<time>.md (summary). Synthetic speech is easier than a real
person: report it as a best case next to the WER from evaluate.py.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from evalkit import RESULTS_DIR, corpus_wer, latency_stats, wer

SENTENCES = [
    "What do you see right now?",
    "Is there anyone in the room?",
    "How many people can you see?",
    "Where did I leave my phone?",
    "Can you see a cup on the table?",
    "What is on my desk?",
    "Is the laptop still open?",
    "Tell me a short joke.",
    "What time is it?",
    "Is my dog in the kitchen?",
    "Look at this and tell me what I am holding.",
    "Remind me to water the plants tomorrow morning.",
    "Turn off the lights in the living room.",
    "What is the weather like today?",
    "Do you see a bottle of water anywhere?",
    "Can you describe the person in front of you?",
    "Is there a chair to the left of the couch?",
    "Thank you, that is all for now.",
    "Where is the remote control?",
    "Did anybody come in while I was gone?",
]
WHISPER_RATE = 16000


def robot_running():
    r = subprocess.run(["pgrep", "-f", "python.*robot.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


class Tts:
    def __init__(self):
        from brain import VOICE_PATH, TTS_VOLUME
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            from piper import PiperVoice, SynthesisConfig
        self.voice = PiperVoice.load(str(VOICE_PATH))
        self.Config = SynthesisConfig
        self.volume = TTS_VOLUME
        self.rate = self.voice.config.sample_rate

    def say(self, text, speed=1.0):
        """int16 audio at the voice's own rate."""
        cfg = self.Config(volume=1.0, length_scale=speed)
        return np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype=np.int16)
                               for c in self.voice.synthesize(text, syn_config=cfg)])


def to_16k(audio, rate):
    if rate == WHISPER_RATE:
        return audio
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(WHISPER_RATE, rate)
    y = resample_poly(audio.astype(np.float32), WHISPER_RATE // g, rate // g)
    return np.clip(y, -32768, 32767).astype(np.int16)


def add_noise(audio, snr_db, rng):
    x = audio.astype(np.float32)
    p_signal = np.mean(x ** 2)
    noise = rng.normal(0, np.sqrt(p_signal / 10 ** (snr_db / 10)), len(x))
    return np.clip(x + noise, -32768, 32767).astype(np.int16)


def pad(audio, seconds=0.3):
    z = np.zeros(int(WHISPER_RATE * seconds), dtype=np.int16)
    return np.concatenate([z, audio, z])


class Transcriber:
    """Whisper with robot.py's exact settings (reuses Ears.transcribe without
    opening the microphone)."""

    def __init__(self, model):
        from faster_whisper import WhisperModel
        from ears import Ears
        self.whisper = WhisperModel(model, device="cpu", compute_type="int8")
        self._fn = Ears.transcribe
        self(np.zeros(WHISPER_RATE, dtype=np.int16))       # warm-up

    def __call__(self, audio16):
        t = time.monotonic()
        text = self._fn(self, audio16)
        return text, time.monotonic() - t


def over_the_air(ears, tts_audio, tts_rate, device):
    """Play on the speaker while the mic records; VAD decides where speech ends,
    just like a real turn."""
    ears.mic.flush()
    lead = np.zeros(int(tts_rate * 0.4), dtype=np.int16)    # amp wake-up
    player = subprocess.Popen(
        ["aplay", "-q", "-D", device, "-r", str(tts_rate), "-f", "S16_LE",
         "-c", "1", "-t", "raw"], stdin=subprocess.PIPE)
    vol = float(os.environ.get("TTS_VOLUME", "0.7"))
    pcm = (np.concatenate([lead, tts_audio]).astype(np.float32) * vol).astype(np.int16)
    try:
        player.stdin.write(pcm.tobytes())
        player.stdin.close()
    except BrokenPipeError:
        pass
    audio, _ = ears.record(start_timeout=3.0)
    player.wait()
    return audio


def from_logs(args, writer, results):
    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import column, read_csv, SPONTANEOUS
    import wave
    rows = []
    for r in read_csv(args.turns):
        ref = column(r, "what_you_actually_said").strip()
        wav = Path(args.turns).parent / (r.get("audio_file") or "")
        if ref and r.get("audio_file") and wav.exists() and not r["heard"].startswith(SPONTANEOUS):
            rows.append((ref, wav, r["heard"]))
    if not rows:
        sys.exit(f"No turns with both a .wav and a filled-in 'what_you_actually_said' "
                 f"in {args.turns}. Fill some in first.")
    print(f"{len(rows)} logged utterances with references")
    for model in args.models:
        tr = Transcriber(model)
        for ref, wav, _ in rows:
            with wave.open(str(wav)) as w:
                audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                audio = to_16k(audio, w.getframerate())
            hyp, secs = tr(audio)
            record(writer, results, model, "real recording", 1.0, ref, hyp, secs)


def record(writer, results, model, condition, speed, ref, hyp, secs):
    w = wer(ref, hyp)
    writer.writerow([model, condition, speed, ref, hyp, f"{w.rate:.3f}", w.ref_words,
                     w.sub, w.dele, w.ins, f"{secs:.3f}"])
    results.setdefault((model, condition, speed), []).append((ref, hyp, secs))
    flag = "" if w.errors == 0 else f"   <- {w.rate:.0%}"
    print(f"  [{model} | {condition} | x{speed}] {hyp!r}{flag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=[os.environ.get("WHISPER_MODEL", "base.en")])
    ap.add_argument("--snr", nargs="*", type=float, default=[], help="noise levels in dB")
    ap.add_argument("--speeds", nargs="*", type=float, default=[],
                    help="extra Piper length_scale values (1.0 is always run)")
    ap.add_argument("--air", action="store_true", help="speaker -> mic acoustic test")
    ap.add_argument("--from-logs", action="store_true", help="use your real recordings")
    ap.add_argument("--turns", default="robot_logs/turns.csv")
    ap.add_argument("--limit", type=int, help="only the first N sentences")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if (args.air or args.from_logs) and robot_running():
        sys.exit("robot.py is running - stop it first (it holds the mic and speaker).")

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = Path(RESULTS_DIR)
    out_dir.mkdir(exist_ok=True)
    csv_path, md_path = out_dir / f"wer_{stamp}.csv", out_dir / f"wer_{stamp}.md"
    results = {}
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["whisper_model", "condition", "speed", "reference", "hypothesis",
                         "wer", "ref_words", "sub", "del", "ins", "whisper_s"])
        if args.from_logs:
            from_logs(args, writer, results)
        else:
            sentences = SENTENCES[:args.limit] if args.limit else SENTENCES
            speeds = [1.0] + [s for s in args.speeds if s != 1.0]
            print(f"Synthesizing {len(sentences)} sentences x {len(speeds)} speeds with Piper...")
            tts = Tts()
            clips = {(s, sp): tts.say(s, sp) for sp in speeds for s in sentences}
            ears = None
            if args.air:
                from ears import Ears, ALSA_DEVICE
                ears = Ears(whisper_model=args.models[0])
            rng = np.random.default_rng(args.seed)
            for model in args.models:
                print(f"\nWhisper {model}")
                tr = Transcriber(model)
                for (sentence, speed), clip in clips.items():
                    clean = pad(to_16k(clip, tts.rate))
                    hyp, secs = tr(clean)
                    record(writer, results, model, "clean", speed, sentence, hyp, secs)
                    for snr in args.snr:
                        hyp, secs = tr(add_noise(clean, snr, rng))
                        record(writer, results, model, f"noise {snr:g} dB", speed,
                               sentence, hyp, secs)
                    if ears:
                        audio = over_the_air(ears, clip, tts.rate, ALSA_DEVICE)
                        if audio is None:
                            hyp, secs = "", 0.0       # VAD heard nothing: all deletions
                        else:
                            hyp, secs = tr(audio)
                        record(writer, results, model, "speaker->mic", speed,
                               sentence, hyp, secs)
            if ears:
                ears.close()

    lines = [f"# Automatic WER test ({stamp})\n",
             "Reference = the text Piper was asked to say"
             + (" / your hand transcript" if args.from_logs else "")
             + ". Normalized: lowercase, no punctuation, contractions expanded.\n",
             "| Whisper | condition | speed | sentences | WER | sub | del | ins | "
             "Whisper median (s) | p90 (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (model, cond, speed), items in results.items():
        c = corpus_wer((r, h) for r, h, _ in items)
        s = latency_stats(t for *_, t in items)
        lines.append(f"| {model} | {cond} | {speed:g} | {len(items)} | {c.rate:.1%} | "
                     f"{c.sub} | {c.dele} | {c.ins} | {s['median']:.2f} | {s['p90']:.2f} |")
    summary = "\n".join(lines) + "\n"
    md_path.write_text(summary)
    print("\n" + summary)
    print(f"[saved {csv_path} and {md_path}]")


if __name__ == "__main__":
    main()
