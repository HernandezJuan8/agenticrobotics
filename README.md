# Agentic Robotics

A voice and vision home-robot assistant that runs entirely on local hardware: a Raspberry Pi 5 with an AI HAT+ for hearing, seeing and speaking, and Gemma 4 on a laptop on the same network for thinking. It answers questions about what its camera sees and can take simple actions on its own: watch for a person or object, remember where it last saw something, set timers, and look at a real photo when the object list isn't enough.

CS 678 final project, Fall 2026 — Juan Hernandez.

> **AI-use statement.** The code in this repository was written with the help of an AI coding assistant (Claude by Anthropic, used through Claude Code running on the Pi) under my direction. I designed the system, assembled and configured the hardware, tested every change on the robot, did all of the hand labeling for the evaluation, and reviewed the results. Every source file says this in a comment at the top. The notes in `docs/` are the working notes I kept with the assistant during development.

## How it works

```
mic -> openWakeWord ("hey jarvis") -> WebRTC VAD -> faster-whisper base.en --+
                                                                             +--> "Scene: <line>\n<what was said>"
camera -> YOLOv8s on Hailo-8L (10 fps) -> 1 s smoothing -> scene line -------+            |
                                                                                          v
                                                         Gemma 4 26B in Ollama on the laptop (tools)
                                                         (Gemma 4 E2B on the Pi if the laptop is offline)
                                                                                          |
                                     Piper TTS -> speaker   <-- reply, sentence by sentence
                                     tools.py Agent (goals, timers, memory) <-- tool calls
                                     5 Hz loop: goal met -> "[camera, nobody spoke] ..." -> Gemma -> speaks up
```

| File | What it does |
|---|---|
| `robot.py` | Main program: conversation loop plus a 5 Hz loop for goals, spontaneous reactions and the face. `--type` for keyboard input. |
| `brain.py` | Talks to Ollama, streams the reply sentence by sentence into Piper, falls back to the Pi model, runs the tool loop and `look_closely`. Logs `latency_log.csv`. |
| `tools.py` | Gemma's tools (`watch_for`, `where_is`, `set_timer`, `list_goals`, `cancel_goal`) and the `Agent` that holds goals, timers and object memory. Logs `tool_log.csv`. |
| `vision.py` | Picamera2 + YOLOv8s on the Hailo-8L, smoothing, scene line, photos. |
| `ears.py` | Microphone, wake word, end-of-speech detection, Whisper. |
| `reactions.py` | Turns detections into events (person arrived, new object). |
| `face.py` | Cartoon eyes on the Pirate Audio 240x240 screen. |
| `preview.py` | Optional live view (camera, boxes, scene line, captions) on `127.0.0.1:PREVIEW_PORT`. |
| `evaluate.py`, `evalkit.py` | Evaluation report from the robot's logs: WER, latency, grounding. |
| `test_wer.py`, `test_brain.py`, `test_tools.py` | Automatic tests: synthetic WER, brain latency/grounding, tool choice. |
| `label_wer.py`, `label_grounding*.py` | Hand-labeling tools for WER and grounding. |
| `ramp_speaker_test.sh`, `safe_speaker_test.sh` | Speaker tests at safe volumes that log the supply voltage. |
| `wakeword_mac/` | Attempt to train a custom wake word (did not work; kept for reference). |
| `eval_results/` | The evaluation reports used in the final report. |
| `docs/` | Development notes, progress log and demo script. |

## Hardware

- Raspberry Pi 5 (8 GB), Raspberry Pi OS (Trixie), Python 3.13
- Raspberry Pi AI HAT+ 13 TOPS (Hailo-8L) and a Raspberry Pi camera
- USB microphone
- Pimoroni Pirate Audio speaker board (I2S amp + 240x240 ST7789 screen)
- A laptop or desktop running [Ollama](https://ollama.com) with `gemma4:26b`, reachable over the LAN

`/boot/firmware/config.txt` needs `dtoverlay=hifiberry-dac`, `gpio=25=op,dh`, `dtparam=spi=on` and `dtoverlay=spi0-2cs,no_miso` (frees GPIO 9 for the screen). See `docs/claude.md` for the full list.

## Setup

```bash
sudo apt install hailo-all python3-picamera2 libportaudio2
python3 -m venv --system-site-packages ~/CS687
~/CS687/bin/pip install -r requirements.txt
~/CS687/bin/pip install --no-deps openwakeword    # its tflite dependency has no Python 3.13 build
# Piper voice: put en_US-hfc_male-medium.onnx and .onnx.json in ~/piper-voices/
# On the Pi:     ollama pull gemma4:e2b
# On the laptop: ollama pull gemma4:26b   (and let Ollama listen on the network)
```

## Run

```bash
GEMMA_HOST=http://<laptop>.local:11434 ~/CS687/bin/python robot.py
```

Say "hey jarvis", wait for the beep, and ask. Useful settings: `NO_AUDIO=1`, `TOOLS=0`, `REACTIONS=0`, `PREVIEW_PORT=8000`, `END_SILENCE`, `WHISPER_MODEL`, `MIC_DEVICE`, `TTS_VOLUME` (keep it at or below 0.7: full volume browned out the Pi).

## Evaluation

```bash
~/CS687/bin/python evaluate.py --details    # WER, latency and grounding from robot_logs/ and latency_log.csv
~/CS687/bin/python test_wer.py --snr 10 --speeds 1.3 --limit 5
~/CS687/bin/python test_tools.py
```

The robot's own logs (`robot_logs/` with voice recordings and camera photos, `latency_log.csv`, `tool_log.csv`) are not in this repository because they contain recordings of my voice and photos of my home. The reports generated from them are in `eval_results/`.

## Known issues

- The photos saved for `look_closely` appear to have their red and blue channels swapped, so the vision model gets colors wrong (a brown shirt was described as light blue). The detector input is not affected.
- Announcements for met goals and timers wait until the robot is idle, so during a busy conversation they can be late by more than a minute.
- The Pi fallback model takes about 55 s to load from cold, longer than the 30 s timeout: preload it before running.
- The Pi throttles under the fallback model without a fan.
- The wake word often fails from across the room.
