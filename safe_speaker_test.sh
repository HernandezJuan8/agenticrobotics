#!/bin/bash
# AI-use note: this file was written with the help of an AI coding assistant
# (Claude by Anthropic, used through Claude Code) under the direction of
# Juan Hernandez, who designed the system, tested this code on the robot and
# reviewed the changes. CS 678 final project, Fall 2026.
# Quiet speaker test that logs power state to disk (synced) so we can see what happened if the Pi resets.
LOG=/home/uriel/uriel/speaker_test_power.log
pkill -f robot.py && sleep 1
python3 - <<'PY'
import wave, struct, math
sr=44100; amp=0.03   # ~ -30 dB, very quiet
with wave.open('/tmp/quiet_tone.wav','w') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes(b''.join(struct.pack('<hh',*(int(amp*32767*math.sin(2*math.pi*440*i/sr)),)*2) for i in range(sr*2)))
PY
( for i in $(seq 1 60); do
    echo "$(date +%T.%N) $(vcgencmd get_throttled) $(vcgencmd pmic_read_adc EXT5V_V)" >> "$LOG"; sync; sleep 0.1
  done ) &
sleep 0.5
aplay -D plughw:CARD=sndrpihifiberry /tmp/quiet_tone.wav
wait
echo "Survived. Log: $LOG"; tail -5 "$LOG"
