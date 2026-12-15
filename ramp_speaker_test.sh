#!/bin/bash
# AI-use note: this file was written with the help of an AI coding assistant
# (Claude by Anthropic, used through Claude Code) under the direction of
# Juan Hernandez, who designed the system, tested this code on the robot and
# reviewed the changes. CS 678 final project, Fall 2026.
# Plays a 1.5 s tone at rising volumes, logging power to disk (synced) between and during each step.
LOG=/home/uriel/uriel/speaker_ramp.log; : > "$LOG"
pkill -f robot.py && sleep 1
( while true; do echo "$(date +%T.%N) $(cat /tmp/ramp_level 2>/dev/null) $(vcgencmd get_throttled) $(vcgencmd pmic_read_adc EXT5V_V)" >> "$LOG"; sync; sleep 0.1; done ) &
MON=$!
for lvl in 0.1 0.2 0.35 0.5 0.7; do
  echo "$lvl" > /tmp/ramp_level; echo "volume $lvl"; sync
  python3 -c "
import struct,math,sys
sr=44100;a=$lvl
sys.stdout.buffer.write(b''.join(struct.pack('<h',int(a*32767*math.sin(2*math.pi*440*i/sr))) for i in range(int(sr*1.5))))" \
  | aplay -q -D plughw:CARD=sndrpihifiberry -r 44100 -f S16_LE -c 1 -t raw
  sleep 1
done
kill $MON; echo "Survived all levels. Log: $LOG"
