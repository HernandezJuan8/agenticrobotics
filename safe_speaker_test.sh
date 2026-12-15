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
