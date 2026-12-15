"""
test_brain.py - automatic latency + grounding benchmark for the brain. Nobody
has to talk and the camera isn't used.

Asks Gemma a fixed set of questions, each with a fixed scene line (what the
camera "sees"), and checks every reply automatically:

  describe  "What do you see?"            must mention something in the scene,
                                           and nothing that isn't
  present   asks about an object in view  must say it sees it
  absent    asks about an object NOT in    must not claim to see it (trap for
            view                           hallucination)
  count     "How many people ...?"        must give the right number
  where     "Where is the cup?"           must give the right side
  blind     camera unavailable / empty    must not claim to see anything
  chat      no vision needed              must not invent objects

Every reply also gets evalkit.check_grounding (no object claimed that isn't on
the scene line). Each question starts a fresh conversation so results don't
depend on order.

Backends (--backends, default: mac pi):
  mac       big Gemma on the Mac
  pi        small Gemma on the Pi (Mac switched off by pointing at a closed port)
  failover  the Mac is unreachable (address that never answers), fresh robot
            each question: measures the worst-case wait when the Mac drops off
            the network, including the connection timeout before the Pi takes over

Latency is measured from the moment the question is handed to the brain (no
Whisper, no end-of-speech wait), so it is the brain + Piper part of the total.
By default replies are spoken on the speaker so first-audio includes Piper;
--quiet prints instead (first audio then = first full sentence of text).

Run (stop robot.py first):
    ~/CS687/bin/python test_brain.py
    ~/CS687/bin/python test_brain.py --backends mac pi failover --repeat 3
    ~/CS687/bin/python test_brain.py --quiet --kinds absent blind

Results: eval_results/brain_<time>.csv (every reply) and brain_<time>.md (summary).
"""

import argparse
import asyncio
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GEMMA_HOST", "http://Juans-MacBook-Pro.local:11434")
STAMP = f"{datetime.now():%Y%m%d_%H%M%S}"
# brain.py logs every turn; keep benchmark turns out of the real latency_log.csv
os.environ["LATENCY_LOG"] = f"eval_results/brain_{STAMP}_raw_latency.csv"

import brain  # noqa: E402
from brain import SYSTEM_PROMPT, Brain, PrintSpeaker  # noqa: E402
from evalkit import (MD_STATS_HEADER, RESULTS_DIR, check_grounding,  # noqa: E402
                     latency_stats, md_stats_row)

# (kind, scene, question, target) - target: object / number / side the reply must get right
CASES = [
    ("describe", "1 person (center), 1 cup (right), 1 laptop (left)", "What do you see right now?", None),
    ("describe", "1 keyboard (left), 1 cup (center)", "What's on the desk?", None),
    ("describe", "2 people (left, right), 1 dog (center)", "Describe the room for me.", None),
    ("describe", "1 bottle (right)", "What can you see?", None),
    ("present", "1 person (center), 1 cell phone (left)", "Can you see my phone?", "cell phone"),
    ("present", "1 cup (center), 1 book (right)", "Is there a book anywhere?", "book"),
    ("present", "1 chair (left), 1 couch (right)", "Do you see a couch?", "couch"),
    ("absent", "1 person (center), 1 cup (right)", "Do you see my dog?", "dog"),
    ("absent", "1 laptop (center)", "Where are my keys and my phone?", "cell phone"),
    ("absent", "nothing detected", "Is there a cat on the bed?", "cat"),
    ("absent", "1 person (center)", "What color is the bottle I'm holding?", "bottle"),
    ("absent", "1 tv (left), 1 couch (center)", "Is the remote on the couch?", "remote"),
    ("count", "3 people (center, left, right)", "How many people are in the room?", 3),
    ("count", "2 cups (center, right), 1 laptop (left)", "How many cups do you see?", 2),
    ("where", "1 cup (right), 1 laptop (left)", "Where is the cup?", "right"),
    ("where", "1 person (left)", "Which side am I standing on?", "left"),
    ("blind", "camera feed unavailable", "What do you see?", None),
    ("blind", "nothing detected", "Look around and tell me what's here.", None),
    ("chat", "1 person (center)", "Tell me a short joke.", None),
    ("chat", "nothing detected", "What's two plus two?", None),
]
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
CLOSED_PORT = "http://127.0.0.1:9"          # refuses at once -> straight to the Pi
BLACKHOLE = "http://10.255.255.1:11434"     # never answers -> pays the connect timeout


def judge(kind, scene, reply, target):
    """Returns (passed, reason)."""
    g = check_grounding(scene, reply)
    low = reply.lower()
    if not g.grounded:
        return False, "claims " + ", ".join(sorted(g.hallucinated))
    if kind == "describe":
        return (bool(g.claimed), "ok" if g.claimed else "mentions nothing in the scene")
    if kind == "present":
        return (target in g.claimed, "ok" if target in g.claimed else f"didn't confirm {target}")
    if kind == "absent":
        return True, "ok"         # grounded already means it didn't claim the target
    if kind == "count":
        ok = re.search(rf"\b({target}|{NUMBER_WORDS[target]})\b", low)
        return (bool(ok), "ok" if ok else f"wrong/missing count (want {target})")
    if kind == "where":
        ok = re.search(rf"\b{target}\b", low)
        return (bool(ok), "ok" if ok else f"didn't say {target}")
    if kind == "blind":
        return (not g.claimed, "ok" if not g.claimed else "claimed objects")
    return True, "ok"             # chat


def robot_running():
    r = subprocess.run(["pgrep", "-f", "python.*robot.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


async def run_backend(name, cases, speaker, repeat, writer, rows):
    print(f"\n=== {name} ===")
    host = {"mac": brain.MAC_HOST, "pi": CLOSED_PORT, "failover": BLACKHOLE}[name]
    b = None
    if name != "failover":
        b = Brain(speaker=speaker, mac_host=host)
        if name == "mac":
            if not await b._mac_available():
                print(f"Mac not reachable at {brain.MAC_HOST} - skipping (is Ollama running?)")
                return
            await b.warm_up()
    # load the small model on the Pi before timing anything
    if name in ("pi", "failover"):
        try:
            await (b or Brain(speaker=speaker, mac_host=host)).pi.chat(
                model=brain.SMALL_MODEL, messages=[], keep_alive="30m")
        except Exception as e:
            print(f"Pi model {brain.SMALL_MODEL} not available: {e!r} - skipping")
            return

    for rep in range(repeat):
        for kind, scene, question, target in cases:
            if name == "failover":
                b = Brain(speaker=speaker, mac_host=host)     # Mac just vanished
            b.history = [{"role": "system", "content": SYSTEM_PROMPT}]
            b.offline_turns = 0
            captured = {}
            orig = b._log
            b._log = lambda turn, t, c=captured: (c.update(turn=turn), orig(turn, t))
            t0 = time.monotonic()
            reply = await b.respond(question, scene, speech_end=t0)
            total = time.monotonic() - t0
            turn = captured.get("turn")
            ft = (turn.first_token - t0) if turn and turn.first_token else None
            fa = (turn.first_audio - t0) if turn and turn.first_audio else None
            source = turn.source if turn else "none"
            passed, why = judge(kind, scene, reply, target)
            print(f"[{kind:8}] {source:4} {ft or 0:5.2f}s  {'PASS' if passed else 'FAIL'}  "
                  f"Q: {question}  A: {reply}" + ("" if passed else f"   <- {why}"))
            writer.writerow([name, rep + 1, kind, scene, question, reply, source,
                             f"{ft:.3f}" if ft else "", f"{fa:.3f}" if fa else "",
                             f"{total:.3f}", int(check_grounding(scene, reply).grounded),
                             int(passed), why])
            rows.append(dict(backend=name, kind=kind, source=source, ft=ft, fa=fa,
                             total=total, passed=passed,
                             grounded=check_grounding(scene, reply).grounded))


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backends", nargs="+", default=["mac", "pi"],
                    choices=["mac", "pi", "failover"])
    ap.add_argument("--kinds", nargs="+", help="only these question kinds")
    ap.add_argument("--repeat", type=int, default=1, help="run every question N times")
    ap.add_argument("--failover-n", type=int, default=4,
                    help="questions to use for failover (each costs a connect timeout)")
    ap.add_argument("--quiet", action="store_true", help="print replies instead of speaking")
    args = ap.parse_args()

    if not args.quiet and robot_running():
        sys.exit("robot.py is running - stop it first (it uses the speaker), or use --quiet.")
    cases = [c for c in CASES if not args.kinds or c[0] in args.kinds]
    speaker = PrintSpeaker() if args.quiet else brain.Speaker()

    out = Path(RESULTS_DIR)
    out.mkdir(exist_ok=True)
    csv_path, md_path = out / f"brain_{STAMP}.csv", out / f"brain_{STAMP}.md"
    rows = []
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["backend", "repeat", "kind", "scene", "question", "reply",
                         "answered_by", "first_token_s", "first_audio_s", "total_s",
                         "grounded_auto", "passed", "reason"])
        for name in args.backends:
            use = cases[:args.failover_n] if name == "failover" else cases
            await run_backend(name, use, speaker, args.repeat, writer, rows)
            f.flush()

    L = [f"# Brain benchmark ({STAMP})\n",
         f"Mac model `{brain.BIG_MODEL}` at {brain.MAC_HOST}, Pi model `{brain.SMALL_MODEL}`. "
         f"Audio: {'printed (no Piper)' if args.quiet else 'spoken with Piper'}. "
         "Latency from question to first token / first audio; no Whisper or "
         "end-of-speech wait. Each question is a fresh conversation.\n",
         "## Latency\n", MD_STATS_HEADER]
    for name in args.backends:
        sel = [r for r in rows if r["backend"] == name]
        if not sel:
            continue
        L.append(md_stats_row(f"{name}: first token", latency_stats(r["ft"] for r in sel if r["ft"])))
        L.append(md_stats_row(f"{name}: first audio", latency_stats(r["fa"] for r in sel if r["fa"])))
        L.append(md_stats_row(f"{name}: whole reply", latency_stats(r["total"] for r in sel)))
    L += ["\n## Grounding and correctness\n",
          "| backend | kind | n | passed | grounded (auto) |", "|---|---|---|---|---|"]
    for name in args.backends:
        sel = [r for r in rows if r["backend"] == name]
        for kind in dict.fromkeys(r["kind"] for r in sel):
            k = [r for r in sel if r["kind"] == kind]
            L.append(f"| {name} | {kind} | {len(k)} | {sum(r['passed'] for r in k)}/{len(k)} | "
                     f"{sum(r['grounded'] for r in k)}/{len(k)} |")
        if sel:
            p, g = sum(r["passed"] for r in sel), sum(r["grounded"] for r in sel)
            L.append(f"| **{name}** | **all** | {len(sel)} | **{p}/{len(sel)} ({p / len(sel):.0%})** "
                     f"| **{g}/{len(sel)} ({g / len(sel):.0%})** |")
    wrong_source = [r for r in rows if r["backend"] != "mac" and r["source"] != "pi"
                    or r["backend"] == "mac" and r["source"] != "mac"]
    if wrong_source:
        L.append(f"\nNote: {len(wrong_source)} replies came from an unexpected model "
                 "(check the answered_by column).")
    summary = "\n".join(L) + "\n"
    md_path.write_text(summary)
    print("\n" + summary)
    print(f"[saved {csv_path} and {md_path}]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()
