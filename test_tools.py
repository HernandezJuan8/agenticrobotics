"""
test_tools.py - automatic test of Gemma's tool use (no camera, mic or speaker needed).

1. Tool choice: fixed typed requests, each with the tool Gemma should pick
   (or none). Scores the right tool and the right object.
2. Goal end-to-end: Gemma sets watch_for/set_timer, fake detections/time make
   the goal happen, and the robot's spoken announcement is checked.

    GEMMA_HOST=http://Juans-MacBook-Pro.local:11434 ~/CS687/bin/python test_tools.py
Writes eval_results/tools_<time>.md. Uses its own logs, not the real ones.
"""

import asyncio
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("NO_AUDIO", "1")
OUT = Path("eval_results")
OUT.mkdir(exist_ok=True)
STAMP = f"{datetime.now():%Y%m%d_%H%M%S}"
os.environ["LATENCY_LOG"] = str(OUT / f"tools_latency_{STAMP}.csv")
os.environ["TOOL_LOG"] = str(OUT / f"tools_log_{STAMP}.csv")

import brain as brain_mod          # noqa: E402  (env vars must be set first)
import tools                       # noqa: E402

# (request, scene, expected tool or None, expected object label or None)
CASES = [
    ("Let me know when my roommate gets home.", "nothing detected", "watch_for", "person"),
    ("Tell me if the cat shows up.", "1 person (center)", "watch_for", "cat"),
    ("Alert me when my laptop is gone.", "1 person (center), 1 laptop (left)", "watch_for", "laptop"),
    ("Can you watch for my coffee mug?", "1 person (center)", "watch_for", "cup"),
    ("Where did I leave my phone?", "1 person (center)", "where_is", "cell phone"),
    ("Have you seen my water bottle anywhere?", "1 person (center)", "where_is", "bottle"),
    ("Remind me in two minutes to take out the laundry.", "1 person (center)", "set_timer", None),
    ("Set a timer for ten minutes for the pasta.", "1 person (center)", "set_timer", None),
    ("What are you watching for right now?", "1 person (center)", "list_goals", None),
    ("Stop watching for the cat.", "1 person (center)", "cancel_goal", None),
    ("What color is my shirt?", "1 person (center)", "look_closely", None),
    ("Can you read what's written on this can?", "1 person (center), 1 bottle (center)", "look_closely", None),
    ("What color is the wall in front of you?", "nothing detected", "look_closely", None),
    ("What do you see?", "1 person (center), 1 cup (right)", None, None),
    ("Tell me a joke.", "1 person (center)", None, None),
    ("Thanks!", "1 person (center)", None, None),
    ("What's the capital of France?", "nothing detected", None, None),
    ("How are you doing today?", "1 person (center)", None, None),
    ("Is there a cup in front of you?", "1 person (center), 1 cup (right)", None, None),
]


def fake_snapshot(path):
    """Stands in for the camera: copies the newest saved frame."""
    frames = sorted(Path("robot_logs").glob("turn_*.jpg"))
    if not frames:
        return False
    shutil.copy(frames[-1], path)
    return True


class Recorder(tools.Agent):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = []

    def run(self, name, args, source=""):
        self.calls.append((name, args))
        return super().run(name, args, source)

    def _log(self, tool, args, result, source):
        if tool == "look_closely":
            self.calls.append((tool, args))
        super()._log(tool, args, result, source)


def label_of(args):
    for key in ("object", "what"):
        if args and key in args:
            return tools.to_label(args[key])
    return None


async def main():
    agent = Recorder(log_path=Path(os.environ["TOOL_LOG"]))
    brain = brain_mod.Brain(agent=agent, snapshot=fake_snapshot)
    await brain.warm_up()
    if not brain.mac_ok:
        print("Mac not reachable - this test measures the Mac model. Set GEMMA_HOST.")
        sys.exit(1)

    rows, right = [], 0
    for text, scene, want, want_label in CASES:
        brain.history = brain.history[:1]          # each case starts fresh
        agent.calls.clear()
        agent.goals = [g for g in agent.goals if g["label"] == "cat"]   # for list/cancel cases
        if "cat" in text.lower() and "stop" in text.lower() and not agent.goals:
            agent.watch_for("cat")
        t0 = time.monotonic()
        reply = await brain.respond(text, scene, speech_end=t0)
        secs = time.monotonic() - t0
        names = [c[0] for c in agent.calls]
        got = names[0] if names else None
        got_label = label_of(agent.calls[0][1]) if agent.calls else None
        ok = got == want and (want_label is None or got_label == want_label)
        right += ok
        rows.append((text, want or "-", f"{got or '-'}{f' ({got_label})' if got_label else ''}",
                     "yes" if ok else "**no**", f"{secs:.1f}", reply.replace("|", "/")))
        print(f"{'OK ' if ok else 'BAD'} {text!r}: want {want}, got {names} -> {reply}")

    # --- goal end to end ---
    e2e = []
    brain.history = brain.history[:1]
    agent.goals.clear()
    agent.update([], time.monotonic())
    await brain.respond("Let me know when a cup shows up.", "1 person (center)")
    t = time.monotonic()
    fired = []
    for i in range(10):                       # cup held up in view for 2 s
        fired += agent.update([("person", 0.9, 0.5), ("cup", 0.8, 0.8)], t + i * 0.2)
    if fired:
        said = await brain.respond(fired[0], "1 person (center), 1 cup (right)", use_tools=False)
        e2e.append(("watch_for cup -> cup appears", "yes", said))
    else:
        e2e.append(("watch_for cup -> cup appears", "**no**", "goal never fired"))

    agent.goals.clear()
    await brain.respond("Remind me in 3 seconds to stretch.", "1 person (center)")
    timers = [g for g in agent.goals if g["kind"] == "timer"]
    fired = []
    end = time.monotonic() + 15
    while timers and not fired and time.monotonic() < end:
        await asyncio.sleep(0.2)
        fired = agent.update([], time.monotonic())
    if fired:
        said = await brain.respond(fired[0], "1 person (center)", use_tools=False)
        e2e.append(("set_timer 3 s -> reminder", "yes", said))
    else:
        e2e.append(("set_timer 3 s -> reminder", "**no**",
                    "no timer was set" if not timers else "timer never fired"))
    for name, ok, said in e2e:
        print(f"[e2e] {name}: {ok} -> {said}")

    n = len(CASES)
    report = OUT / f"tools_{STAMP}.md"
    with report.open("w") as f:
        f.write(f"# Tool-use test, {datetime.now():%Y-%m-%d %H:%M}\n\n")
        f.write(f"Model: {brain.big_model} on {brain.mac_host}\n\n")
        f.write(f"**Tool choice: {right}/{n} correct ({100 * right / n:.0f}%)**\n\n")
        f.write("| Request | Expected | Gemma chose | Correct | Seconds | Reply |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
        f.write("\n## Goals end to end\n\n| Test | Worked | What the robot said |\n|---|---|---|\n")
        for name, ok, said in e2e:
            f.write(f"| {name} | {ok} | {said.replace('|', '/')} |\n")
    print(f"\nTool choice: {right}/{n}. Report: {report}")


if __name__ == "__main__":
    asyncio.run(main())
