"""
evaluate.py - evaluation report from the robot's real logs.

Reads robot_logs/turns.csv (+ the older robot_logs/grounding_log.csv if it
exists) and latency_log.csv, and reports:

  WER        on turns where you filled in "what_you_actually_said"
  latency    first token / first audio, median and p90, Mac vs Pi fallback;
             Whisper time; spontaneous reactions are excluded
  grounding  automatic check of every reply against its scene line, and your
             hand labels ("matches_camera") where you filled them in, plus how
             often the two agree

Run:
    ~/CS687/bin/python evaluate.py                 # prints and writes eval_results/report_<time>.md
    ~/CS687/bin/python evaluate.py --since 2026-12-05T11:00
    ~/CS687/bin/python evaluate.py --all-latency   # also count latency rows with no
                                                   # matching turn (brain.py typed tests)
    ~/CS687/bin/python evaluate.py --details       # list every turn's WER / grounding verdict

Nothing here writes to the logs.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from evalkit import (MD_STATS_HEADER, RESULTS_DIR, check_grounding, corpus_wer,
                     fmt_stats, latency_stats, md_stats_row, wer, yes_no)

SPONTANEOUS = "[camera, nobody spoke]"


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def column(row, prefix):
    """Find a column by its start ('what_you_actually_said' matches the full header)."""
    for k, v in row.items():
        if k and k.startswith(prefix):
            return v
    return ""


def ts(s):
    try:
        return datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def match_latency(turn, latency_rows, used):
    """latency_log rows are written just before the turns.csv row for the same turn:
    match on transcript text and a timestamp within 5 s."""
    t = ts(turn["timestamp"])
    for i, row in enumerate(latency_rows):
        if i in used or row.get("transcript", "") != turn.get("heard", ""):
            continue
        lt = ts(row["timestamp"])
        if t and lt and abs((t - lt).total_seconds()) <= 5:
            used.add(i)
            return row
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--turns", default="robot_logs/turns.csv")
    ap.add_argument("--old-grounding", default="robot_logs/grounding_log.csv")
    ap.add_argument("--latency", default="latency_log.csv")
    ap.add_argument("--since", help="only rows at or after this ISO time, e.g. 2026-12-05T11:00")
    ap.add_argument("--all-latency", action="store_true",
                    help="include latency rows that have no matching turn")
    ap.add_argument("--details", action="store_true", help="print every turn")
    ap.add_argument("--out", help="report path (default eval_results/report_<time>.md)")
    args = ap.parse_args()
    since = ts(args.since) if args.since else None

    def keep(row):
        t = ts(row.get("timestamp"))
        return since is None or (t is not None and t >= since)

    turns = [r for r in read_csv(args.turns) if keep(r)]
    old = [r for r in read_csv(args.old_grounding) if keep(r)]
    lat = [r for r in read_csv(args.latency) if keep(r)]

    spoken = [r for r in turns if not r.get("heard", "").startswith(SPONTANEOUS)]
    spontaneous = len(turns) - len(spoken)

    lines = []      # markdown report
    out = lines.append
    out(f"# Robot evaluation report\n")
    out(f"Generated {datetime.now():%Y-%m-%d %H:%M}. Sources: `{args.turns}` "
        f"({len(turns)} turns, {spontaneous} spontaneous), `{args.latency}` ({len(lat)} rows)"
        + (f", `{args.old_grounding}` ({len(old)} rows)" if old else "")
        + (f". Only rows since {args.since}." if since else "."))

    # ---------------- WER ----------------
    out("\n## Speech recognition (WER)\n")
    pairs, detail = [], []
    for r in spoken:
        ref = column(r, "what_you_actually_said").strip()
        if not ref or not r.get("audio_file"):        # typed turns have no audio
            continue
        pairs.append((ref, r["heard"]))
        w = wer(ref, r["heard"])
        detail.append(f"| {r['timestamp']} | {ref} | {r['heard']} | {w.rate:.0%} |")
    with_audio = sum(1 for r in spoken if r.get("audio_file"))
    if pairs:
        c = corpus_wer(pairs)
        out(f"**WER {c.rate:.1%}** over {len(pairs)} utterances / {c.ref_words} words "
            f"(substitutions {c.sub}, deletions {c.dele}, insertions {c.ins}). "
            f"Text is lowercased, punctuation removed, contractions expanded, and a "
            f"leading \"hey jarvis\" ignored.")
        if args.details:
            out("\n| time | said | heard | WER |\n|---|---|---|---|")
            lines.extend(detail)
    else:
        out(f"No reference transcripts yet. Fill in `what_you_actually_said` in "
            f"`{args.turns}` for the {with_audio} spoken turns (listen to each `.wav`), "
            f"or run `test_wer.py` for an automatic WER test.")

    # ---------------- latency ----------------
    out("\n## Latency\n")
    used = set()
    rows = []    # (source, first_token, first_audio, whisper)
    for r in spoken:
        m = match_latency(r, lat, used)
        if m:
            rows.append((m["source"], m["first_token_s"], m["first_audio_s"],
                         r.get("whisper_s", "")))
    unmatched = [r for i, r in enumerate(lat) if i not in used
                 and not r.get("transcript", "").startswith(SPONTANEOUS)]
    if args.all_latency:
        rows += [(r["source"], r["first_token_s"], r["first_audio_s"], "") for r in unmatched]
    note = (f"{len(unmatched)} latency rows without a matching turn "
            + ("are included" if args.all_latency else
               "are left out (brain.py typed tests; `--all-latency` includes them)")
            if unmatched else "")
    out("Measured from the end of the user's speech, so it includes the end-of-speech "
        "silence wait (`END_SILENCE`) and Whisper. Spontaneous reactions are excluded. "
        + note + "\n")
    out(MD_STATS_HEADER)
    for src in sorted({s for s, *_ in rows}):
        sel = [r for r in rows if r[0] == src]
        out(md_stats_row(f"{src}: first token", latency_stats(r[1] for r in sel)))
        out(md_stats_row(f"{src}: first audio (what the user feels)",
                         latency_stats(r[2] for r in sel)))
    out(md_stats_row("Whisper transcription", latency_stats(r[3] for r in rows)))
    after = [float(a) - float(w) for _, _, a, w in rows if a and w]
    out(md_stats_row("first audio minus Whisper", latency_stats(after)))
    if not rows:
        out("\nNo latency data.")

    # ---------------- grounding ----------------
    out("\n## Grounding\n")
    g_rows = [(r["timestamp"], r["heard"], r["scene"], r["reply"],
               column(r, "matches_camera")) for r in spoken]
    g_rows += [(r["timestamp"], r["question"], r["scene"], r["reply"],
                column(r, "matches_camera")) for r in old]
    auto_ok, hand, agree, gdetail = 0, [], 0, []
    for t, q, scene, reply, label in g_rows:
        g = check_grounding(scene, reply)
        auto_ok += g.grounded
        h = yes_no(label)
        if h is not None:
            hand.append(h)
            agree += (h == g.grounded)
        if args.details or not g.grounded:
            verdict = "ok" if g.grounded else "HALLUCINATED " + ", ".join(sorted(g.hallucinated))
            gdetail.append(f"| {t} | {scene} | {reply} | {verdict} | {label or ''} |")
    n = len(g_rows)
    if n:
        out(f"**Automatic: {auto_ok}/{n} replies grounded ({auto_ok / n:.0%}).** "
            "A reply fails if it claims to see a COCO object that is not on its scene "
            "line; negated sentences (\"I don't see a dog\"), questions and "
            "hypotheticals don't count as claims. It does not catch wrong counts, "
            "positions, or objects outside the 80 COCO classes.\n")
        if hand:
            out(f"**Hand labels: {sum(hand)}/{len(hand)} match the camera "
                f"({sum(hand) / len(hand):.0%}).** The automatic check agrees with your "
                f"labels on {agree}/{len(hand)} turns.\n")
        else:
            out("No hand labels yet (`matches_camera` column: y / n).\n")
        if gdetail:
            out("| time | scene | reply | auto verdict | hand label |\n|---|---|---|---|---|")
            lines.extend(gdetail)
    else:
        out("No turns to check.")

    report = "\n".join(lines) + "\n"
    print(report)
    path = Path(args.out) if args.out else (
        Path(RESULTS_DIR) / f"report_{datetime.now():%Y%m%d_%H%M%S}.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report)
    print(f"[saved {path}]")


if __name__ == "__main__":
    main()
