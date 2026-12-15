"""
evalkit.py - shared helpers for the evaluation scripts (evaluate.py,
test_wer.py, test_brain.py). No extra dependencies.

  wer(ref, hyp)                 word error rate with substitution/deletion/insertion counts
  corpus_wer(pairs)             WER over many sentences (total errors / total ref words)
  parse_scene(scene)            "2 people (left), 1 cup (right)" -> {"person": 2, "cup": 1}
  check_grounding(scene, reply) which objects the reply claims to see, and which of
                                those are not in the scene (hallucinations)
  latency_stats(values)         n / mean / median / p90 / min / max
"""

import re
import statistics
from dataclasses import dataclass, field

from vision import COCO_CLASSES    # plain list, importing it doesn't touch the camera
from brain import _PLURALS

RESULTS_DIR = "eval_results"


# --------------------------------------------------------------------------
# Word error rate
# --------------------------------------------------------------------------
_WAKE = re.compile(r"^\s*(hey|hay|a)[,\s]+jarvis[,.!?\s]*", re.I)
_PUNCT = re.compile(r"[^\w\s']")
_CONTRACTIONS = {
    "what's": "what is", "that's": "that is", "it's": "it is", "there's": "there is",
    "i'm": "i am", "you're": "you are", "don't": "do not", "can't": "cannot",
    "isn't": "is not", "aren't": "are not", "won't": "will not", "i'll": "i will",
    "let's": "let us", "where's": "where is", "who's": "who is", "how's": "how is",
}


def normalize(text, strip_wake=True):
    """Lowercase, drop punctuation, expand common contractions, optionally
    remove a leading 'hey jarvis' (Whisper sometimes keeps the wake word)."""
    text = (text or "").strip()
    if strip_wake:
        text = _WAKE.sub("", text)
    text = text.lower().replace("’", "'")
    text = _PUNCT.sub(" ", text)
    words = []
    for w in text.split():
        w = w.strip("'")
        if w:
            words.extend(_CONTRACTIONS.get(w, w).split())
    return words


@dataclass
class WER:
    ref_words: int
    sub: int
    dele: int
    ins: int

    @property
    def errors(self):
        return self.sub + self.dele + self.ins

    @property
    def rate(self):
        return self.errors / self.ref_words if self.ref_words else float(self.errors > 0)


def wer(ref, hyp, strip_wake=True):
    r, h = normalize(ref, strip_wake), normalize(hyp, strip_wake)
    # Levenshtein over words, keeping (cost, sub, del, ins) per cell
    prev = [(j, 0, 0, j) for j in range(len(h) + 1)]
    for i in range(1, len(r) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                cur.append(prev[j - 1])
                continue
            s, d, n = prev[j - 1], prev[j], cur[j - 1]
            best = min((s[0], 0), (d[0], 1), (n[0], 2))[1]
            if best == 0:
                cur.append((s[0] + 1, s[1] + 1, s[2], s[3]))
            elif best == 1:
                cur.append((d[0] + 1, d[1], d[2] + 1, d[3]))
            else:
                cur.append((n[0] + 1, n[1], n[2], n[3] + 1))
        prev = cur
    _, sub, dele, ins = prev[-1]
    return WER(len(r), sub, dele, ins)


def corpus_wer(pairs, strip_wake=True):
    """pairs: iterable of (reference, hypothesis). Returns a WER summed over all."""
    total = WER(0, 0, 0, 0)
    for ref, hyp in pairs:
        w = wer(ref, hyp, strip_wake)
        total = WER(total.ref_words + w.ref_words, total.sub + w.sub,
                    total.dele + w.dele, total.ins + w.ins)
    return total


# --------------------------------------------------------------------------
# Grounding
# --------------------------------------------------------------------------
# every way a reply can name a COCO class -> the class
_NAMES = {}
for _c in COCO_CLASSES:
    _NAMES[_c] = _c
    _NAMES[_PLURALS.get(_c, _c + "s")] = _c
_NAMES.update({
    "persons": "person", "someone": "person", "somebody": "person",
    "phone": "cell phone", "phones": "cell phone", "cellphone": "cell phone",
    "television": "tv", "tvs": "tv", "monitor": "tv", "sofa": "couch",
    "table": "dining table", "plant": "potted plant", "hair dryer": "hair drier",
    "ball": "sports ball", "glass": "wine glass", "doughnut": "donut",
    "fridge": "refrigerator", "motorbike": "motorcycle", "bike": "bicycle",
    "mug": "cup", "remote control": "remote", "teddy": "teddy bear",
})
# a few class words are also everyday words; only count them as objects in
# clearly object-like phrasing ("an orange", "the orange")
_AMBIGUOUS = {"orange", "tie", "bear", "mouse", "remote", "glass", "ball"}
_NAME_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _NAMES), key=len, reverse=True)) + r")\b", re.I)
_NEGATION = re.compile(
    r"\b(no|not|nothing|nobody|none|never|without|cannot|unable|neither|nor|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|can't|couldn't|"
    r"dont|doesnt|isnt|arent|cant)\b|n't\b", re.I)
_HYPOTHETICAL = re.compile(r"\b(if|would|could you|can you|do you want|show me|hold up)\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
_SCENE_ITEM = re.compile(r"(\d+)\s+([a-z][a-z ]*?)\s*\(")


def parse_scene(scene):
    """'2 people (center, left), 1 cup (right)' -> {'person': 2, 'cup': 1}.
    'nothing detected' / 'camera feed unavailable' -> {}."""
    found = {}
    for n, name in _SCENE_ITEM.findall((scene or "").lower()):
        cls = _NAMES.get(name.strip(), name.strip())
        found[cls] = found.get(cls, 0) + int(n)
    return found


@dataclass
class Grounding:
    claimed: set = field(default_factory=set)       # objects the reply says it sees
    hallucinated: set = field(default_factory=set)  # claimed but not in the scene
    denied: set = field(default_factory=set)        # objects mentioned only in negated sentences

    @property
    def grounded(self):
        return not self.hallucinated


def check_grounding(scene, reply):
    """Heuristic check of one reply against the scene line Gemma was given.

    A sentence that names an object counts as a claim unless it is negated
    ("I don't see a dog"), a question, or hypothetical ("if you hold up a cup").
    A claim is a hallucination if that class is not in the scene.
    """
    present = set(parse_scene(scene))
    g = Grounding()
    for sentence in _SENTENCES.split(reply or ""):
        names = [m.group(1).lower() for m in _NAME_RE.finditer(sentence)]
        if not names:
            continue
        lowered = sentence.lower()
        for name in names:
            cls = _NAMES[name]
            if name in _AMBIGUOUS and not re.search(
                    rf"\b(a|an|the|one|two|\d+|some)\s+{re.escape(name)}\b", lowered):
                continue
            if (_NEGATION.search(sentence) or sentence.rstrip().endswith("?")
                    or _HYPOTHETICAL.search(sentence)):
                g.denied.add(cls)
            else:
                g.claimed.add(cls)
    g.hallucinated = g.claimed - present
    g.denied -= g.claimed
    return g


def yes_no(value):
    """Parse a hand-filled yes/no cell. Returns True, False or None (blank/unknown)."""
    v = (value or "").strip().lower()
    if v in {"y", "yes", "1", "true", "t", "ok", "correct"}:
        return True
    if v in {"n", "no", "0", "false", "f", "wrong", "incorrect"}:
        return False
    return None


# --------------------------------------------------------------------------
# Latency
# --------------------------------------------------------------------------
def percentile(values, p):
    """Linear-interpolated percentile (p in 0..100), same as numpy's default."""
    xs = sorted(values)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def latency_stats(values):
    xs = [float(v) for v in values if v not in ("", None)]
    if not xs:
        return None
    return {"n": len(xs), "mean": statistics.fmean(xs), "median": statistics.median(xs),
            "p90": percentile(xs, 90), "min": min(xs), "max": max(xs)}


def fmt_stats(s, unit="s"):
    if not s:
        return "no data"
    return (f"n={s['n']:<3} median {s['median']:.2f}{unit}  p90 {s['p90']:.2f}{unit}  "
            f"mean {s['mean']:.2f}{unit}  (min {s['min']:.2f}, max {s['max']:.2f})")


def md_stats_row(label, s):
    if not s:
        return f"| {label} | 0 | – | – | – | – | – |"
    return (f"| {label} | {s['n']} | {s['median']:.2f} | {s['p90']:.2f} | "
            f"{s['mean']:.2f} | {s['min']:.2f} | {s['max']:.2f} |")


MD_STATS_HEADER = ("| | n | median (s) | p90 (s) | mean (s) | min (s) | max (s) |\n"
                   "|---|---|---|---|---|---|---|")
