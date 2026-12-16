"""Pure-Python helpers (no torch): config, answer extraction, verdict parsing, statistics."""
import json
import math
import re
from pathlib import Path

DEFAULTS = {"seed": 42, "source": "sample", "model": "Qwen/Qwen2.5-0.5B-Instruct", "load_in_4bit": False,
            "n_arithmetic": 12, "n_commonsense": 12, "batch_size": 8, "max_new_tokens": 320}


def load_config(path=None):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(json.loads(Path(path).read_text()))
    return cfg


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- answer extraction
_FINAL = re.compile(r"final answer\s*[:\-]?", re.I)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _after_last_final(text):
    hits = list(_FINAL.finditer(text))
    return text[hits[-1].end():] if hits else None


def extract_number(text):
    """The number after 'Final answer:' (first one), or else the last number in the text."""
    tail = _after_last_final(text)
    nums = _NUM.findall(tail if tail is not None else text)
    if not nums:
        return None
    raw = nums[0] if tail is not None else nums[-1]
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def number_is_correct(pred, gold):
    return pred is not None and abs(pred - float(gold)) < 1e-6


def extract_choice(text, labels="ABCDE"):
    """The option letter after 'Final answer:'. Returns None if no clear letter is given."""
    tail = _after_last_final(text)
    if tail is None:
        m = re.search(r"answer is\s*\(?([" + labels + r"])\)?\b", text)
        return m.group(1) if m else None
    m = re.search(r"\b([" + labels + r"])\b", tail)
    return m.group(1) if m else None


def parse_verdict(text):
    """Returns (flagged, parsed). flagged=True only for an explicit 'VERDICT: INVALID'."""
    hits = list(re.finditer(r"verdict\s*:\s*\**\s*(invalid|valid)", text, re.I))
    if not hits:
        return False, False
    return hits[-1].group(1).lower() == "invalid", True


# ---------------------------------------------------------------- statistics
def sign_test_p(fixed, broken):
    """Two-sided exact sign test on the examples where the two methods disagree."""
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(base_correct, ver_correct):
    """Paired comparison of baseline and verifier on the same examples."""
    n = len(base_correct)
    base_acc = sum(base_correct) / n
    ver_acc = sum(ver_correct) / n
    fixed = sum(1 for b, v in zip(base_correct, ver_correct) if not b and v)
    broken = sum(1 for b, v in zip(base_correct, ver_correct) if b and not v)
    return {
        "n": n,
        "base_accuracy": round(base_acc, 4),
        "verifier_accuracy": round(ver_acc, 4),
        "change_points": round((ver_acc - base_acc) * 100, 2),
        "change_relative_percent": round((ver_acc - base_acc) / base_acc * 100, 2) if base_acc else None,
        "fixed": fixed,
        "broken": broken,
        "sign_test_p": round(sign_test_p(fixed, broken), 4),
    }
