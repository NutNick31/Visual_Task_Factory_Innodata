"""Parse and normalize free-text model replies."""

from __future__ import annotations

import re

_ANSWER_RE = re.compile(r"ANSWER\s*[:=]\s*(.+)", re.IGNORECASE)

NUMBER_WORDS = {
    "zero": 0, "none": None, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}
NONE_WORDS = (
    "none", "n/a", "na", "unanswerable", "not answerable", "cannot be determined",
    "can't be determined", "cannot be answered", "not present", "not shown", "unknown",
    "not in the chart", "not in the image", "no such", "does not exist", "not available",
    "insufficient information",
)
MONTH_ALIASES = {
    "january": "jan", "february": "feb", "march": "mar", "april": "apr", "june": "jun",
    "july": "jul", "august": "aug", "september": "sep", "sept": "sep", "october": "oct",
    "november": "nov", "december": "dec",
}


def extract_answer(raw: str | None) -> str | None:
    """The text after the last 'ANSWER:' marker, else a short bare reply, else None."""
    if not raw:
        return None
    matches = _ANSWER_RE.findall(raw)
    if matches:
        ans = matches[-1].strip().splitlines()[0].strip()
    else:
        stripped = raw.strip()
        if len(stripped) > 40 or "\n" in stripped:
            return None
        ans = stripped
    ans = ans.strip().strip("`*\"' ").rstrip(".").strip()
    return ans or None


def norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\"'`*_{}\[\]()]", "", s)
    s = re.sub(r"[.,;:!?]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    words = [MONTH_ALIASES.get(w, w) for w in s.split(" ")]
    return " ".join(words)


def is_none_answer(s: str) -> bool:
    t = norm_text(s)
    return any(t == w or t.startswith(w + " ") for w in NONE_WORDS)


def parse_number(s: str) -> float | None:
    t = s.lower().replace(",", "").replace("−", "-")
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    if m:
        return float(m.group(0))
    for w in re.findall(r"[a-z]+", t):
        if w in NUMBER_WORDS and NUMBER_WORDS[w] is not None:
            return float(NUMBER_WORDS[w])
    return None


def match_label(s: str, choices: list[str]) -> str | None:
    """Map a reply onto exactly one of the valid labels, or None."""
    t = norm_text(s)
    normed = {norm_text(c): c for c in choices}
    if t in normed:
        return normed[t]
    # Strip common filler: "the bar for X", "category X", "X bar"
    t2 = re.sub(r"\b(the|bar|bars|category|slice|series|line|month|for|of|labeled|labelled)\b", " ", t)
    t2 = re.sub(r"\s+", " ", t2).strip()
    if t2 in normed:
        return normed[t2]
    hits = [orig for n, orig in normed.items() if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", t)]
    if len(hits) == 1:
        return hits[0]
    return None


def parse_yesno(s: str) -> str | None:
    t = norm_text(s)
    if re.match(r"^(yes|true|correct)\b", t):
        return "yes"
    if re.match(r"^(no|false|incorrect)\b", t):
        return "no"
    return None
