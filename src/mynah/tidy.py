"""Deterministic text tidy for FireRedASR2 output ("整理大小写与标点").

FireRedASR2 (sherpa-onnx build) emits English in ALL CAPS and almost no
punctuation; the MLX build lower-cases everything. This module repairs that
with plain rules — no model, no network, no randomness.

Hard guarantees (tested):
  * Chinese characters and digits are NEVER changed, reordered or removed.
    Only the case of ASCII letters and the insertion of punctuation change.
  * Text that already looks cased/punctuated passes through unchanged:
    an English run is only touched when it is ALL CAPS or has NO capitals.
  * Idempotent: tidy(tidy(x)) == tidy(x).

Limits (by design — see docs/fire-engines-comparison.md):
  * Sentence boundaries inside a long English run are a heuristic, and commas
    inside Chinese are not guessed. Final punctuation is added once, at the end.
  * Proper nouns not in the term list (built-in + ~/.mynah/tidy_terms.txt) come
    out lower-case. Terms are matched case-insensitively and re-spelled.
"""
from __future__ import annotations

import re
from pathlib import Path

# Canonical spellings. Acronyms stay upper-case; products get their own casing.
BUILTIN_TERMS = """
API URL OK CPU GPU RAM SSD AI ASR LLM TTS UI UX HTTP HTTPS JSON YAML TOML HTML CSS SQL
CLI GUI IDE SDK PDF PNG USB WiFi VPN DNS TCP UDP SSH TLS CI CD PR QA OS iOS macOS iPadOS
Python JavaScript TypeScript Swift Rust JavaNode.js React Vue Docker Kubernetes
GitHub GitLab Claude Anthropic OpenAI Qwen MLX ONNX PyTorch Xcode VSCode VoiceInk MacWhisper
Mynah FireRed FireRedASR2 iPhone iPad iMac MacBook Mac Apple Google Microsoft Windows Linux
Chrome Safari Slack Notion Obsidian Surge LM-Studio HuggingFace
Monday Tuesday Wednesday Thursday Friday Saturday Sunday
January February April June July August September October November December
""".split()

# Words that cannot end a sentence: never split after them.
_NO_END = set("""
the a an of to in on at for with and or but is are was were be been being that this these those
my our your his her their its if as by from than so not no do does did have has had will would can
could should may might must i you we they he she it what how when where why which who whom whose
very more most just also then there here into onto about over under between think know see want need
like make get use take give tell say said saw go going come let put try ask look find feel seem
after before next last day days
""".split())
# Words that plausibly start a new sentence.
_STARTERS = set("""
the i we you it he she they this that there please what how when where why but then now
however maybe
""".split())
_QUESTION_START = set("what how when where why who which is are do does did can could should would will".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'.+#-]*|\d[\d.,:]*")
# An English run: Latin words/digits separated by single spaces; stops at CJK or punctuation.
_RUN = re.compile(r"[A-Za-z][A-Za-z0-9'.+#-]*(?: [A-Za-z0-9][A-Za-z0-9'.+#-]*)*")
_CJK = re.compile(r"[㐀-鿿豈-﫿]")
_END_PUNCT = "。！？.!?…；;，,、:：\"'”’)）]】」』"


def user_terms_path() -> Path:
    from . import paths
    return paths.home() / "tidy_terms.txt"


def load_terms(extra_file: Path | None = None) -> dict[str, str]:
    terms = {t.lower(): t for t in BUILTIN_TERMS}
    p = extra_file if extra_file is not None else user_terms_path()
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not _CJK.search(line):
                terms[line.lower()] = line
    except (OSError, ValueError):
        pass
    return terms


def _needs_tidy(run: str) -> bool:
    letters = [c for c in run if c.isalpha()]
    if not letters:
        return False
    return all(c.isupper() for c in letters) or not any(c.isupper() for c in letters)


def _word_case(w: str, terms: dict[str, str]) -> str:
    low = w.lower()
    stripped = low.rstrip(".")  # "node.js" is a term, "etc." is not
    if low in terms:
        return terms[low]
    if stripped in terms:
        return terms[stripped] + w[len(stripped):]
    if low == "i":
        return "I"
    m = re.fullmatch(r"i'(m|ll|ve|d)", low)
    if m:
        return "I'" + m.group(1)
    return low


def _split_sentences(words: list[str]) -> list[list[str]]:
    if len(words) < 8:
        return [words]
    out: list[list[str]] = []
    cur: list[str] = []
    for i, w in enumerate(words):
        lw = w.lower()
        if (cur and len(cur) >= 3 and lw in _STARTERS and cur[-1].lower() not in _NO_END
                and len(words) - i >= 3):
            out.append(cur)
            cur = []
        cur.append(w)
    out.append(cur)
    return out


def _tidy_run(run: str, terms: dict[str, str], *, sentence_start: bool, final: bool) -> str:
    words = run.split(" ")
    sents = _split_sentences(words)
    parts: list[str] = []
    for si, sent in enumerate(sents):
        cased = [_word_case(w, terms) for w in sent]
        if (si > 0 or sentence_start) and cased and cased[0][:1].isalpha() and cased[0] == cased[0].lower():
            cased[0] = cased[0][:1].upper() + cased[0][1:]
        text = " ".join(cased)
        last = si == len(sents) - 1
        if not last:
            q = sent[0].lower() in _QUESTION_START
            text += "?" if q else "."
        parts.append(text)
    return " ".join(parts)


def tidy(text: str, terms: dict[str, str] | None = None) -> str:
    """Return `text` with English casing restored and final punctuation added."""
    if not text or not text.strip():
        return text
    terms = terms if terms is not None else load_terms()
    src = text.strip()
    out: list[str] = []
    pos = 0
    sentence_start = True
    runs = list(_RUN.finditer(src))
    for m in runs:
        gap = src[pos:m.start()]
        out.append(gap)
        if gap.strip() and gap.rstrip()[-1] in "。！？.!?":
            sentence_start = True
        elif gap.strip():
            sentence_start = sentence_start and not _CJK.search(gap)
        run = m.group(0)
        if _needs_tidy(run):
            at_end = m.end() == len(src)
            out.append(_tidy_run(run, terms, sentence_start=sentence_start, final=at_end))
        else:
            out.append(run)
        sentence_start = False
        pos = m.end()
    out.append(src[pos:])
    res = "".join(out)
    return _final_punct(res, runs[-1].group(0) if runs and runs[-1].end() == len(src) else "")


def _final_punct(s: str, tail_run: str) -> str:
    s = s.rstrip()
    if not s or s[-1] in _END_PUNCT:
        return s
    has_cjk = bool(_CJK.search(s))
    tail_words = len(tail_run.split()) if tail_run else 0
    english_end = bool(tail_run) and (tail_words >= 4 or not has_cjk)
    if english_end:
        # a final English sentence that opens with a question word
        last_start = re.split(r"[.?!] ", s)[-1].split(" ")[0].lower()
        return s + ("?" if last_start in _QUESTION_START and tail_words >= 2 else ".")
    if s[-1] in "吗么":
        return s + "？"
    return s + "。"
