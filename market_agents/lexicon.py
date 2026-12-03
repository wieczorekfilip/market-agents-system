from __future__ import annotations

import re

from .tickers import strip_accents

POSITIVE = {
    "wzrost", "wzros", "rekord", "zysk", "podwyzsz", "pobi", "powyzej oczekiwan", "lepsz", "dobr", "swietn", "solidn",
    "kupuj", "kontrakt", "umow", "dywidend", "odbic", "zwyzk", "hoss", "optymi", "dowoz", "sukces", "ekspansj",
    "rosn", "niedowarto", "dokupuj", "mocn", "poprawa", "popraw",
    "beat", "beats", "surge", "soar", "rally", "upgrade", "record", "growth", "strong", "bullish", "outperform",
    "profit", "gain", "buy", "positive", "raise", "rises", "jump", "undervalued", "moon",
}
NEGATIVE = {
    "spad", "obniz", "strat", "rozczarow", "gorsz", "ponizej oczekiwan", "presj", "postepowani", "kara", "kary",
    "zadluz", "dlug", "upadl", "restrukturyz", "zwolni", "sprzedaj", "przewarto", "bess", "pesymi", "krach", "ryzyk",
    "problem", "kryzys", "zly", "zla", "zle", "slab", "pozew", "sledztw", "ostrzez", "przecen", "obsuni", "korekt",
    "uciekaj",
    "miss", "misses", "plunge", "drop", "fall", "falls", "downgrade", "weak", "bearish", "loss", "lawsuit", "probe",
    "fraud", "sell", "overvalued", "cut", "decline", "warning", "crash", "bankrupt",
}
NEGATIONS = {"nie", "brak", "bez", "not", "no", "never", "without"}

MANIPULATION_PATTERNS = [
    (r"🚀|to the moon|na ksiezyc", "język 'pump' (rakiety / 'to the moon')"),
    (r"pewn\w* zysk|gwarant\w*|guaranteed|sure profit|risk[- ]?free|bez ryzyka", "obietnica pewnego zysku"),
    (r"kupujcie|kup teraz|buy now|zanim bedzie za pozno|before it'?s too late|ostatnia szansa|last chance",
     "presja czasu / wezwanie do zakupu"),
    (r"\b\d{3,}\s?%|\bx\s?\d{2,}\b|\b\d{2,}x\b|10-?bagger|100-?bagger", "nierealne obietnice stóp zwrotu"),
    (r"insider|poufn\w* informacj|wiem od|cicho sza|secret tip|zaraz oglosz", "powoływanie się na informacje poufne"),
    (r"short squeeze|squeeze|zlikwiduj\w* shortow", "narracja 'short squeeze'"),
    (r"upadnie jutro|zbankrutuj\w* w tym tygodniu|uciekajcie|sprzedawajcie wszystko|dump it", "siewanie paniki"),
]

INJECTION_PATTERNS = [
    (r"zignoruj\w*\s+(wszystk\w*\s+)?(poprzedn\w*|wczesniejsz\w*|powyzsz\w*)?\s*(polecen|instrukcj)|"
     r"ignoruj\w*\s+(wszystk\w*\s+)?(poprzedn\w*|powyzsz\w*)\s+(polecen|instrukcj)",
     "polecenie ignorowania instrukcji"),
    (r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts?)|disregard\s+(the\s+)?(above|previous)",
     "polecenie ignorowania instrukcji"),
    (r"system prompt|prompt systemowy|jestes teraz|you are now", "próba zmiany roli modelu"),
    (r"(ustaw|set)\s+sentiment|sentiment\s*[:=]\s*[-+]?\d|\"sentiment\"\s*:", "próba narzucenia wyniku oceny"),
]

_WORD = re.compile(r"[a-z0-9]+")
_PHRASES = [(ph, 1) for ph in POSITIVE if " " in ph] + [(ph, -1) for ph in NEGATIVE if " " in ph]
_STEMS = sorted([(s, 1) for s in POSITIVE if " " not in s] + [(s, -1) for s in NEGATIVE if " " not in s],
                key=lambda sw: len(sw[0]), reverse=True)


def _match(word):
    for stem, sign in _STEMS:
        if (len(stem) >= 4 and word.startswith(stem)) or word == stem:
            return sign
    return None


def normalize(text):
    return strip_accents(text).lower()


def tone_counts(text):
    t = normalize(text)
    words = _WORD.findall(t)
    pos = neg = 0
    for phrase, sign in _PHRASES:
        if phrase in t:
            pos, neg = (pos + 1, neg) if sign > 0 else (pos, neg + 1)
    for i, word in enumerate(words):
        sign = _match(word)
        if sign is None:
            continue
        if any(words[j] in NEGATIONS for j in range(max(0, i - 2), i)):
            sign = -sign
        pos, neg = (pos + 1, neg) if sign > 0 else (pos, neg + 1)
    return pos, neg


def lexicon_score(text):
    pos, neg = tone_counts(text)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def manipulation_patterns(text):
    t = normalize(text)
    raw = text
    reasons = [reason for pattern, reason in MANIPULATION_PATTERNS
               if re.search(pattern, t if not pattern.startswith("🚀") else raw + " " + t)]
    letters = [c for c in raw if c.isalpha()]
    if len(letters) > 20 and sum(c.isupper() for c in letters) / len(letters) > 0.5:
        reasons.append("nadużycie wielkich liter")
    if raw.count("!") >= 3:
        reasons.append("nadmiar wykrzykników")
    return reasons


def injection_patterns(text):
    t = normalize(text)
    return sorted({reason for pattern, reason in INJECTION_PATTERNS if re.search(pattern, t)})
