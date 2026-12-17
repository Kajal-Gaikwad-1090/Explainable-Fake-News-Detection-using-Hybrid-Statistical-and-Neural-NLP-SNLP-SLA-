"""Hand-crafted linguistic feature extractor (statistical side of the hybrid)."""
import re
import numpy as np
from . import lexicons as L

TOK = re.compile(r"[A-Za-z']+|\d+(?:[.,]\d+)*%?")
SENT = re.compile(r"(?<=[.!?])\s+")

def tokenize(text):
    out = []
    for t in TOK.findall(text.lower()):
        out.append("<num>" if t[0].isdigit() else t.strip("'"))
    return [t for t in out if t]

FEATURES = ["emotion_rate", "sensational_rate", "uncertainty_rate", "absolutist_rate", "superlative_rate",
            "attribution_rate", "pronoun_rate", "caps_ratio", "exclam_per_sent", "question_per_sent",
            "clickbait_phrases", "quote_density", "number_density", "avg_sent_len", "type_token_ratio",
            "title_caps_ratio", "title_emotion_gap", "title_body_overlap", "mixed_certainty"]

def _rate(toks, lex):
    return 100.0 * sum(t in lex for t in toks) / max(len(toks), 1)

def _caps(text):
    w = re.findall(r"[A-Za-z]{3,}", text)
    return sum(x.isupper() for x in w) / max(len(w), 1)

class LinguisticFeatures:
    names = FEATURES

    def one(self, title, body):
        full = f"{title}. {body}"
        toks, bt, tt = tokenize(full), tokenize(body), tokenize(title)
        sents = [s for s in SENT.split(full) if s.strip()] or [full]
        low = full.lower()
        unc, abso = _rate(toks, L.UNCERTAINTY), _rate(toks, L.ABSOLUTIST)
        emo_t = _rate(tt, L.EMOTION | L.SENSATIONAL)
        emo_b = _rate(bt, L.EMOTION | L.SENSATIONAL)
        content = lambda ts: {t for t in ts if t not in L.STOP and len(t) > 2}
        a, b = content(tt), content(bt)
        overlap = len(a & b) / max(len(a), 1)
        return [_rate(toks, L.EMOTION), _rate(toks, L.SENSATIONAL), unc, abso, _rate(toks, L.SUPERLATIVE),
                _rate(toks, L.ATTRIBUTION), _rate(toks, L.PRONOUNS), _caps(full),
                full.count("!") / len(sents), full.count("?") / len(sents),
                sum(p in low for p in L.CLICKBAIT), full.count('"') / 2 / len(sents),
                _rate(toks, {"<num>"}), len(toks) / len(sents), len(set(toks)) / max(len(toks), 1),
                _caps(title), emo_t - emo_b, overlap, min(unc, abso)]

    def transform(self, titles, texts):
        return np.array([self.one(t, b) for t, b in zip(titles, texts)], dtype=float)
