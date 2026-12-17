"""Data utilities: CSV loader for real corpora + a synthetic generator for offline demos.

Real data: any CSV with columns  title,text,label  (label 1 = fake/misleading, 0 = reliable).
Recommended: ISOT Fake/Real News, LIAR, FakeNewsNet.
The synthetic generator plants some cues that are NOT in the seed lexicons (HIDDEN_MARKERS)
so the discovery module can be validated; on real data you should rely on real corpora only.
"""
import random
import pandas as pd

SUBJ = ["the city council", "the health ministry", "a federal court", "the central bank", "researchers at the university",
        "the transport authority", "the election commission", "a local hospital", "the energy regulator", "the education department"]
ACT = ["approved", "announced", "published", "reviewed", "proposed", "delayed", "confirmed"]
OBJ = ["a new budget plan", "revised safety guidelines", "the annual report", "a pilot program", "updated vaccination figures",
       "a water supply contract", "new tax rules", "an infrastructure project"]
SRC = ["a spokesperson", "the ministry statement", "official figures", "a published study", "the agency report"]
MON = ["January", "March", "May", "July", "September", "October"]
HIDDEN_MARKERS = ["wake up people", "share before it gets deleted", "do your own research", "the mainstream media won't tell you",
                  "what they don't want you to know", "ask yourself why"]

def _f(t, r):
    return t.format(S=r.choice(SUBJ), A=r.choice(ACT), O=r.choice(OBJ), SRC=r.choice(SRC), N=r.randint(2, 48),
                    M=r.choice(MON), H=r.choice(HIDDEN_MARKERS))

REAL = ["{S} {A} {O} on Tuesday, according to {SRC}.", "{SRC} said the measure would affect about {N} percent of residents.",
        "The decision follows a review that began in {M}.", "{S} did not respond immediately to a request for comment.",
        "Critics said more data was needed, while supporters argued the plan was cost effective.",
        "The report, published in {M}, covers {N} districts and may be revised next year.",
        "\"We will monitor the results closely,\" {SRC} said.", "Officials confirmed that {O} will be reviewed again in {M}."]
REAL_EMO = ["The tragic accident left families devastated, officials said.", "Residents expressed fear and anger over {O}.",
            "It was the worst flood in {N} years, {SRC} reported."]
FAKE = ["SHOCKING: {S} secretly {A} {O} and they are hiding the truth!", "You won't believe what {S} just did with {O}!!!",
        "This is absolutely the worst scandal in history, everyone knows it.", "{H}!", "Insiders allegedly claim it might be a total cover-up, but it is 100% proven.",
        "Sources say maybe millions could be affected, nobody is talking about it.", "{H}. {S} {A} {O} and nobody is asking why.",
        "Absolutely disgusting betrayal, and the traitors will never admit it!", "Is this the END of our freedom? {H}."]
NEUTRAL = ["{S} {A} {O}.", "The change takes effect in {M}.", "About {N} people attended the meeting."]

def synthetic(n=3000, seed=0):
    r = random.Random(seed)
    rows = []
    for i in range(n):
        y = i % 2
        pf = r.uniform(0.2, 0.75) if y else 0.04
        pe = 0.10 if not y else 0.03
        sents = []
        for _ in range(r.randint(5, 9)):
            u = r.random()
            pool = FAKE if u < pf else REAL_EMO if u < pf + pe else (REAL if r.random() < 0.7 else NEUTRAL)
            sents.append(_f(r.choice(pool), r))
        title = _f(r.choice(["SHOCKING: {S} {A} {O} - nobody is talking about it", "BREAKING: {S} {A} {O}!!!"]) if y and r.random() < 0.7
                   else "{S} {A} {O}", r)
        rows.append((title, " ".join(sents), y))
    return pd.DataFrame(rows, columns=["title", "text", "label"]).sample(frac=1, random_state=seed).reset_index(drop=True)

def load_csv(path):
    df = pd.read_csv(path)
    if "title" not in df: df["title"] = ""
    df["title"] = df["title"].fillna("")
    return df[["title", "text", "label"]].dropna().reset_index(drop=True)
