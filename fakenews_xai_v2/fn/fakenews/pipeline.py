"""HybridDetector: statistical (TF-IDF + linguistic + discovered-pattern features, logistic regression)
fused with a neural attention-CNN. Gives per-article explanations."""
import html, re
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from .features import LinguisticFeatures, tokenize, TOK
from .neural import Vocab, ppmi_embeddings, AttnCNN
from .discovery import discover, count_hits

LING_SCALE = 0.3

def proper_nouns(texts, min_n=3, thr=0.6):
    """Tokens that are mostly capitalised mid-sentence = names/places -> topic artefacts, not style cues."""
    cap, tot = {}, {}
    for t in texts:
        for k, m in enumerate(re.finditer(r"[A-Za-z']+", t)):
            w = m.group().lower(); tot[w] = tot.get(w, 0) + 1
            if k > 0 and m.group()[0].isupper() and not m.group().isupper(): cap[w] = cap.get(w, 0) + 1
    return frozenset(w for w, n in tot.items() if n >= min_n and cap.get(w, 0) / n > thr)

def _join(t, b): return f"{t}. {b}"

class HybridDetector:
    def __init__(self, use_discovered=True, max_len=200, epochs=6):
        self.use_discovered, self.L, self.epochs = use_discovered, max_len, epochs
        self.ling, self.patterns, self.w = LinguisticFeatures(), [], 0.5

    # ---- feature blocks ----
    def _blocks(self, df):
        toks = [tokenize(_join(t, b)) for t, b in zip(df.title, df.text)]
        ling = self.scaler.transform(self.ling.transform(df.title, df.text)) * LING_SCALE
        disc = np.array([[100.0 * len(count_hits(t, [p["pattern"] for p in self.patterns])) / max(len(t), 1)]
                         for t in toks]) if self.patterns else np.zeros((len(df), 1))
        return dict(tfidf=self.tfidf.transform([_join(t, b) for t, b in zip(df.title, df.text)]),
                    ling=ling, disc=disc * 0.3, toks=toks)

    def _stat_X(self, B):
        parts = [B["tfidf"], csr_matrix(B["ling"])]
        if self.use_discovered: parts.append(csr_matrix(B["disc"]))
        return hstack(parts).tocsr()

    # ---- training ----
    def fit(self, train, val, verbose=True):
        toks = [tokenize(_join(t, b)) for t, b in zip(train.title, train.text)]
        y = train.label.values
        self.scaler = StandardScaler().fit(self.ling.transform(train.title, train.text))
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(
            [_join(t, b) for t, b in zip(train.title, train.text)])
        # neural branch
        self.vocab = Vocab(toks); self.emb = ppmi_embeddings(toks, self.vocab)
        seqs = [self.vocab.encode(t, self.L) for t in toks]
        self.nn = AttnCNN(self.emb, L=self.L).fit(seqs, y, epochs=self.epochs, verbose=verbose)
        # novelty: discover patterns (training data only)
        self.proper = proper_nouns(train.text)
        self.patterns = discover(toks, y, self.nn.attention, self.vocab, self.emb, exclude=self.proper) if self.use_discovered else []
        # statistical branch
        self.stat = LogisticRegression(C=2.0, max_iter=2000).fit(self._stat_X(self._blocks(train)), y)
        # fusion weight chosen on validation set
        ps, pn = self.components(val)
        grid = np.linspace(0, 1, 11)
        self.w = grid[int(np.argmin([log_loss(val.label, np.clip(w * ps + (1 - w) * pn, 1e-6, 1 - 1e-6)) for w in grid]))]
        return self

    def components(self, df):
        B = self._blocks(df)
        ps = self.stat.predict_proba(self._stat_X(B))[:, 1]
        pn = self.nn.predict_proba([self.vocab.encode(t, self.L) for t in B["toks"]])
        return ps, pn

    def predict_proba(self, df):
        ps, pn = self.components(df)
        return self.w * ps + (1 - self.w) * pn

    # ---- explanation ----
    def explain(self, title, text, top=6):
        df = type("D", (), {})(); import pandas as pd
        df = pd.DataFrame({"title": [title], "text": [text]})
        B = self._blocks(df); X = self._stat_X(B)
        ps, pn = self.components(df); prob = float(self.w * ps[0] + (1 - self.w) * pn[0])
        coef = self.stat.coef_[0]; nt = B["tfidf"].shape[1]
        # TF-IDF terms
        row = B["tfidf"].tocoo(); names = self.tfidf.get_feature_names_out()
        terms = sorted(((names[j], float(v * coef[j])) for j, v in zip(row.col, row.data)), key=lambda x: -abs(x[1]))
        # linguistic features
        from .features import FEATURES
        lc = sorted(((n, float(c * coef[nt + i]), ) for i, (n, c) in enumerate(zip(FEATURES, B["ling"][0]))), key=lambda x: -abs(x[1]))
        toks = B["toks"][0]; ids = self.vocab.encode(toks, self.L); att = self.nn.attention(ids) * len(ids)
        hits = count_hits(toks, [p["pattern"] for p in self.patterns]) if self.patterns else []
        top_att = sorted(set((toks[i], round(float(att[i]), 2)) for i in np.argsort(-att)[:top]), key=lambda x: -x[1])
        return dict(prob_misleading=prob, statistical=float(ps[0]), neural=float(pn[0]), fusion_weight_stat=float(self.w),
                    top_terms=[t for t in terms if t[1] > 0][:top], reliable_cues=[t for t in terms if t[1] < 0][:3],
                    linguistic_drivers=[f for f in lc if abs(f[1]) > 0.05][:top], attention_tokens=top_att,
                    discovered_matches=sorted({" ".join(toks[i:i + n]) for i, n in hits}),
                    segments=self._segments(text, att, hits), html=self._render(title, text, att, hits, prob))

    def _segments(self, text, att, hits):
        mark = np.zeros(len(att), bool)
        for i, n in hits: mark[i:i + n] = True
        segs, last, k = [], 0, 0
        for m in TOK.finditer(text):
            if k >= len(att): break
            if m.start() > last: segs.append({"t": text[last:m.start()], "a": 0, "m": False})
            segs.append({"t": m.group(), "a": round(float(att[k]), 2), "m": bool(mark[k])}); last = m.end(); k += 1
        if last < len(text): segs.append({"t": text[last:], "a": 0, "m": False})
        return segs

    def _render(self, title, text, att, hits, prob):
        mark = np.zeros(len(att), bool)
        for i, n in hits: mark[i:i + n] = True
        out, last, k = [], 0, 0
        for m in TOK.finditer(text):
            if k >= len(att): break
            out.append(html.escape(text[last:m.start()])); a = min(att[k] / 4, 1)
            style = f"background:rgba(255,193,7,{a:.2f});" + ("border-bottom:2px solid #d32f2f;" if mark[k] else "")
            out.append(f'<span style="{style}">{html.escape(m.group())}</span>'); last = m.end(); k += 1
        out.append(html.escape(text[last:]))
        col = "#d32f2f" if prob > .5 else "#2e7d32"
        return (f'<div style="font-family:sans-serif;max-width:640px;margin:12px;padding:12px;border:1px solid #ccc;border-radius:8px">'
                f'<b>{html.escape(title)}</b><div style="color:{col};font-weight:bold">P(misleading) = {prob:.2f}</div>'
                f'<p style="line-height:1.7">{"".join(out)}</p></div>')
