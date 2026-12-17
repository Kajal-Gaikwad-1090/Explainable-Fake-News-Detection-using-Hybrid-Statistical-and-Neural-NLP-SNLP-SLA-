"""NOVELTY: linguistic-pattern discovery that fuses statistical and contextual evidence.

For every candidate n-gram (1-3 words) we compute
  * statistical score : log-odds ratio with informative Dirichlet prior (z-score), fake vs reliable
  * contextual score  : mean RELATIVE attention the neural sequence model pays to it inside fake articles
                        (attention x length; 1.0 = average token)
Patterns need BOTH signals. We then (a) flag those absent from the seed lexicons as 'novel',
(b) cluster them by semantic embedding into pattern families."""
from collections import Counter, defaultdict
import numpy as np
from sklearn.cluster import KMeans
from . import lexicons as L

def ngrams(toks, nmax=3):
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            yield " ".join(toks[i:i + n])

def _rankpct(x):
    return np.argsort(np.argsort(x)) / max(len(x) - 1, 1)

def discover(docs, y, attn_fn, vocab, emb, min_df=6, z_min=2.3, ctx_min=1.2, top_k=40, n_clusters=6, exclude=frozenset()):
    y = np.asarray(y); nf, nr = int(y.sum()), int((1 - y).sum())
    df_f, df_r = Counter(), Counter()
    for d, lab in zip(docs, y):
        (df_f if lab else df_r).update(set(ngrams(d)))
    cands = [g for g in df_f if df_f[g] + df_r[g] >= min_df and not all(t in L.STOP or t == "<num>" for t in g.split())
             and not any(t in exclude for t in g.split())]
    # statistical: informative-Dirichlet log-odds z-score
    z = {}
    for g in cands:
        a = 0.5 + 0.1 * (df_f[g] + df_r[g]); yf, yr = df_f[g] + a, df_r[g] + a
        delta = np.log(yf / (nf - yf + 1e-9 + a)) - np.log(yr / (nr - yr + 1e-9 + a))
        z[g] = delta / np.sqrt(1 / yf + 1 / yr)
    # contextual: relative attention inside fake documents
    cs = set(g for g in cands if z[g] > 0); att = defaultdict(list)
    for d, lab in zip(docs, y):
        if not lab: continue
        ids = vocab.encode(d, 10 ** 6)[:200]; a = attn_fn(ids) * len(ids); toks = d[:len(ids)]
        for n in (1, 2, 3):
            for i in range(len(toks) - n + 1):
                g = " ".join(toks[i:i + n])
                if g in cs: att[g].append(a[i:i + n].mean())
    rows = [(g, z[g], float(np.mean(att[g])), df_f[g], df_r[g]) for g in cs if len(att[g]) >= 3]
    rows = [r for r in rows if r[1] >= z_min and r[2] >= ctx_min]
    if not rows: return []
    score = (_rankpct([r[1] for r in rows]) + _rankpct([r[2] for r in rows])) / 2
    out, chosen = [], []
    for i in np.argsort(-score):
        g = rows[i][0]; pg = f" {g} "
        if any(pg in f" {c} " or f" {c} " in pg for c in chosen): continue   # drop redundant sub/super-grams
        chosen.append(g)
        out.append(dict(pattern=g, z_stat=round(rows[i][1], 2), ctx_attention=round(rows[i][2], 2),
                        fake_docs=rows[i][3], real_docs=rows[i][4], score=round(float(score[i]), 3),
                        novel=not any(t in L.SEED_ALL for t in g.split())))
        if len(out) >= top_k: break
    # semantic families
    vecs = np.array([np.mean([emb[vocab.stoi.get(t, 1)] for t in o["pattern"].split()], 0) for o in out])
    k = max(1, min(n_clusters, len(out) // 4))
    lab = KMeans(k, n_init=5, random_state=0).fit_predict(vecs) if k > 1 else np.zeros(len(out), int)
    for o, c in zip(out, lab): o["family"] = int(c)
    return out

def count_hits(toks, patterns):
    pats = {tuple(p.split()) for p in patterns}; ns = {len(p) for p in pats}; hits = []
    for n in ns:
        for i in range(len(toks) - n + 1):
            if tuple(toks[i:i + n]) in pats: hits.append((i, n))
    return hits
