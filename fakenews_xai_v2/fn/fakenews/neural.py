"""Neural side, pure NumPy (no deep-learning framework needed):
  1. PPMI + SVD word embeddings learned from the corpus  -> semantic representations
  2. Window-3 convolution over the token sequence         -> local sequence/context modelling
  3. Additive attention pooling + logistic output         -> document score AND token-level attention
Manual back-propagation with Adam."""
from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds

class Vocab:
    def __init__(self, docs, max_size=8000, min_count=3):
        c = Counter(t for d in docs for t in d)
        self.itos = ["<pad>", "<unk>"] + [w for w, n in c.most_common(max_size) if n >= min_count]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
    def encode(self, toks, L):
        return np.array([self.stoi.get(t, 1) for t in toks[:L]] or [1])
    def __len__(self): return len(self.itos)

def ppmi_embeddings(docs, vocab, dim=48, window=4, scale=3.0):
    V, rows, cols, vals = len(vocab), [], [], []
    for d in docs:
        ids = [vocab.stoi.get(t, 1) for t in d]
        for i, a in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i: rows.append(a); cols.append(ids[j]); vals.append(1.0 / abs(i - j))
    M = coo_matrix((vals, (rows, cols)), shape=(V, V)).tocsr()
    rs = np.asarray(M.sum(1)).ravel(); cs = np.asarray(M.sum(0)).ravel() ** 0.75
    M = M.tocoo()
    pmi = np.log(M.data * cs.sum() / (rs[M.row] * cs[M.col] + 1e-12) + 1e-12)
    keep = pmi > 0
    P = coo_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=(V, V)).tocsr()
    U, S, _ = svds(P, k=dim, random_state=0)
    E = U * np.sqrt(S)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    E[0] = 0
    return E * scale

class AttnCNN:
    def __init__(self, emb, hidden=32, L=200, seed=0):
        r = np.random.default_rng(seed); d = emb.shape[1]
        self.E, self.L, self.d = emb, L, d
        self.p = {"W": r.normal(0, 1 / np.sqrt(3 * d), (3 * d, hidden)), "b": np.zeros(hidden),
                  "v": r.normal(0, .1, hidden), "w": r.normal(0, .1, hidden), "c": np.zeros(1)}

    def _fwd(self, ids):
        X = self.E[ids]; Z = np.zeros((1, self.d)); P = np.vstack([Z, X, Z])
        C = np.hstack([P[:-2], P[1:-1], P[2:]])
        H = np.tanh(C @ self.p["W"] + self.p["b"])
        s = H @ self.p["v"]; a = np.exp(s - s.max()); a /= a.sum()
        z = a @ H
        return C, H, a, z, float(z @ self.p["w"] + self.p["c"][0])

    def fit(self, seqs, y, epochs=6, lr=0.01, batch=16, l2=1e-4, seed=0, verbose=True):
        r = np.random.default_rng(seed); m = {k: np.zeros_like(v) for k, v in self.p.items()}
        s2 = {k: np.zeros_like(v) for k, v in self.p.items()}; t = 0
        for ep in range(epochs):
            order = r.permutation(len(seqs)); loss = 0
            for st in range(0, len(order), batch):
                g = {k: np.zeros_like(v) for k, v in self.p.items()}
                for i in order[st:st + batch]:
                    C, H, a, z, lg = self._fwd(seqs[i]); p = 1 / (1 + np.exp(-lg)); dl = p - y[i]
                    loss += -np.log((p if y[i] else 1 - p) + 1e-9)
                    g["w"] += dl * z; g["c"] += dl
                    dz = dl * self.p["w"]; dH = np.outer(a, dz); da = H @ dz
                    ds = a * (da - a @ da); g["v"] += ds @ H; dH += np.outer(ds, self.p["v"])
                    dpre = dH * (1 - H ** 2); g["W"] += C.T @ dpre; g["b"] += dpre.sum(0)
                t += 1
                for k in self.p:
                    gr = g[k] / batch + (l2 * self.p[k] if k == "W" else 0)
                    m[k] = .9 * m[k] + .1 * gr; s2[k] = .999 * s2[k] + .001 * gr ** 2
                    self.p[k] -= lr * (m[k] / (1 - .9 ** t)) / (np.sqrt(s2[k] / (1 - .999 ** t)) + 1e-8)
            if verbose: print(f"  [neural] epoch {ep + 1}/{epochs} loss={loss / len(seqs):.4f}")
        return self

    def predict_proba(self, seqs):
        return np.array([1 / (1 + np.exp(-self._fwd(s)[4])) for s in seqs])

    def attention(self, ids):
        return self._fwd(ids)[2]
