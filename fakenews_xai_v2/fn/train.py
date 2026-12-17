"""Train on the real LIAR dataset (official splits) and save the model for the UI.
   python train.py            -> uses data/liar_*.csv
   python train.py a.csv b.csv c.csv   -> custom train/valid/test CSVs (title,text,label)"""
import sys, json, pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.sparse import hstack, csr_matrix
from fakenews import HybridDetector
from fakenews.data import load_csv

paths = sys.argv[1:4] if len(sys.argv) >= 4 else [f"data/liar_{s}.csv" for s in ("train", "valid", "test")]
tr, va, te = [load_csv(p) for p in paths]
print(f"train/valid/test = {len(tr)}/{len(va)}/{len(te)}")
det = HybridDetector(epochs=8).fit(tr, va)

def m(p): return dict(acc=round(accuracy_score(te.label, p > .5), 3), f1=round(f1_score(te.label, p > .5), 3), auc=round(roc_auc_score(te.label, p), 3))
Btr, Bte = det._blocks(tr), det._blocks(te)
def lr(keys, sp=()):
    f = lambda B: hstack([B[k] if k in sp else csr_matrix(B[k]) for k in keys]).tocsr()
    return LogisticRegression(C=2, max_iter=2000).fit(f(Btr), tr.label.values).predict_proba(f(Bte))[:, 1]
ps, pn = det.components(te)
res = {"majority baseline acc": round(max(te.label.mean(), 1 - te.label.mean()), 3), "TF-IDF only": m(lr(["tfidf"], ["tfidf"])),
       "Linguistic features only": m(lr(["ling"])), "Neural attention-CNN only": m(pn),
       "Statistical (tfidf+ling+discovered)": m(ps), "HYBRID (fused)": m(det.predict_proba(te)), "fusion_weight_stat": float(det.w)}
det0 = HybridDetector(use_discovered=False, epochs=8).fit(tr, va, verbose=False); res["Hybrid w/o discovery"] = m(det0.predict_proba(te))
json.dump(res, open("outputs/metrics.json", "w"), indent=2); print(json.dumps(res, indent=2))
pat = pd.DataFrame(det.patterns); pat.to_csv("outputs/discovered_patterns.csv", index=False); print(pat.head(25).to_string(index=False))
pickle.dump(det, open("outputs/model.pkl", "wb")); print("saved outputs/model.pkl")
