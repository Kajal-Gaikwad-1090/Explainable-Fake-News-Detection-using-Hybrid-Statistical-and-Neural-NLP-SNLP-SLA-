# Explainable Fake News Detection - Hybrid Statistical + Neural NLP (SDG 16)

## Run (Windows / Mac / Linux)
    pip install -r requirements.txt
    python app.py          # opens http://localhost:8000
(`run.bat` does both on Windows.) A trained model is already in `outputs/`. To retrain: `python train.py`.

## Real data
`data/liar_{train,valid,test}.csv` = LIAR benchmark (Wang, ACL 2017), 12,836 PolitiFact statements.
Pants-fire / false / barely-true -> 1 (misleading); half-true / mostly-true / true -> 0.
Own data: `python train.py train.csv valid.csv test.csv` (columns title,text,label).

## Results (LIAR test set, 1,283 statements; see outputs/metrics.json)
Majority baseline 0.567 | TF-IDF 0.627 | Linguistic features 0.574 | Neural 0.607 | Statistical+discovered 0.64 | Hybrid ~0.63 accuracy.
Text-only LIAR results of 60-65% are typical in the literature.

## Structure
fakenews/features.py (linguistic cues), neural.py (PPMI-SVD embeddings + conv + attention, NumPy),
discovery.py (novel pattern discovery: log-odds x neural attention, proper nouns filtered, clustered),
pipeline.py (hybrid model + explanations), app.py + ui.html (web UI).

## Limitations
Style is a proxy for misleading content, not a fact-check. LIAR statements are short, so headline features go unused.
Discovery yields few, modest patterns on LIAR and some are topical; it did not clearly improve accuracy.
