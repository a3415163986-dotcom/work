"""QNLI: compare nested labeling budgets on the same validation split."""
from pathlib import Path
import os, re, json
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

root = Path(__file__).resolve().parent
output = root / "efficiency"
output.mkdir(exist_ok=True)
seeds = [42, 43, 44]
train = pd.read_parquet(root / "data/qtrain")
valid = pd.read_parquet(root / "data/qvalidation")
print(f"QNLI   train={len(train)}   validation={len(valid)}   seeds={seeds}")
print("Nested stratified subsets | TF-IDF + LR vs. TF-IDF + overlap + LR")

def tokens(text):
    return set(re.findall(r"\w+", text.lower())) - ENGLISH_STOP_WORDS

def overlap(df):
    rows = []
    for q, sentence in zip(df.question, df.sentence):
        a, b = tokens(q), tokens(sentence)
        common = len(a & b)
        rows.append([common / max(len(s), 1) for s in (a, b, a | b)])
    return np.array(rows)

def pairs(df):
    return df.question + " [SEP] " + df.sentence

features, test_features = overlap(train), overlap(valid)
records, predictions = [], []
print("Share    N     Seed    Vocab   Base-F1   Adapt-F1   Adapt-Acc")
for seed in seeds:
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(train.label == c)) for c in (0, 1)]
    for share in (10, 30, 100):
        if share == 100 and seed != seeds[0]:
            continue  # the full set and solver are identical
        ids = np.sort(np.concatenate([g[:round(len(g)*share/100)] for g in groups]))
        subset = train.iloc[ids]
        np.savetxt(output / f"ids_{share}_{seed}.txt", ids, fmt="%d")
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                     max_features=60000, sublinear_tf=True)
        X = vectorizer.fit_transform(pairs(subset))
        T = vectorizer.transform(pairs(valid))
        row = dict(share=share, n=len(ids), seed=seed, vocab=X.shape[1])
        for name, x, t in [("base", X, T), ("adapt", hstack([X, features[ids]]),
                                             hstack([T, test_features]))]:
            model = LogisticRegression(alpha=0.25, class_weight="balanced",
                                       random_state=42, max_iter=500)
            model.fit(x, subset.label)
            prob = model.predict_proba(t)
            pred = prob.argmax(axis=1)
            row[name+"_acc"] = accuracy_score(valid.label, pred)
            row[name+"_f1"] = f1_score(valid.label, pred, average="macro")
            row[name+"_cm"] = confusion_matrix(valid.label, pred).tolist()
            predictions.append(pd.DataFrame(dict(share=share, seed=seed, model=name,
                id=valid.index, gold=valid.label, prediction=pred, p0=prob[:,0], p1=prob[:,1])))
        records.append(row)
        print(f"{share:3}%  {len(ids):6}   {seed:3}   {X.shape[1]:6}    {row['base_f1']:.4f}     "
              f"{row['adapt_f1']:.4f}      {row['adapt_acc']:.4f}", flush=True)
df = pd.DataFrame(records)
df.to_json(output / "metrics.json", orient="records", indent=2, double_precision=14)
pd.concat(predictions).to_csv(output / "predictions.csv", index=False, float_format="%.9f")
cols = ["base_acc", "base_f1", "adapt_acc", "adapt_f1"]
summary = df.groupby("share")[cols].agg(["mean","std"])
summary.to_csv(output / "summary.csv")
print("Macro-F1 means | 10%, 30%, 100%")
for k in ("base_f1","adapt_f1"):
    print(f"{k:10}", "   ".join(f"{v:.4f}" for v in summary[k]["mean"]))
previous = json.loads((root / "results/metrics.json").read_text())
full = next(row for row in records if row['share'] == 100)
assert all(np.isclose(full[k+"_f1"], previous[n]["scores"][3])
           for k,n in [("base","QNLI-TFIDF"),("adapt","QNLI-adapted")])
print("Full data matches original QNLI scores. Results saved in efficiency/")

