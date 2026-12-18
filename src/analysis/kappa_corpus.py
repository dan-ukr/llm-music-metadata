"""Fleiss kappa of the reference panel on corpus artists only (paper: 0.52), with pairwise Cohen kappas.

Usage: python src/analysis/kappa_corpus.py [repo_dir]
"""
import json, sys, itertools
import numpy as np, pandas as pd
from pathlib import Path
ROOT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2])
PANEL = ["deepseek/deepseek-v4-pro", "qwen/qwen4-max", "x-ai/grok-4.7"]
def fleiss(m):
    m = np.asarray(m, float); n, r = m.shape
    p1 = m.sum()/(n*r); pe = p1**2+(1-p1)**2; yes = m.sum(1)
    pi = (yes*(yes-1)+(r-yes)*(r-yes-1))/(r*(r-1)); return (pi.mean()-pe)/(1-pe)
def cohen(a,b):
    a,b=np.asarray(a),np.asarray(b); po=(a==b).mean(); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return (po-pe)/(1-pe)
LM = pd.read_csv(f"{ROOT}/results/gold_b/label_map.csv")
unit = {r.label: (r.qid if isinstance(r.qid, str) and r.qid else "str:"+str(r.norm)) for r in LM.itertuples()}
recs = []
for line in open(f"{ROOT}/results/gold_b/raw_outputs.jsonl", encoding="utf-8"):
    d = json.loads(line); p = d.get("parsed")
    if not isinstance(p, dict): continue
    for lab in p.get("labels", []):
        if isinstance(lab, dict) and str(lab.get("label","")).strip():
            l = str(lab["label"]).strip(); recs.append((d["artist_id"], d["model"], d["run"], unit.get(l, "str:"+l.lower())))
R = pd.DataFrame(recs, columns=["artist_id","model","run","unit"])
cnt = R.drop_duplicates().groupby(["artist_id","model","unit"]).run.nunique()
kept = set(cnt[cnt>=2].index)
A = pd.read_csv(f"{ROOT}/data/artists.csv")
allids = sorted(A.artist_id); corpus = set(A[A.gold_a].artist_id)
def items(ids):
    out=[]
    for aid in ids:
        for u in sorted(set(R[R.artist_id==aid].unit)):
            out.append([int((aid,m,u) in kept) for m in PANEL])
    return np.array(out)
for name, ids in [("all candidates", allids), ("corpus only", sorted(corpus)), ("excluded candidates", sorted(set(allids)-corpus))]:
    M = items(ids)
    print(f"{name:20s} items={len(M):4d} fleiss={fleiss(M):.3f} " + " ".join(f"{a.split('/')[1][:8]}-{b.split('/')[1][:8]}={cohen(M[:,i],M[:,j]):.2f}" for (i,a),(j,b) in itertools.combinations(enumerate(PANEL),2)))
# percent agreement on kept labels: share of label units kept by >=2 models among units kept by >=1
for name, ids in [("corpus only", sorted(corpus))]:
    M = items(ids); any1 = M.sum(1)>=1
    print(name, "units kept by >=1 model:", any1.sum(), " by all 3: %.2f" % (M[any1].sum(1)==3).mean(), " by >=2: %.2f" % (M[any1].sum(1)>=2).mean())
