"""Accuracy with web evidence (condition c) by whether the retrieved passages name the scene (paper: .88 vs .33),
overall and per scene, with 95% intervals from 1,000 bootstrap resamples of artists. Paper: Section 5, App. C.3.

Usage: python src/analysis/evidence_names_scene_ci.py [per_artist_model_mode.csv]   (run analyses.py first)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "analysis" / "per_artist_model_mode.csv"
d = pd.read_csv(PER); c = d[d['mode'] == 'c'].copy()
c['y'] = c.any_k_relevant.astype(float); c['e'] = c.evidence_names_scene.astype(bool)
g = {a: x for a, x in c.groupby('artist_id')}; arts = list(g); rng = np.random.default_rng(13); B = []
for _ in range(1000):
    s = pd.concat([g[a] for a in rng.choice(arts, len(arts))]); B.append((s[s.e].y.mean(), s[~s.e].y.mean()))
B = np.array(B)
print(f"named {c[c.e].y.mean():.2f} {np.percentile(B[:,0],[2.5,97.5]).round(2)} | not named {c[~c.e].y.mean():.2f} {np.percentile(B[:,1],[2.5,97.5]).round(2)} | diff {np.percentile(B[:,0]-B[:,1],[2.5,97.5]).round(2)}")
print(c.groupby(['scene','e']).y.mean().unstack().round(2))
