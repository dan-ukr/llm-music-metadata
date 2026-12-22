"""Outcome homogenization (Bommasani et al., 2022): share of artists all four models fail, divided by the share
expected if they failed independently (product of their failure rates), pooled and within scenes, per condition.
95% intervals: 1,000 bootstrap resamples of artists (each artist keeps its four answers). Paper: Section 5, Table 13.

Usage: python src/analysis/outcome_homogenization.py [per_artist_model_mode.csv]   (run analyses.py first)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "analysis" / "per_artist_model_mode.csv"
d = pd.read_csv(PER)
scene = d.drop_duplicates("artist_id").set_index("artist_id").scene
rng = np.random.default_rng(0)
for mode in ["a", "b", "c"]:
    f = 1 - d[d["mode"] == mode].pivot_table(index="artist_id", columns="model",
                                             values="any_k_relevant", aggfunc="first").astype(float)
    obs = (f.sum(axis=1) == 4).mean()
    exp = np.prod(f.mean().values)
    s = scene.loc[f.index]
    exp_w = sum(np.prod(f[s == k].mean().values) * (s == k).sum() for k in s.unique()) / len(f)
    def wexp(b, sb):
        return sum(np.prod(b[sb == k].mean().values) * (sb == k).sum() for k in np.unique(sb)) / len(b)
    boot, bootw = [], []
    for _ in range(1000):
        i = rng.integers(0, len(f), len(f)); b = f.iloc[i]; sb = s.iloc[i].values
        o = (b.sum(axis=1) == 4).mean()
        boot.append(o / np.prod(b.mean().values)); bootw.append(o / wexp(b, sb))
    lo, hi = np.percentile(boot, [2.5, 97.5]); lw, hw = np.percentile(bootw, [2.5, 97.5])
    print(f"({mode}) all fail {obs:.2f} | independent {exp:.3f} -> ratio {obs/exp:.1f} [{lo:.1f}, {hi:.1f}] | within scenes {obs/exp_w:.1f} [{lw:.1f}, {hw:.1f}]")
