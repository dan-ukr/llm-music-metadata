"""Artists per scene with at least one specific (non-broad) reference label, among the LLM-set artists.
Artists without one can never be scored correct (paper, Section 5: 5 of 13 Kyiv artists).

Usage: python src/analysis/reference_ceiling.py [repo_dir] [per_artist_model_mode.csv]   (run analyses.py first)
"""
import sys, re, pandas as pd
from pathlib import Path
root = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2])
per = sys.argv[2] if len(sys.argv) > 2 else f"{root}/results/analysis/per_artist_model_mode.csv"
BROAD = ("electronic, electronic dance music, electronica, dance, dance pop, house, deep house, tech house, techno, minimal techno, acid techno, "
 "industrial techno, hard techno, trance, ambient, experimental, idm, breakbeat, drum and bass, dubstep, bass, dub, trip hop, downtempo, hip hop, "
 "rap, trap, latin trap, pop, world, african, arabic, arabic pop, latin, latin pop, reggaeton, urban, r&b, contemporary r&b, soul, funk, jazz, rock, "
 "indie, alternative, folk, club, afrobeats, afro house, kwaito, shaabi, chaabi, bhangra, asian, indian, bollywood").split(', ')
n = lambda x: ' '.join(re.sub(r'[-_/]', ' ', str(x).lower()).split())
g = pd.read_csv(f'{root}/data/gold_b.csv'); g['specific'] = ~g.label.map(n).isin({n(b) for b in BROAD})
d = pd.read_csv(per); scene = d.drop_duplicates('artist_id').set_index('artist_id').scene
s = g.groupby('artist_id').specific.any(); s = s[s.index.isin(scene.index)]
print(s.groupby(scene.loc[s.index]).agg(['sum', 'size', 'mean']).round(2))
