"""Step 0.5: data/features.parquet, one row per artist (gold-A and excluded; filter on gold_a)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main():
    A = pd.read_csv(ROOT / "data" / "artists.csv")
    xl = ROOT / "data" / "interim" / "corpus.xlsx"
    G = pd.read_excel(xl, sheet_name="Artists_goldA")
    E = pd.read_excel(ROOT / "data" / "interim" / "enriched.xlsx", sheet_name="Artists")
    T = pd.read_csv(ROOT / "data" / "interim" / "corpus_tracks.csv")
    src = pd.concat([G.assign(gold_a=True), E.assign(gold_a=False)]).drop_duplicates(["case", "artist", "gold_a"])
    D = A.merge(src, left_on=["case", "name", "gold_a"], right_on=["case", "artist", "gold_a"], how="left",
                suffixes=("", "_src"))
    assert len(D) == len(A)

    has_mb = D.mbid.notna()
    has_wd = D.wikidata_qid.notna()
    has_dz = D.deezer_id.notna()
    f = pd.DataFrame(dict(
        artist_id=D.artist_id, name=D.name, case=D.case, gold_a=D.gold_a, id_status=D.id_status,
        has_mbid=has_mb, has_mb_candidate=D.mb_candidate.notna(), has_deezer=has_dz, has_wikidata=has_wd,
        has_itunes=D.itunes_id.notna(),
        n_mb_tags=D.mb_n_tags.where(has_mb), n_mb_genres=D.mb_n_genres.where(has_mb),
        n_mb_relations=D.mb_n_rels.where(has_mb), n_mb_aliases=D.mb_n_aliases.where(has_mb),
        n_wd_statements=D.wd_n_statements.where(has_wd), n_wiki_langs=D.wp_n_languages.where(has_wd),
        lb_n_similar=D.lb_n_similar.where(has_mb),
        deezer_fans=D.dz_fans.where(has_dz), lb_listeners=D.lb_users.where(has_mb), lb_listens=D.lb_listens.where(has_mb),
    ))
    fx = ROOT / "data" / "deezer_fixes.csv"
    if fx.exists():
        fixes = pd.read_csv(fx).set_index("artist_id").new_fans
        f.loc[f.artist_id.isin(fixes.index), "deezer_fans"] = f.artist_id.map(fixes)
    f["has_lb_similar"] = (f.lb_n_similar > 0).where(has_mb)
    f["popularity_missing"] = f.deezer_fans.isna()

    listed = T.groupby(["case", "artist"]).size().rename("n_tracks_listed")
    # duplicate recordings removed (deezer_tracks_manifest.duplicate_of); an iTunes preview matched to two rows counts once
    T = T[pd.read_csv(ROOT / "data" / "interim" / "deezer_tracks_manifest.csv").duplicate_of.isna().values]
    T = T.assign(itunes_preview=T.itunes_preview.where(T.itunes_id.isna() | ~T.itunes_id.duplicated()))
    tr = T.groupby(["case", "artist"]).agg(n_tracks=("track", "size"),
                                           n_itunes_previews=("itunes_preview", lambda s: (s == "Y").sum()),
                                           n_dz_previews=("dz_preview", lambda s: (s == "Y").sum())).reset_index()
    tr.merge(listed.reset_index(), on=["case", "artist"]).to_csv(ROOT / "data" / "tracks_per_artist.csv", index=False)
    f = f.merge(tr, left_on=["case", "name"], right_on=["case", "artist"], how="left").drop(columns="artist")
    for c in ("n_tracks", "n_itunes_previews", "n_dz_previews"):
        f[c] = f[c].where(f.gold_a).astype("Int64")
    f["audio_source"] = pd.NA

    for c, flag in [("n_mb_tags", "has_mbid"), ("n_wd_statements", "has_wikidata"), ("deezer_fans", "has_deezer")]:
        bad = f[f[flag] & f[c].isna()]
        if len(bad):
            print(f"WARN {c}: {len(bad)} artists have the record but no value:", bad.artist_id.tolist())
    f.to_parquet(ROOT / "data" / "features.parquet", index=False)
    g = f[f.gold_a]
    print(g.groupby("case")[["has_mbid", "has_mb_candidate", "has_deezer", "has_wikidata", "has_itunes"]].sum())


if __name__ == "__main__":
    main()
