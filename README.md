# Cultural Knowledge Loss in Language-Based Music Representations

Code and data for the paper *Cultural Knowledge Loss in Language-Based Music Representations* (anonymous submission).

We follow five underrepresented music scenes (Amapiano, Neoperreo, Kyiv underground techno, Asian Underground, Mahraganat; 187 artists) through three language-based layers: open music metadata (MusicBrainz, Wikidata, Deezer), a multilingual genre vocabulary (Muzeeglot) and four LLMs that type each artist with genre and scene labels from (a) the name, (b) the name and MusicBrainz record, or (c) the name and passages retrieved from the web.

- **RQ1.** To what extent do open music metadata omit culturally specific categories or reduce them to broader ones, and can an existing multilingual genre vocabulary recover them?
- **RQ2.** How well do LLMs extract culturally specific musical knowledge, with and without documentary evidence, and does what they know depend on upstream documentation?

---

## Repository layout

| Path | Content | Paper |
|---|---|---|
| `corpus/` | **The annotated corpus**: scenes, the 278 candidate artists (187 admitted), the sources that admit them, the reference labels and the track list (see [`corpus/README.md`](corpus/README.md)) | §2, App. A |
| `corpus/human_check/` | Human check of the reference labels: sample, guidelines and the two annotators' answers | §2, App. A.2 |
| `seed_tracks.csv`, `seed_sources.xlsx`, `enrichment/goldA_manual_evidence.csv` | Manual inputs: candidate tracks read from scene sources, and press evidence found by web search | §2, App. A.1 |
| `enrich.py`, `review.py`, `tracks.py`, `dz_retry.py`, `deezer_manifest.py`, `describe.py` | Corpus construction: open metadata, two-source admission rule, track lists, identifiers ([`CORPUS.md`](CORPUS.md)) | §2 |
| `code/` | One script per step (below); `run_all.py` runs them in order | §3–5 |
| `data/` | Derived inputs: `artists.csv` (identifiers), `gold_b.csv` (reference labels), `tracks_per_artist.csv` | §2 |
| `results/` | Outputs of each step, one folder per step; CSVs carry `run_date` and `input_hash` | §5, App. C |
| `CORPUS.md` | How the corpus was built, with every rejected iteration and the judgment calls | App. A |

## Pipeline

| Step | Script | What it does | Paper |
|---|---|---|---|
| corpus | `enrich.py` → `review.py` → `tracks.py` → `dz_retry.py` → `deezer_manifest.py` | open metadata for the candidates, admission (≥ 2 independent sources), tracks (used only to confirm MusicBrainz identities), identifiers | §2 |
| artists, features | `code/artists.py`, `code/features.py` | artist table and open-metadata features; NaN = no record, 0 = empty record | §2 |
| coverage | `code/e1.py` | which sources hold any label for each artist | App. C.1 |
| open labels | `code/e2.py inventory · classify · dilution` | labels from MusicBrainz, Wikidata and Deezer; relevant / coarse / absent / colliding against the reference; dilution of broad labels in MusicBrainz | §3, §5 RQ1, App. B.5, C.1 |
| reference | `code/evidence_fetch.py`, `code/gold_b.py` | source pages, then reference labels from a panel of three LLMs (label kept if 2 models give it in 2 of 3 runs, with a cited page); Fleiss κ | §2, App. B.1–B.2 |
| panel audit | `code/goldb_audit.py` | why panel labels were not kept (naming variants vs distinct concepts) | App. A.2 |
| vocabulary | `code/e3.py`, `code/e3_decompose.py` | Muzeeglot mapping of open labels; where mapping stops (no label, OOV, no target, miss, hit) | §3, §5 RQ1, App. C.2 |
| LLMs (a), (b) | `code/e4.py dev · run`, `code/e4_consistent.py` | name only, and name + MusicBrainz record; kept labels (≥ 2 of 3 runs, at most 3), abstentions, any-of-3 accuracy, contradictions with MusicBrainz | §3–5 RQ2, App. C.3 |
| LLMs (c) | `code/e4c.py retrieve · evidence · dev · run · score` | web retrieval (2 searches, up to 6 passages, the reference's source pages excluded), condition (c), quote validity | §3–5 RQ2, App. C.3 |
| label overlap | `code/e4_diversity.py` | Jaccard overlap of label sets between artists of a scene, models vs reference, on Wikidata-linked labels | §3 Analyses |
| Arabic names | `code/s4_arabic.py` | Mahraganat artists re-matched by Arabic-script names (MusicBrainz identities 4 → 8) | App. A.1 |
| export | `code/export_corpus.py` | writes `corpus/` | – |

<!-- Analyses (upstream link, outcome homogenization, names-the-scene check, bootstrap intervals): scripts to be added. -->

## Models

All LLM calls go through OpenRouter, at temperature 0, with JSON output and three runs (seeds 1–3).

| Role | Models | Script |
|---|---|---|
| Tested LLMs, conditions (a)–(c) | `openai/gpt-5.4-mini`, `anthropic/claude-sonnet-5.5`, `google/gemini-3.8-flash`, `mistralai/mistral-large-4-0` | `code/e4.py`, `code/e4c.py` |
| Retriever, condition (c) | `deepseek/deepseek-v4.1-flash` with web search | `code/e4c.py` |
| Reference panel | `deepseek/deepseek-v4-pro`, `qwen/qwen4-max`, `x-ai/grok-4.7` | `code/gold_b.py` |

The prompts are in the scripts and in the paper (App. B.2). They were fixed on 20 development artists from scenes outside the study (`dev` stages; App. B.3).

---

## Reproducing

```bash
pip install -r requirements.txt               # Python 3.10
python code/run_all.py --corpus               # corpus construction, then every step
python code/run_all.py                        # every step after corpus construction
python code/run_all.py --from e4 / --only e4c_score
```

**What you need**

| | Needed for | Notes |
|---|---|---|
| Python 3.10 + `requirements.txt` | everything | |
| `OPENROUTER_API_KEY` and `LIVE_CALLS=1` | new LLM calls | Paid calls happen **only** when `LIVE_CALLS=1` is set; otherwise uncached calls are skipped and counted. Our run cost about $16 (reference panel), $10 (conditions a, b) and $15 (condition c) |
| `MB_CONTACT` | new MusicBrainz calls | MusicBrainz asks for a User-Agent with a contact (an e-mail or URL) and allows 1 request/s |
| Muzeeglot embeddings | vocabulary step | `github.com/deezer/muzeeglot`, commit `f29786a`: put `api/data/embeddings.csv` and `languages.csv` into `data/muzeeglot/`. They carry no published licence, so we do not redistribute them |

**How exact a re-run is.** Every script reads a local response cache first (`enrichment/cache.sqlite`) and writes every live response to it; seeds are fixed and LLM temperature is 0. With our cache, every step reproduces our outputs exactly, offline and at no cost. The cache is not distributed (about 380 MB, with third-party page text). Without it, the scripts query the live sources: MusicBrainz, Wikidata, Deezer and the web change over time, Deezer returns genre names in the client country's language (Italian for us), and LLM providers are not bit-deterministic even at temperature 0 (run-to-run Jaccard 0.80–0.94 for the reference panel). Expect the same conclusions, not identical numbers.

**Manual steps.** Two parts of corpus construction were done by hand and are recorded as data: candidate collection from scene sources (`seed_tracks.csv`, `seed_sources.xlsx`) and the web press search for admission evidence (`enrichment/goldA_manual_evidence.csv`).

---

## Data statement

- **Released:** code, scene definitions, the candidate and admitted artists with their identifiers and admitting sources, the track list, the reference labels with the URLs of the pages that support them, and the LLM outputs (`results/`).
- **Not released:** platform-derived popularity values and genre labels (Deezer fans and genres, track ranks), embeddings, audio, and web-page text. The files that hold platform values (`corpus.xlsx`, `corpus_tracks.csv`, `enrichment/enriched.xlsx`, `data/features.parquet`, the open-label tables of the RQ1 steps) are regenerated from the public APIs by `run_all.py --corpus`. The passages retrieved for condition (c) contain third-party contact details and are rebuilt by the `e4c_retrieve` and `e4c_evidence` steps.
- The corpus is a positive sample of artists discoverable online, and the reference labels record what documentation supports, not ground truth (paper, Limitations).

## Licence

Code: MIT (`LICENSE`).
