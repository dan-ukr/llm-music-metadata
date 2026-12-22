# Cultural Knowledge Loss in Language-Based Music Representations

Code and data for the paper *Cultural Knowledge Loss in Language-Based Music Representations* (anonymous submission).

We follow five underrepresented music scenes (Amapiano, Neoperreo, Kyiv underground techno, Asian Underground, Mahraganat; 187 artists) through three language-based layers: open music metadata (MusicBrainz, Wikidata, Deezer), a multilingual genre vocabulary (Muzeeglot) and four LLMs that type each artist with genre and scene labels from (a) the name, (b) the name and MusicBrainz record, or (c) the name and passages retrieved from the web.

- **RQ1.** To what extent do open music metadata omit culturally specific categories or reduce them to broader ones, and can an existing multilingual genre vocabulary recover them?
- **RQ2.** How well do LLMs extract culturally specific musical knowledge, with and without documentary evidence, and does what they know depend on upstream documentation?

---

## Repository layout

```
llm-music-metadata/
├── README.md  CORPUS.md  LICENSE  requirements.txt
├── data/
│   ├── corpus/             the released corpus: scenes, artists, sources, reference labels, tracks
│   │   └── human_check/    human check of the reference labels (protocol, sample, answers)
│   ├── raw/                manual inputs: seed tracks, seed sources, press evidence found by hand
│   ├── interim/            corpus-construction outputs (admission evidence, Deezer matching, track manifest);
│   │                       the response cache and platform-derived files are regenerated here, not released
│   └── *.csv               derived inputs: artist identifiers, reference labels, tracks per artist
├── src/
│   ├── run_all.py          single entry point: runs every step in order
│   ├── corpus/             corpus construction (enrich → review → tracks → dz_retry → deezer_manifest)
│   ├── experiments/        one script per experiment step (E1–E4c, reference labels, audits, export)
│   └── analysis/           paper analyses on top of the step outputs
├── results/                outputs, one folder per step (E1–E4c, gold_b, S4; analysis/ is regenerated)
└── logs/corpus/            corpus-construction run logs, including rejected iterations
```


| Path | Content | Paper |
|---|---|---|
| `data/corpus/` | **The annotated corpus**: scenes, the 278 candidate artists (187 admitted), the sources that admit them, the reference labels and the track list (see [`data/corpus/README.md`](data/corpus/README.md)) | §2, App. A |
| `data/corpus/human_check/` | Human check of the reference labels: protocol, the sample of 50 artists and 123 labels (`sample.csv`), and the two annotators' answers (`annotations_labels.csv`, `annotations_membership.csv`) | §2, App. A.2 |
| `data/raw/` (`seed_tracks.csv`, `seed_sources.xlsx`, `goldA_manual_evidence.csv`) | Manual inputs: candidate tracks read from scene sources, and press evidence found by web search | §2, App. A.1 |
| `src/corpus/` (`enrich.py`, `review.py`, `tracks.py`, `dz_retry.py`, `deezer_manifest.py`, `describe.py`) | Corpus construction: open metadata, two-source admission rule, track lists, identifiers ([`CORPUS.md`](CORPUS.md)) | §2 |
| `src/experiments/` | One script per step (below); `src/run_all.py` runs them in order | §3–5 |
| `src/analysis/` | Paper analyses on top of the step outputs: upstream link, outcome homogenization, intervals ([Paper analyses](#paper-analyses)) | §3, §5, App. C |
| `data/` | Derived inputs: `artists.csv` (identifiers), `gold_b.csv` (reference labels), `tracks_per_artist.csv` | §2 |
| `results/` | Outputs of each step, one folder per step; CSVs carry `run_date` and `input_hash` | §5, App. C |
| `CORPUS.md` | How the corpus was built, with every rejected iteration and the judgment calls | App. A |

## Pipeline

| Step | Script | What it does | Paper |
|---|---|---|---|
| corpus | `src/corpus/`: `enrich.py` → `review.py` → `tracks.py` → `dz_retry.py` → `deezer_manifest.py` | open metadata for the candidates, admission (≥ 2 independent sources), tracks (used only to confirm MusicBrainz identities), identifiers | §2 |
| artists, features | `src/experiments/artists.py`, `src/experiments/features.py` | artist table and open-metadata features; NaN = no record, 0 = empty record | §2 |
| coverage | `src/experiments/e1.py` | which sources hold any label for each artist | App. C.1 |
| open labels | `src/experiments/e2.py inventory · classify · dilution` | labels from MusicBrainz, Wikidata and Deezer; relevant / coarse / absent / colliding against the reference; dilution of broad labels in MusicBrainz | §3, §5 RQ1, App. B.5, C.1 |
| reference | `src/experiments/evidence_fetch.py`, `src/experiments/gold_b.py` | source pages, then reference labels from a panel of three LLMs (label kept if 2 models give it in 2 of 3 runs, with a cited page); Fleiss κ | §2, App. B.1–B.2 |
| panel audit | `src/experiments/goldb_audit.py` | why panel labels were not kept (naming variants vs distinct concepts) | App. A.2 |
| vocabulary | `src/experiments/e3.py`, `src/experiments/e3_decompose.py` | Muzeeglot mapping of open labels; where mapping stops (no label, OOV, no target, miss, hit) | §3, §5 RQ1, App. C.2 |
| LLMs (a), (b) | `src/experiments/e4.py dev · run`, `src/experiments/e4_consistent.py` | name only, and name + MusicBrainz record; kept labels (≥ 2 of 3 runs, at most 3), abstentions, any-of-3 accuracy, contradictions with MusicBrainz | §3–5 RQ2, App. C.3 |
| LLMs (c) | `src/experiments/e4c.py retrieve · evidence · dev · run · score` | web retrieval (2 searches, up to 6 passages, the reference's source pages excluded), condition (c), quote validity | §3–5 RQ2, App. C.3 |
| label overlap | `src/experiments/e4_diversity.py` | Jaccard overlap of label sets between artists of a scene, models vs reference, on Wikidata-linked labels | §3 Analyses |
| Arabic names | `src/experiments/s4_arabic.py` | Mahraganat artists re-matched by Arabic-script names (MusicBrainz identities 4 → 8) | App. A.1 |
| export | `src/experiments/export_corpus.py` | writes `data/corpus/` | – |

## Paper analyses

`src/analysis/` re-scores the outputs above to produce the remaining numbers of the paper. No LLM or network calls. These scripts read the regenerated, unreleased inputs (`data/features.parquet`, `results/E2/labels.csv`, `results/E4c/evidence.csv`, `results/E4c/retrieved.csv`), so run `python src/run_all.py --corpus` first, then:

```bash
python src/run_all.py --analysis --only analysis   # runs everything below; outputs and logs in results/analysis/
```

| Script | What it computes | Paper |
|---|---|---|
| `analyses.py` | Builds `per_artist_model_mode.csv` (one row per artist × model × condition) and the tables: scene named by layer (T1), abstention and broad-only answers (T2), upstream link: logistic regression of a correct answer on a correct open label, with scene and model effects, with and without log Deezer fans (T3), popularity and its Spearman correlation with documentation (T4), label overlap between models for the same artist (T5) | §3 Analyses, §5, App. C.3 |
| `kappa_corpus.py` | Fleiss κ of the reference panel on corpus artists only (0.52) and on all candidates (0.53) | §2, App. B.1 |
| `outcome_homogenization.py` | Share of artists all four models fail ÷ share expected if they failed independently, pooled and within scenes, per condition; 95% intervals from 1,000 bootstrap resamples of artists | §3 Analyses, §5, Table 13 |
| `evidence_names_scene_ci.py` | Accuracy with web evidence when the retrieved passages name the scene vs not (.88 vs .33), overall and per scene, with bootstrap intervals | §5, App. C.3 |
| `reference_ceiling.py` | Artists with at least one specific reference label, per scene (Kyiv: 8 of 13) | §5 |
| `robustness.py` | Robustness checks: results without the 6 artists that have only broad reference labels; artists all four models miss from memory that are still missed with evidence (28 of 42); number of specific reference labels as an extra regression control; macro averages across scenes; open metadata by MusicBrainz identity status; why 14 labelled artists are not in the LLM results | §5, App. C.3 (Robustness) |
| `human_check_agreement.py` | Human check of the reference labels: share judged supported by each annotator, agreement, Cohen's κ and Gwet's AC1, for labels and scene membership. Reads only `data/corpus/human_check/`, so it runs without the unreleased inputs | §2, App. A.2 |

Label overlap between artists of a scene (models vs reference) is computed by `src/experiments/e4_diversity.py` (above).
Intervals: shares and ratios use 1,000 bootstrap resamples of artists, keeping each artist's four model answers together; odds ratios use standard errors clustered by artist.
`results/analysis/` holds Deezer-derived values (log fans) and is therefore not released; `src/run_all.py --analysis` regenerates it.


## Models

All LLM calls go through OpenRouter, at temperature 0, with JSON output and three runs (seeds 1–3).

| Role | Models | Script |
|---|---|---|
| Tested LLMs, conditions (a)–(c) | `openai/gpt-5.4-mini`, `anthropic/claude-sonnet-5.5`, `google/gemini-3.8-flash`, `mistralai/mistral-large-4-0` | `src/experiments/e4.py`, `src/experiments/e4c.py` |
| Retriever, condition (c) | `deepseek/deepseek-v4.1-flash` with web search | `src/experiments/e4c.py` |
| Reference panel | `deepseek/deepseek-v4-pro`, `qwen/qwen4-max`, `x-ai/grok-4.7` | `src/experiments/gold_b.py` |

The prompts are in the scripts and in the paper (App. B.2). They were fixed on 20 development artists from scenes outside the study (`dev` stages; App. B.3).

---

## Reproducing

```bash
pip install -r requirements.txt               # Python 3.10
python src/run_all.py --corpus --analysis    # everything: corpus construction, every step, paper analyses
python src/run_all.py                        # every step after corpus construction
python src/run_all.py --from e4              # resume from a step
python src/run_all.py --only e4c_score       # one step
```

**What you need**

| | Needed for | Notes |
|---|---|---|
| Python 3.10 + `requirements.txt` | everything | |
| `OPENROUTER_API_KEY` and `LIVE_CALLS=1` | new LLM calls | Paid calls happen **only** when `LIVE_CALLS=1` is set; otherwise uncached calls are skipped and counted. Our run cost about $16 (reference panel), $10 (conditions a, b) and $15 (condition c) |
| `MB_CONTACT` | new MusicBrainz calls | MusicBrainz asks for a User-Agent with a contact (an e-mail or URL) and allows 1 request/s |
| Muzeeglot embeddings | vocabulary step | `github.com/deezer/muzeeglot`, commit `f29786a`: put `api/data/embeddings.csv` and `languages.csv` into `data/muzeeglot/`. They carry no published licence, so we do not redistribute them |

**How exact a re-run is.** Every script reads a local response cache first (`data/interim/cache.sqlite`) and writes every live response to it; seeds are fixed and LLM temperature is 0. With our cache, every step reproduces our outputs exactly, offline and at no cost. The cache is not distributed (about 380 MB, with third-party page text). Without it, the scripts query the live sources: MusicBrainz, Wikidata, Deezer and the web change over time, Deezer returns genre names in the client country's language (Italian for us), and LLM providers are not bit-deterministic even at temperature 0 (run-to-run Jaccard 0.80–0.94 for the reference panel). Expect the same conclusions, not identical numbers.

**Manual steps.** Two parts of corpus construction were done by hand and are recorded as data: candidate collection from scene sources (`data/raw/seed_tracks.csv`, `data/raw/seed_sources.xlsx`) and the web press search for admission evidence (`data/raw/goldA_manual_evidence.csv`).

---

## Data statement

- **Released:** code, scene definitions, the candidate and admitted artists with their identifiers and admitting sources, the track list, the reference labels with the URLs of the pages that support them, and the LLM outputs (`results/`).
- **Not released:** platform-derived popularity values and genre labels (Deezer fans and genres, track ranks), embeddings, audio, and web-page text. The files that hold platform values (`data/interim/corpus.xlsx`, `data/interim/corpus_tracks.csv`, `data/interim/enriched.xlsx`, `data/features.parquet`, the open-label tables of the RQ1 steps) are regenerated from the public APIs by `src/run_all.py --corpus`. The passages retrieved for condition (c) contain third-party contact details and are rebuilt by the `e4c_retrieve` and `e4c_evidence` steps.
- The corpus is a positive sample of artists discoverable online, and the reference labels record what documentation supports, not ground truth (paper, Limitations).

## Licence

Code: MIT (`LICENSE`).
