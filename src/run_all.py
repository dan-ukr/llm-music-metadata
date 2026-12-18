"""Run the pipeline in order (from the cache if present, otherwise against the live sources).

python src/run_all.py [--corpus] [--analysis] [--from STEP] [--only STEP]
  --corpus    rebuild the corpus (CORPUS.md, parts 2-6) before the experiment steps
  --analysis  run the paper analyses (src/analysis) after the experiment steps
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_STEPS = [
    ("enrich", ["src/corpus/enrich.py"]),
    ("review", ["src/corpus/review.py"]),
    ("tracks", ["src/corpus/tracks.py"]),
    ("dz_retry", ["src/corpus/dz_retry.py"]),
    ("deezer_manifest", ["src/corpus/deezer_manifest.py"]),
]
STEPS = [
    ("artists", ["src/experiments/artists.py"]),
    ("features", ["src/experiments/features.py"]),
    ("e1", ["src/experiments/e1.py"]),
    ("e2_inventory", ["src/experiments/e2.py", "inventory"]),
    ("evidence", ["src/experiments/evidence_fetch.py"]),
    ("gold_b", ["src/experiments/gold_b.py"]),
    ("e3", ["src/experiments/e3.py"]),
    ("e2_classify", ["src/experiments/e2.py", "classify"]),
    ("e2_dilution", ["src/experiments/e2.py", "dilution"]),
    ("e4_dev", ["src/experiments/e4.py", "dev"]),
    ("e4", ["src/experiments/e4.py", "run"]),
    ("s4", ["src/experiments/s4_arabic.py"]),
    ("goldb_audit", ["src/experiments/goldb_audit.py"]),
    ("e3_decompose", ["src/experiments/e3_decompose.py"]),
    ("e4_consistent", ["src/experiments/e4_consistent.py"]),
    ("e4c_retrieve", ["src/experiments/e4c.py", "retrieve"]),
    ("e4c_evidence", ["src/experiments/e4c.py", "evidence"]),
    ("e4c_dev", ["src/experiments/e4c.py", "dev"]),
    ("e4c_run", ["src/experiments/e4c.py", "run"]),
    ("e4c_score", ["src/experiments/e4c.py", "score"]),
    ("e4_diversity", ["src/experiments/e4_diversity.py"]),
    ("export_corpus", ["src/experiments/export_corpus.py"]),
]
ANALYSIS_STEPS = [
    ("analysis", ["src/analysis/run_analysis.py"]),
]


def main():
    args = sys.argv[1:]
    steps = (CORPUS_STEPS if "--corpus" in args else []) + STEPS + (ANALYSIS_STEPS if "--analysis" in args else [])
    names = [n for n, _ in steps]
    start = names.index(args[args.index("--from") + 1]) if "--from" in args else 0
    only = args[args.index("--only") + 1] if "--only" in args else None
    for name, cmd in steps[start:]:
        if only and name != only:
            continue
        t = time.time()
        print(f"== {name}", flush=True)
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if r.returncode:
            sys.exit(f"step {name} failed ({r.returncode})")
        print(f"   {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
