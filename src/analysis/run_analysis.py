"""Run all paper analyses in order (no LLM or network calls). Outputs go to results/analysis/.

Usage: python src/analysis/run_analysis.py
"""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
for script in ["analyses.py", "kappa_corpus.py", "outcome_homogenization.py",
               "evidence_names_scene_ci.py", "reference_ceiling.py", "robustness.py",
               "human_check_agreement.py"]:
    print(f"== {script}", flush=True)
    res = subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True)
    (OUT / f"{Path(script).stem}.txt").write_text(res.stdout + res.stderr, encoding="utf-8")
    if res.returncode:
        sys.exit(f"{script} failed:\n{res.stderr[-2000:]}")
    print(res.stdout[-1500:])
