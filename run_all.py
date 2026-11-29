"""
run_all.py -- Reproduce every number, table and figure of the paper.

    python run_all.py            # full experiments (about 3 minutes)
    python run_all.py --quick    # smaller benchmark sizes

By default the outputs overwrite paper/generated and paper/figures.  To write
them elsewhere (for example to compare with the published versions), set
    RSM_OUT=/some/dir RSM_FIG=/some/dir python run_all.py
Then compile the paper with:  cd paper && latexmk -pdf main.tex
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
quick = ["--quick"] if "--quick" in sys.argv else []
steps = [
    [sys.executable, "-m", "pytest", "-q", "tests"],
    [sys.executable, "examples/run_examples.py"],
    [sys.executable, "experiments/compare_scipy.py"],
    [sys.executable, "experiments/ml_applications.py"],
    [sys.executable, "experiments/plot_geometry.py"],
    [sys.executable, "experiments/certificate_study.py"],
    [sys.executable, "experiments/benchmark.py", *quick],
    [sys.executable, "experiments/make_figures.py"],
    [sys.executable, "experiments/make_paper_tables.py"],
]
for cmd in steps:
    print(">>", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)
print("done")
