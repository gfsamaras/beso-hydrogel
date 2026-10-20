#!/usr/bin/env python3
"""
run_mock_demo.py  --  run the full BESO loop on the synthetic case with a toy solver
==================================================================================

    python examples/make_synthetic_case.py examples/synthetic_case
    python examples/run_mock_demo.py examples/synthetic_case [--vf 0.10]

No LS-DYNA needed: the solver is replaced by tests/mock_physics.py (columns of
springs in series/parallel under a prescribed displacement).  The run shows the
volume schedule, the admission-ratio stabilisation, the convergence test and the
output files (history.csv, opt_eids<k>.txt, final/best/consensus_hydrogel_eids.txt).
The mock physics is NOT a bone model; the resulting pattern means nothing biomechanically.
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "beso"))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

import BESO_hydrogel as B          # noqa: E402
from mock_physics import MockSolver  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--vf", default="0.10")
    ap.add_argument("--out", default=None, help="run folder (default: <case>_mockrun)")
    a = ap.parse_args()
    run = a.out or a.case.rstrip("/") + "_mockrun"
    if os.path.exists(run):
        shutil.rmtree(run)
    shutil.copytree(a.case, run)
    open(os.path.join(run, "submit.sh"), "w").write("#!/bin/bash\n# not used by the mock run\n")
    ms = MockSolver(run)
    B.main(["--workdir", run, "--vf", a.vf, "--ert", "0.05", "--max-iter", "150", "--fresh"],
           fea_hooks=ms.hooks())
    print(f"\nresults in {run}/ -- visualise with:  python beso/beso_visualize.py {run} --no-vtu")
