#!/usr/bin/env python3
"""
beso_consensus.py  --  consensus pattern of a BESO run (also while it is still running or after it was stopped)
===============================================================================================================

    python beso_consensus.py <run folder> [--last 20] [--out consensus_hydrogel_eids.txt]

Takes the patterns opt_eids<k>.txt of the last N iterations AT THE TARGET VOLUME (read from
history.csv / history_multi.csv) and keeps the elements that were augmented most often, filled to
exactly the target volume.  This removes the iteration-to-iteration reshuffling at the end of a run
(e.g. caused by noise in the evaluated stiffness).  Works for single-angle folders and for the
multi-angle root folder (the mesh is read from its first angle folder).

Prints how stable the window was: overlap (Dice) of the consensus with each iteration, and the share
of design elements that changed state at least once.
"""
import argparse, csv, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beso_kfile as kf
import beso_core as core


def model_folder(run):
    if os.path.exists(os.path.join(run, "F_Mesh_mat_mapped.k")):
        return run
    subs = sorted(d for d in glob.glob(os.path.join(run, "*")) if os.path.exists(os.path.join(d, "F_Mesh_mat_mapped.k")))
    if not subs:
        raise FileNotFoundError(f"no F_Mesh_mat_mapped.k in {run} or its sub-folders")
    return subs[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--last", type=int, default=20, help="number of iterations at the target volume (default 20)")
    p.add_argument("--out", default="consensus_hydrogel_eids.txt", help="written into the run folder")
    p.add_argument("--model", default=None, help="folder with F_Mesh_mat_mapped.k and element_ids.txt "
                   "(default: the run folder, or the first angle folder of a multi-angle root)")
    p.add_argument("--tol", type=float, default=5e-4, help="tolerance on the volume fraction to count as 'at target'")
    a = p.parse_args(argv)
    run = os.path.normpath(a.run)
    hp = os.path.join(run, "history.csv") if os.path.exists(os.path.join(run, "history.csv")) \
        else os.path.join(run, "history_multi.csv")
    rows = list(csv.DictReader(open(hp)))
    frac = {int(r["iter"]): float(r["fraction"]) for r in rows}
    vf = frac[max(frac)]
    at = [k for k in sorted(frac) if abs(frac[k] - vf) <= a.tol and os.path.exists(os.path.join(run, f"opt_eids{k}.txt"))]
    ks = at[-a.last:]
    if len(ks) < 3:
        raise SystemExit(f"only {len(ks)} iterations at the target volume {vf:.4f}")
    mf = a.model or model_folder(run)
    mesh = kf.read_mesh(os.path.join(mf, "F_Mesh_mat_mapped.k"))
    vol, _ = kf.element_geometry(mesh)
    roi_ids = kf.read_id_list(os.path.join(mf, "element_ids.txt"))
    order = np.argsort(mesh["eid"])
    V = vol[order[np.searchsorted(mesh["eid"][order], roi_ids)]]
    designs = [np.isin(roi_ids, np.loadtxt(os.path.join(run, f"opt_eids{k}.txt"), dtype=np.int64, ndmin=1)) for k in ks]
    x, freq = core.consensus_design(designs, V, vf)
    out = os.path.join(run, a.out)
    with open(out, "w") as f:
        f.write("\n".join(str(int(i)) for i in roi_ids[x]) + "\n")
    dice = np.array([2 * V[x & d].sum() / (V[x].sum() + V[d].sum()) for d in designs])
    cons = 2 * V[designs[-1] & designs[-2]].sum() / (V[designs[-1]].sum() + V[designs[-2]].sum())
    core_v = V[freq == 1].sum() / V[x].sum()
    print(f"{run}: target volume fraction {vf:.4f}, iterations {ks[0]}-{ks[-1]} ({len(ks)} at target)")
    print(f"  consensus pattern -> {out}: {int(x.sum())} elements, {V[x].sum() / 1000:.2f} mL")
    print(f"  elements augmented in ALL of these iterations: {100 * core_v:.1f} % of the consensus volume")
    print(f"  overlap (Dice) consensus vs each iteration: min {dice.min():.3f}, mean {dice.mean():.3f}, max {dice.max():.3f}")
    print(f"  overlap last vs previous iteration: {cons:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
