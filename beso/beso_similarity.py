#!/usr/bin/env python3
"""
beso_similarity.py  --  how similar are the hydrogel patterns of different runs?
================================================================================

    python beso_similarity.py <run> <run> ... [--labels ...] [--iters ...] [--out similarity]

Example (latest iteration of every run, from the specimen folder):
    python multi/beso_similarity.py single/SPEC_min30deg single/SPEC_min15deg \
        single/SPEC_0deg single/SPEC_15deg single/SPEC_30deg multi \
        --labels "-30" "-15" "0" "15" "30" multi --out similarity_SPEC

Pattern of a run: opt_eids<k>.txt of the LATEST iteration k (or --iters k1 k2 ..., one per run,
or --eids FILE to use e.g. consensus_hydrogel_eids.txt in every run).

Similarity = volume-weighted Dice coefficient
        D(A,B) = 2 V(A and B) / (V(A) + V(B))        0 = no common hydrogel, 1 = identical
For two patterns of 10 % of the design region placed at random, D would be about 0.10
(shown in the colour bar), so values well above that mean a shared hydrogel location.

Writes <out>.png (600 dpi), <out>.pdf (vector) and <out>.csv (the matrix + iteration + fraction).
The mesh / design region are taken from the first run folder that has F_Mesh_mat_mapped.k
(the multi-angle root has none: its angle sub-folders do), or from --model.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beso_kfile as kf


def find_model(folders, model=None):
    cands = ([model] if model else []) + list(folders) + [os.path.join(f, d) for f in folders
                                                          for d in sorted(os.listdir(f)) if os.path.isdir(os.path.join(f, d))]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "F_Mesh_mat_mapped.k")) and os.path.exists(os.path.join(c, "element_ids.txt")):
            return c
    raise FileNotFoundError("no folder with F_Mesh_mat_mapped.k + element_ids.txt found (use --model)")


def latest_iter(folder):
    ks = [int(re.search(r"opt_eids(\d+)\.txt$", f).group(1)) for f in glob.glob(os.path.join(folder, "opt_eids*.txt"))]
    if not ks:
        raise FileNotFoundError(f"no opt_eids<k>.txt in {folder}")
    return max(ks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--iters", nargs="+", type=int, help="iteration per run (default: latest of each run)")
    p.add_argument("--eids", default=None, help="use this pattern file in every run instead of opt_eids<k>.txt")
    p.add_argument("--model", default=None, help="folder with F_Mesh_mat_mapped.k and element_ids.txt")
    p.add_argument("--out", default="similarity")
    p.add_argument("--title", default=None)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--lower", action="store_true", help="show only the lower triangle (default: full matrix)")
    a = p.parse_args(argv)
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    if len(labels) != len(a.runs):
        p.error("--labels needs one label per run")
    if a.iters and len(a.iters) != len(a.runs):
        p.error("--iters needs one iteration per run")

    mdir = find_model(a.runs, a.model)
    mesh = kf.read_mesh(os.path.join(mdir, "F_Mesh_mat_mapped.k"))
    V, _ = kf.element_geometry(mesh)
    roi = kf.read_id_list(os.path.join(mdir, "element_ids.txt"))
    order = np.argsort(mesh["eid"])
    rows = order[np.searchsorted(mesh["eid"][order], roi)]
    v = V[rows]                                         # volume of every design element
    vroi = v.sum()

    X, its, fr = [], [], []
    for j, r in enumerate(a.runs):
        if a.eids:
            f, k = os.path.join(r, a.eids), None
        else:
            k = a.iters[j] if a.iters else latest_iter(r)
            f = os.path.join(r, f"opt_eids{k}.txt")
        ids = np.loadtxt(f, dtype=np.int64, ndmin=1)
        x = np.isin(roi, ids)
        X.append(x); its.append(k); fr.append(v[x].sum() / vroi)
        print(f"{labels[j]:>10s}: {os.path.relpath(f)}  ({int(x.sum())} elements, {100 * fr[-1]:.1f} % = {v[x].sum() / 1000:.2f} mL)")

    n = len(X)
    D = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = 2 * v[X[i] & X[j]].sum() / (v[X[i]].sum() + v[X[j]].sum())
    # Dice expected for random placement at the mean fraction
    fbar = float(np.mean(fr)); d_rand = fbar

    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "iteration", "fraction"] + labels)
        for i in range(n):
            w.writerow([labels[i], its[i], f"{fr[i]:.4f}"] + [f"{D[i, j]:.4f}" for j in range(n)])

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    try:
        from beso_visualize import _latex_style
        _latex_style()
    except Exception:
        pass
    ramp = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    cmap = LinearSegmentedColormap.from_list("blue_seq", ramp)
    fig, ax = plt.subplots(figsize=(1.05 * n + 2.6, 0.95 * n + 1.6))
    mask = np.triu(np.ones_like(D, bool), 1) if a.lower else np.zeros_like(D, bool)
    Dm = np.ma.array(D, mask=mask)
    im = ax.imshow(Dm, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in (range(i + 1) if a.lower else range(n)):
            val = D[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if val > 0.55 else "#1f2328")
    tick = [rf"${lab}^\circ$" if re.fullmatch(r"-?\d+", lab) else lab for lab in labels]
    sub = [(f"it. {k}, " if k is not None else "") + f"{100 * f_:.0f} %" for k, f_ in zip(its, fr)]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([f"{t}\n{s}" for t, s in zip(tick, sub)], fontsize=9)
    ax.set_yticklabels(tick, fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, n), minor=True); ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Dice coefficient (volume-weighted)", fontsize=10)
    cb.ax.axhline(d_rand, color="#1f2328", lw=1.0, ls="--")
    cb.ax.text(1.6, d_rand, " random", va="center", fontsize=8, transform=cb.ax.get_yaxis_transform())
    if a.title:
        ax.set_title(a.title, fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=a.dpi)
    fig.savefig(a.out + ".pdf")
    print(f"\nDice matrix (random placement ~ {d_rand:.2f}):")
    print("          " + "".join(f"{l:>9s}" for l in labels))
    for i in range(n):
        print(f"{labels[i]:>9s} " + "".join(f"{D[i, j]:9.2f}" for j in range(n)))
    print(f"\nwrote {a.out}.png, {a.out}.pdf, {a.out}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
