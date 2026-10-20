#!/usr/bin/env python3
"""
beso_objective.py  --  the optimiser's objective (strain energy U) of finished solves, per output state
=========================================================================================================

    python beso_objective.py <folder> [<folder> ...] [--t-window 3.5 4.5] [--out objective]

For every folder (a solved copy of a run folder, e.g. made with
`beso_reinforcement.py prepare <run> --iters 56 60 --tend 5 --tint 0.1 --no-all-elements`)
computes the strain energy U exactly as BESO_hydrogel.py does (elements of the elout set, material of
bonemats/subject_mesh_aug.k), for EVERY output state, and prints
  U(t = 3.0)      the old single-state objective (pad displacement 1 mm)
  U(window)       the new objective: stresses averaged over --t-window
and plots U(t) for all folders in <out>.png/.pdf.  Two patterns with similar U(window) but very
different U(3.0) show that the old objective was dominated by dynamic noise.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beso_kfile as kf
import beso_core as core
import beso_fea as fea


def energy(folder, sig_by_state, ids):
    mesh = kf.read_mesh(os.path.join(folder, "bonemats", "subject_mesh_aug.k"))
    off1 = kf.read_off1(os.path.join(folder, "Parameters.k"))
    tab = kf.build_bin_tables(os.path.join(folder, "bonemats/ELASTIC_MATS.k"),
                              os.path.join(folder, "bonemats/001_Prop_Bone_10node.k"))
    vol, _ = kf.element_geometry(mesh)
    order = np.argsort(mesh["eid"])
    rows = order[np.searchsorted(mesh["eid"][order], ids)]
    b = mesh["pid"][rows] - off1 - 1
    E, nu, V = tab["E"][b], tab["pr"][b], vol[rows]
    return [float(np.sum(core.strain_energy_density(s, E, nu) * V)) for s in sig_by_state]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--t-window", type=float, nargs=2, default=(3.5, 4.5))
    p.add_argument("--t-old", type=float, default=3.0)
    p.add_argument("--out", default="objective")
    a = p.parse_args(argv)
    from lasso.dyna import Binout
    res = []
    for f in a.folders:
        b = Binout(os.path.join(f, "binout"))
        t = np.atleast_1d(np.asarray(b.read("elout", "solid", "time"), float))
        ids_all = np.asarray(b.read("elout", "solid", "ids"))
        ids = (ids_all[0] if ids_all.ndim > 1 else ids_all).astype(np.int64)
        comps = ["sig_xx", "sig_yy", "sig_zz", "sig_xy", "sig_yz", "sig_zx"]
        S = np.stack([np.asarray(b.read("elout", "solid", c)) for c in comps], axis=-1)   # (nt, n, 6)
        U_t = energy(f, list(S), ids)
        _, sw, tw = fea.read_elout(os.path.join(f, "binout"), t_window=tuple(a.t_window))
        U_w = energy(f, [sw], ids)[0]
        i3 = int(np.argmin(np.abs(t - a.t_old)))
        res.append((f, t, np.array(U_t), U_w))
        print(f"{os.path.basename(os.path.normpath(f)):40s} U(t={t[i3]:.2f}) = {U_t[i3]:.4f}   "
              f"U(window {a.t_window[0]:g}-{a.t_window[1]:g}) = {U_w:.4f}   (states up to t = {t.max():.2f})")
    if len(res) > 1:
        i3 = [int(np.argmin(np.abs(r[1] - a.t_old))) for r in res]
        u3 = np.array([r[2][i] for r, i in zip(res, i3)]); uw = np.array([r[3] for r in res])
        print(f"spread between the folders: single state {100 * (u3.max() / u3.min() - 1):.1f} %, "
              f"window average {100 * (uw.max() / uw.min() - 1):.1f} %")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                                "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for f, t, U, Uw in res:
        l, = ax.plot(t, U, "o-", ms=3, lw=1.2, label=os.path.basename(os.path.normpath(f)))
        ax.hlines(Uw, *a.t_window, color=l.get_color(), lw=2.5, alpha=0.6)
    ax.axvline(a.t_old, color="k", lw=0.8, ls="--")
    ax.axvspan(*a.t_window, color="0.9", zorder=0)
    ax.set(xlabel="time $t$ (ms)", ylabel="strain energy $U$ (J)")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(a.out + ".png", dpi=300); fig.savefig(a.out + ".pdf")
    print(f"plot: {a.out}.png / .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
