#!/usr/bin/env python3
"""
beso_crosseval.py  --  single-angle optima vs the multi-angle pattern, evaluated at every fall angle
===================================================================================================

    python beso_crosseval.py <runs folder> [--out crosseval_SPEC] [--t-window 3.5 4.5]

<runs folder> contains the folders made by
    beso_reinforcement.py prepare single/<SPEC>_<angle> --pattern FILE:p_<name> ... --out-root <runs folder>
i.e.  <SPEC>_<angle>_unaug  and  <SPEC>_<angle>_p_<name>   (linear model, TEND 4.5, TINT 0.25).

For every folder the window-averaged strain energy U (the optimisation objective, stresses averaged
over --t-window) is computed.  At a prescribed pad displacement U = K delta^2 / 2, so
    gain  G = U_pattern / U_unaugmented - 1        (relative stiffness gain at that fall angle)
    efficiency  eta = G / G_best                   (G_best = gain of the pattern optimised for that
                                                    angle, or the best pattern available there)
Writes
    <out>_matrix.png/.pdf   (a) efficiency matrix: rows = patterns, columns = fall angles, + worst case
    <out>_robustness.png/.pdf (b) gain vs fall angle: every single-angle pattern + the multi pattern
    <out>.csv                U, gain and efficiency of every pattern x angle
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def angle_of(s):
    m = re.search(r"(min)?(\d+)deg", s)
    if not m:
        return None
    return -int(m.group(2)) if m.group(1) else int(m.group(2))


def label_of(tag):
    """p_min30 -> -30 deg pattern, p_multi -> multi."""
    t = tag[2:] if tag.startswith("p_") else tag
    a = angle_of(t if t.endswith("deg") else t + "deg")
    return ("multi" if "multi" in t else (a if a is not None else t))


def window_energy(folder, t_window):
    import beso_fea as fea
    from beso_objective import energy
    ids, sig, _ = fea.read_elout(os.path.join(folder, "binout"), t_window=tuple(t_window))
    return energy(folder, [sig], ids)[0]


def collect(root, t_window, energy_fn=window_energy):
    U = {}                               # (pattern label, angle) -> U ; pattern label 'unaug'
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        m = re.match(r"(.+?_(?:min)?\d+deg)_(unaug|p_.+)$", name)
        if not m:
            continue
        ang = angle_of(m.group(1))
        tag = m.group(2)
        pat = "unaug" if tag == "unaug" else label_of(tag)
        try:
            U[(pat, ang)] = energy_fn(d, t_window)
        except Exception as e:                      # unfinished / failed solve
            print(f"  skipped {name}: {e}")
    return U


def fmt_angle(a):
    return rf"${a}^\circ$" if isinstance(a, int) else str(a)


def main(argv=None, energy_fn=window_energy):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--out", default="crosseval")
    p.add_argument("--t-window", type=float, nargs=2, default=(3.5, 4.5))
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--title", default=None)
    a = p.parse_args(argv)

    U = collect(a.root, a.t_window, energy_fn)
    angles = sorted({k[1] for k in U if k[0] == "unaug"})
    pats = sorted({k[0] for k in U if k[0] != "unaug"}, key=lambda x: (x == "multi", x if isinstance(x, int) else 0))
    if not angles or not pats:
        raise SystemExit("nothing to evaluate (need <SPEC>_<angle>_unaug and _p_<name> folders with binout)")
    G = np.full((len(pats), len(angles)), np.nan)
    for i, pt in enumerate(pats):
        for j, an in enumerate(angles):
            if (pt, an) in U and ("unaug", an) in U:
                G[i, j] = U[(pt, an)] / U[("unaug", an)] - 1.0
    # reference per angle: the pattern optimised for that angle if present, else the best available
    ref = np.full(len(angles), np.nan); own = [False] * len(angles)
    for j, an in enumerate(angles):
        if an in pats and np.isfinite(G[pats.index(an), j]):
            ref[j] = G[pats.index(an), j]; own[j] = True
        elif np.isfinite(G[:, j]).any():
            ref[j] = np.nanmax(G[:, j])
    E = G / ref[None, :]
    worst = np.nanmin(E, axis=1)

    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pattern", "angle", "U_pattern", "U_unaug", "gain", "efficiency", "reference_is_own_optimum"])
        for i, pt in enumerate(pats):
            for j, an in enumerate(angles):
                if np.isfinite(G[i, j]):
                    w.writerow([pt, an, f"{U[(pt, an)]:.5f}", f"{U[('unaug', an)]:.5f}", f"{G[i, j]:.4f}",
                                f"{E[i, j]:.4f}", own[j]])

    print("stiffness gain vs unaugmented (%)        rows = pattern, columns = fall angle")
    print(f"{'':>8s}" + "".join(f"{an:>8d}" for an in angles))
    for i, pt in enumerate(pats):
        print(f"{str(pt):>8s}" + "".join(f"{100 * g:8.1f}" if np.isfinite(g) else f"{'-':>8s}" for g in G[i]))
    print("\nefficiency (% of the best pattern at that angle)   + worst case")
    for i, pt in enumerate(pats):
        print(f"{str(pt):>8s}" + "".join(f"{100 * e:8.0f}" if np.isfinite(e) else f"{'-':>8s}" for e in E[i])
              + f"   worst {100 * worst[i]:.0f} %")
    if not all(own):
        miss = [an for an, o in zip(angles, own) if not o]
        print(f"\nNOTE: no own-angle optimum evaluated at {miss} deg: efficiency there is relative to the best pattern available")

    # ---------------- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    try:
        from beso_visualize import _latex_style
        _latex_style()
    except Exception:
        pass
    INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
    BLUE = "#256abf"
    ramp = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    cmap = LinearSegmentedColormap.from_list("blue_seq", ramp)

    # (a) efficiency matrix + worst-case column
    nr, nc = len(pats), len(angles)
    M = np.c_[E, worst]
    fig, ax = plt.subplots(figsize=(1.0 * (nc + 1) + 2.6, 0.75 * nr + 1.7))
    vmin = min(0.0, float(np.nanmin(M)))
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=1.0, aspect="auto")
    for i in range(nr):
        for j in range(nc + 1):
            v = M[i, j]
            if np.isfinite(v):
                txt = f"{100 * v:.0f}\\%" if j == nc else f"{100 * v:.0f}\\%\n({100 * G[i, j]:+.0f}\\%)"
                ax.text(j, i, txt.replace("\\%", "%"), ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.6 else INK)
    ax.axvline(nc - 0.5, color="white", lw=6)
    ax.set_xticks(range(nc + 1))
    ax.set_xticklabels([fmt_angle(an) for an in angles] + ["worst"], fontsize=10)
    ax.set_yticks(range(nr))
    ax.set_yticklabels([("optimised for " + fmt_angle(pt)) if isinstance(pt, int) else "multi-angle" for pt in pats],
                       fontsize=10)
    ax.set_xlabel("fall angle at which the pattern is evaluated", fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, nc + 1), minor=True); ax.set_yticks(np.arange(-.5, nr), minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("efficiency: gain / gain of the best pattern at that angle", fontsize=9)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_title(a.title or "(a) cross-evaluation  [cell: efficiency (stiffness gain vs unaugmented)]", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out + "_matrix.png", dpi=a.dpi); fig.savefig(a.out + "_matrix.pdf"); plt.close(fig)

    # (b) robustness: gain vs fall angle
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    ax.text(angles[0], 0, " unaugmented", va="bottom", ha="left", fontsize=8, color=MUTED)
    for i, pt in enumerate(pats):
        g = 100 * G[i]
        ok = np.isfinite(g)
        if pt == "multi":
            ax.plot(np.array(angles)[ok], g[ok], "-o", color=BLUE, lw=2.2, ms=6, zorder=5, label="multi-angle pattern",
                    mec="white", mew=1.2)
        else:
            ax.plot(np.array(angles)[ok], g[ok], "-", color="#9ca3af", lw=1.1, zorder=3)
            ax.plot(np.array(angles)[ok], g[ok], "o", color="#9ca3af", ms=4, zorder=3, mec="white", mew=0.8)
            if pt in angles and ok[angles.index(pt)]:
                j = angles.index(pt)
                ax.plot(pt, g[j], "o", ms=9, mfc="none", mec=INK, mew=1.4, zorder=6)
            last = np.where(ok)[0][-1]
            ax.annotate(fmt_angle(pt), (angles[last], g[last]), xytext=(9, 0), textcoords="offset points",
                        fontsize=8, color=MUTED, va="center")
    ax.plot([], [], "-o", color="#9ca3af", lw=1.1, ms=4, label="single-angle patterns (label: angle optimised for)")
    ax.plot([], [], "o", ms=9, mfc="none", mec=INK, mew=1.4, ls="none", label="evaluated at its own angle")
    ax.set_xticks(angles); ax.set_xticklabels([fmt_angle(an) for an in angles])
    ax.set_xlabel("fall angle")
    ax.set_ylabel(r"stiffness gain vs unaugmented (\%)".replace("\\%", "%"))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(angles[0] - 4, angles[-1] + 9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_title("(b) robustness across fall angles", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out + "_robustness.png", dpi=a.dpi); fig.savefig(a.out + "_robustness.pdf"); plt.close(fig)
    print(f"\nwrote {a.out}_matrix.png/.pdf, {a.out}_robustness.png/.pdf, {a.out}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
