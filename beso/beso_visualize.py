#!/usr/bin/env python3
"""
beso_visualize.py  --  look at the results of BESO_hydrogel.py / BESO_hydrogel_multiangle.py
================================================================================================

ONE CASE (a single-angle case folder, or the multi-angle root folder):

    python beso_visualize.py <case folder>                      # uses final_hydrogel_eids.txt
    python beso_visualize.py <case folder> --eids best_hydrogel_eids.txt
    python beso_visualize.py <case folder> --eids opt_eids20.txt --tag it20

  writes into  <case folder>/visualization/ :
    <tag>_pattern.png      femur (transparent) + hydrogel region rendered as a solid red volume, three views
    <tag>_hydrogel.stl     surface of the hydrogel region, <tag>_femur_proximal.stl: femur surface
                           (open with macOS Quick Look / Preview, Windows 3D Viewer, Blender, ParaView)
    <tag>_history.png      convergence: hydrogel fraction, objective, fraction of volume changed
                           (multi-angle: also every angle's stiffness kept r_k and its weight c_k)
    <tag>.vtu              3D mesh for ParaView: cell fields  hydrogel (0/1), design_region (0/1),
                           bone_bin, E_pristine_GPa  ->  Filters > Threshold on 'hydrogel' = 1
    <tag>_3d.html          interactive 3D view in any web browser (rotate / zoom with the mouse)
    <tag>_rotation.gif/.mp4  (with --animate) the femur + hydrogel volume rotating 360 degrees
    <tag>_hydrogel_set.k   *SET_SOLID with the hydrogel elements (if you ever use LS-PrePost / ANSA)

EVOLUTION OF ONE CASE OVER THE ITERATIONS (works while the optimisation is still running):

    python beso_visualize.py <case folder> --evolution                 # ~6 iterations, first to latest
    python beso_visualize.py <case folder> --evolution 0 5 10 15 20 26 # chosen iterations
    python beso_visualize.py <case folder> --evolution --gif           # + animation, one frame per iteration

  writes  <case>/visualization/pattern_evolution.png (+ .gif) and pattern_history.png

COMPARE SEVERAL CASES (e.g. the five single-angle patterns and the multi-angle pattern):

    python beso_visualize.py --compare SPEC_{0deg,15deg,30deg,min15deg,min30deg} SPEC_multi \
                             --out compare_SPEC

  writes  <out>_patterns.png  (one column per case, same views and scale)
          <out>_overlap.csv / .png  (Dice overlap between every pair of patterns, volume weighted:
                                    1 = identical, 0 = disjoint)

Needs numpy + matplotlib only (and beso_kfile.py from the package next to it).
The mesh is read from F_Mesh_mat_mapped.k of the case folder (for the multi-angle
root: of its first angle folder, all angle folders share the mesh).
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beso_kfile as kf



def _tx(s):
    """cmr10 has no underscore glyph: draw it with mathtext."""
    return str(s).replace("_", r"$\_$")

def _latex_style():
    """Computer Modern text and math (same look as LaTeX figures), without needing LaTeX installed."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,     # cmr10 has no unicode minus: use mathtext for tick labels
        "axes.unicode_minus": False,
        "font.size": 11,
    })



def _save(fig, png):
    """PNG at DPI, plus the same figure as a vector PDF (same name, .pdf)."""
    fig.savefig(png, dpi=DPI, facecolor="white")
    if VECTOR:
        fig.savefig(os.path.splitext(png)[0] + ".pdf", facecolor="white")


RED, GREY = "#d62728", "#8a8f98"
DPI = 600          # resolution of all PNG images (option --dpi)
VECTOR = True      # also write every figure as a vector PDF next to the PNG (option --no-pdf)


# ---------------------------------------------------------------------------
#  loading
# ---------------------------------------------------------------------------
def model_folder(case):
    """Folder holding the mesh: the case itself, or (multi-angle root) its first angle folder."""
    if os.path.exists(os.path.join(case, "F_Mesh_mat_mapped.k")):
        return case
    subs = sorted(d for d in glob.glob(os.path.join(case, "*")) if os.path.exists(os.path.join(d, "F_Mesh_mat_mapped.k")))
    if not subs:
        raise FileNotFoundError(f"no F_Mesh_mat_mapped.k in {case} or its sub-folders")
    return subs[0]


_cache = {}


def load_model(case):
    mf = os.path.abspath(model_folder(case))
    key = os.path.realpath(os.path.join(mf, "F_Mesh_mat_mapped.k"))
    if key not in _cache:
        mesh = kf.read_mesh(os.path.join(mf, "F_Mesh_mat_mapped.k"))
        vol, cen = kf.element_geometry(mesh)
        off1 = kf.read_off1(os.path.join(mf, "Parameters.k"))
        E = None
        try:
            tab = kf.build_bin_tables(os.path.join(mf, "bonemats/ELASTIC_MATS.k"),
                                      os.path.join(mf, "bonemats/001_Prop_Bone_10node.k"))
            E = tab["E"][np.clip(mesh["pid"] - off1 - 1, 0, len(tab["E"]) - 1)]
        except Exception:
            pass
        roi = kf.read_id_list(os.path.join(mf, "element_ids.txt"))
        _cache[key] = dict(mesh=mesh, vol=vol, cen=cen, bin=mesh["pid"] - off1, E=E,
                           in_roi=np.isin(mesh["eid"], roi))
    return _cache[key]


def load_pattern(case, eids_file):
    path = eids_file if os.path.isabs(eids_file) else os.path.join(case, eids_file)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (has the optimisation finished? try --eids best_hydrogel_eids.txt "
                                "or the latest opt_eids<k>.txt)")
    ids = np.loadtxt(path, dtype=np.int64, ndmin=1)
    m = load_model(case)
    hyd = np.isin(m["mesh"]["eid"], ids)
    if hyd.sum() != len(np.unique(ids)):
        print(f"WARNING: {len(ids) - hyd.sum()} IDs of {path} are not in the mesh")
    return hyd


# ---------------------------------------------------------------------------
#  plots
# ---------------------------------------------------------------------------
VIEWS = [(0, 1, "x", "y", r"view along $z$"), (0, 2, "x", "z", r"view along $y$"), (1, 2, "y", "z", r"view along $x$")]


def _proximal_mask(m, hyd, margin=25.0):
    """Only plot the proximal femur (design region plus a margin) so the pattern is readable."""
    zmin = m["cen"][m["in_roi"], 2].min() - margin
    return m["cen"][:, 2] > zmin


def _draw(ax, m, hyd, i, j, title, n_bg=9000, seed=0):
    keep = _proximal_mask(m, hyd)
    bg = np.where(keep & ~hyd)[0]
    if len(bg) > n_bg:
        bg = np.random.default_rng(seed).choice(bg, n_bg, replace=False)
    c = m["cen"]
    ax.scatter(c[bg, i], c[bg, j], s=2, c=GREY, alpha=0.18, lw=0, rasterized=True)
    h = np.where(hyd)[0]
    ax.scatter(c[h, i], c[h, j], s=3, c=RED, alpha=0.75, lw=0, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_pattern(case, hyd, out_png, label):
    _latex_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    m = load_model(case)
    roi_v = m["vol"][m["in_roi"]].sum()
    frac = m["vol"][hyd].sum() / roi_v
    fig, axs = plt.subplots(1, 3, figsize=(15, 6.6), constrained_layout=True)
    for ax, (i, j, xl, yl, t) in zip(axs, VIEWS):
        _draw(ax, m, hyd, i, j, t)
        ax.set_xlabel(f"${xl}$ (mm)"); ax.set_ylabel(f"${yl}$ (mm)")
    fig.legend([Line2D([], [], ls="", marker="o", color=RED), Line2D([], [], ls="", marker="o", color=GREY, alpha=0.4)],
               ["hydrogel elements", "bone"], loc="outside right center", frameon=False)
    fig.suptitle(f"{_tx(label)}:  {int(hyd.sum())} hydrogel elements, {100 * frac:.1f} % of the design-region volume "
                 f"({m['vol'][hyd].sum() / 1000:.2f} mL)", fontsize=12)
    _save(fig, out_png)
    plt.close(fig)


def plot_history(case, out_png, label):
    _latex_style()
    import matplotlib.pyplot as plt
    single = os.path.join(case, "history.csv")
    multi = os.path.join(case, "history_multi.csv")
    path = single if os.path.exists(single) else multi if os.path.exists(multi) else None
    if path is None:
        print(f"  (no history.csv / history_multi.csv in {case}: convergence plot skipped)")
        return
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return
    num = lambda k: np.array([float(r[k]) if r.get(k, "") not in ("", None) else np.nan for r in rows])
    it = num("iter")
    is_multi = path == multi
    angles = [k[2:] for k in rows[0] if k.startswith("r_")] if is_multi else []
    fig, axs = plt.subplots(1, 4 if is_multi else 3, figsize=(17 if is_multi else 14, 3.9), constrained_layout=True)
    axs[0].plot(it, num("fraction"), color="#1f4e79", lw=2)
    axs[0].set_title("hydrogel volume fraction", fontsize=10, loc="left")
    if is_multi:
        axs[1].plot(it, num("J"), color="#1f4e79", lw=2)
        axs[1].set_title(r"combined objective $J$", fontsize=10, loc="left")
        cols = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#b07aa1", "#9c755f", "#edc948"]
        for n, a in enumerate(angles):
            axs[2].plot(it, num(f"r_{a}"), lw=1.8, color=cols[n % len(cols)], label=a)
            axs[3].plot(it, num(f"c_{a}"), lw=1.8, color=cols[n % len(cols)], label=a)
        axs[2].set_title(r"stiffness kept per angle $r_k = U_k/U_k^0$", fontsize=10, loc="left")
        axs[3].set_title(r"effective weight $c_k$", fontsize=10, loc="left")
        axs[2].legend(frameon=False, fontsize=8)
        ax_ch = None
    else:
        axs[1].plot(it, num("obj_rel_to_it0"), color="#1f4e79", lw=2, label=r"strain energy $U/U_0$")
        w_ext = num("ext_work")
        if np.isfinite(w_ext).any() and w_ext[0] > 0:
            axs[1].plot(it, w_ext / w_ext[0], color="#b45309", lw=1.5, ls="--", label=r"external work $W/W_0$")
            axs[1].legend(frameon=False, fontsize=8)
        axs[1].set_title("stiffness kept (relative to iteration 0)", fontsize=10, loc="left")
        ax_ch = axs[2]
    if ax_ch is not None:
        ax_ch.plot(it, num("changed"), color="#7f7f7f", lw=1.5)
        ax_ch.set_title("fraction of design volume changing state", fontsize=10, loc="left")
    for ax in axs:
        ax.set_xlabel("iteration")
        ax.grid(color="#e5e7eb", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    w = num("wall_s")
    fig.suptitle(f"{_tx(label)}:  {len(rows)} iterations, {np.nansum(w) / 3600:.1f} h"
                 + (f", {np.nanmean(w) / 60:.0f} min per iteration" if np.isfinite(np.nanmean(w)) else ""), fontsize=11)
    _save(fig, out_png)
    plt.close(fig)



# ---------------------------------------------------------------------------
#  surfaces (render the hydrogel region and the femur as solid volumes)
# ---------------------------------------------------------------------------
_FACES = np.array([[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 3, 1], [1, 2, 3, 0]])   # 3 face nodes + opposite node


def boundary_surface(m, sel):
    """Outer surface of a set of tets: triangles that belong to exactly one selected tet.

    Returns (vertices (nv,3), triangles (nt,3) indices into vertices), triangles oriented outwards.
    """
    mesh = m["mesh"]
    idx = np.searchsorted(mesh["node_id"], mesh["conn4"][sel])             # (ns,4) node rows
    f = idx[:, _FACES]                                                       # (ns,4,4)
    tri = f[:, :, :3].reshape(-1, 3)
    opp = f[:, :, 3].reshape(-1)
    key = np.sort(tri, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1
    tri, opp = tri[b], opp[b]
    P = mesh["node_xyz"]
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    flip = np.einsum("ij,ij->i", n, P[opp] - P[tri[:, 0]]) > 0             # normal points to the inside
    tri[flip] = tri[flip][:, [0, 2, 1]]
    used, t = np.unique(tri, return_inverse=True)
    return P[used].copy(), t.reshape(-1, 3)


def smooth_surface(V, T, iters=10, lam=0.5, mu=-0.53):
    """Taubin smoothing (no shrinkage) of a triangle surface -- for display only: removes the
    staircase look of the element faces; the element pattern itself is unchanged."""
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=len(V)).astype(float)
    deg[deg == 0] = 1
    V = V.copy()
    for _ in range(iters):
        for f in (lam, mu):
            avg = np.zeros_like(V)
            for d in range(3):
                avg[:, d] = np.bincount(e[:, 0], weights=V[e[:, 1], d], minlength=len(V)) / deg
            V += f * (avg - V)
    return V


def iso_surface(m, hyd, h=1.0, sigma=1.0):
    """Smooth closed surface of the hydrogel region (needs scipy + scikit-image).

    Each point of a regular grid (spacing h mm) takes the state (hydrogel or not) of the nearest
    element centroid; the 0/1 field is blurred with a Gaussian (sigma mm) and the 0.5 iso-surface is
    extracted with marching cubes.  This gives the look of an injected volume instead of the
    staircase of tetrahedron faces; the enclosed volume stays close to the element volume.
    """
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    keep = _proximal_mask(m, hyd)
    cen = m["cen"][keep]
    hk = hyd[keep]
    lo = m["cen"][hyd].min(0) - 3 * h - 3 * sigma
    hi = m["cen"][hyd].max(0) + 3 * h + 3 * sigma
    axes = [np.arange(lo[d], hi[d] + h, h) for d in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    dist, idx = cKDTree(cen).query(G, k=1)
    elem = (m["vol"][keep].mean()) ** (1 / 3)
    ind = (hk[idx] & (dist < 1.2 * elem)).astype(float).reshape([len(a) for a in axes])
    f = gaussian_filter(ind, sigma / h, mode="constant")
    # iso level chosen so that the rendered volume equals the voxelised hydrogel volume
    # (a fixed 0.5 level would shrink thin regions by ~30 %)
    n = int(ind.sum())
    level = float(np.clip(np.sort(f.ravel())[-n], 0.15, 0.5)) if n else 0.5
    V, T, _, _ = marching_cubes(f, level, spacing=(h, h, h))
    return V + lo, T


def surfaces(m, hyd, smooth=True):
    """(femur surface, hydrogel surface) as (vertices, triangles)."""
    keep = _proximal_mask(m, hyd)
    fem = boundary_surface(m, keep)
    if not hyd.any():
        return fem, (np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    if smooth:
        try:
            return fem, iso_surface(m, hyd)
        except ImportError:
            print("  (scipy / scikit-image not installed: showing the element faces instead of a smooth volume;"
                  " python -m pip install --user scipy scikit-image)")
    return fem, boundary_surface(m, hyd)


def write_stl(V, T, path, name):
    """Binary STL (opens with macOS Quick Look / Preview, Windows 3D Viewer, ParaView, Blender ...)."""
    import struct
    P = V[T]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, P
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(T)))
        f.write(rec.tobytes())


def _shade(V, T, rgb, view_dir, ambient=0.35):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    light = view_dir + np.array([0.45, 0.35, 0.55]) * (1 - np.abs(view_dir))   # slightly off-axis key light
    light = light / np.linalg.norm(light)
    lam = np.abs(n @ light)                                 # both face sides lit
    k = ambient + (1 - ambient) * lam
    return np.clip(np.outer(k, rgb), 0, 1)


# (elevation, azimuth) of the camera and the direction towards the viewer, for the three views
VIEWS3D = [(90, -90, np.array([0, 0, 1.0]), r"view along $z$"),
           (0, -90, np.array([0, -1.0, 0]), r"view along $y$"),
           (0, 0, np.array([1.0, 0, 0]), r"view along $x$")]


def _draw_volume(ax, fem, gel, view, title):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    elev, azim, d, _ = view
    Vf, Tf = fem
    Vg, Tg = gel
    ax.add_collection3d(Poly3DCollection(Vf[Tf], facecolors=_shade(Vf, Tf, np.array([0.62, 0.64, 0.68]), d, 0.6),
                                         alpha=0.10, linewidths=0))
    if len(Tg):
        cg = _shade(Vg, Tg, np.array([0.84, 0.15, 0.16]), d)
        # edges in the face colour: no hairline seams between triangles in the vector PDF
        ax.add_collection3d(Poly3DCollection(Vg[Tg], facecolors=cg, edgecolors=cg, alpha=1.0, linewidths=0.15))
    lo, hi = Vf.min(0), Vf.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.view_init(elev=elev, azim=azim)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def plot_volume(case, hyd, out_png, label, smooth=True):
    _latex_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    m = load_model(case)
    fem, gel = surfaces(m, hyd, smooth)
    frac = m["vol"][hyd].sum() / m["vol"][m["in_roi"]].sum()
    fig = plt.figure(figsize=(15, 6.0))
    for k, view in enumerate(VIEWS3D):
        _draw_volume(fig.add_subplot(1, 3, k + 1, projection="3d"), fem, gel, view, view[3])
    fig.legend([Patch(color="#d62728"), Patch(color="#9ea3ad", alpha=0.4)], ["hydrogel volume", "femur (transparent)"],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"{_tx(label)}:  {int(hyd.sum())} hydrogel elements, {100 * frac:.1f} % of the design-region volume "
                 f"({m['vol'][hyd].sum() / 1000:.2f} mL)", fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0.06, top=0.9, wspace=0)
    _save(fig, out_png)
    plt.close(fig)
    return fem, gel


def animate(case, hyd, out_prefix, label, smooth=True, frames=90, fps=18, elev=12, size_in=6.0, dpi=200):
    """Rotating 360-degree view about the femur axis (z): <prefix>_rotation.gif (+ .mp4 if ffmpeg exists)."""
    _latex_style()
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    m = load_model(case)
    (Vf, Tf), (Vg, Tg) = surfaces(m, hyd, smooth)
    fig = plt.figure(figsize=(size_in, size_in * 1.1))
    ax = fig.add_subplot(projection="3d")
    grey, red = np.array([0.62, 0.64, 0.68]), np.array([0.84, 0.15, 0.16])
    cf = Poly3DCollection(Vf[Tf], alpha=0.10, linewidths=0)
    ax.add_collection3d(cf)
    cg = None
    if len(Tg):
        cg = Poly3DCollection(Vg[Tg], alpha=1.0, linewidths=0)
        ax.add_collection3d(cg)
    lo, hi = Vf.min(0), Vf.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    frac = m["vol"][hyd].sum() / m["vol"][m["in_roi"]].sum()
    fig.suptitle(f"{_tx(label)}\n{100 * frac:.1f} % of the design region ({m['vol'][hyd].sum() / 1000:.2f} mL)", fontsize=11)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
    e = np.radians(elev)

    def update(i):
        az = -90 + 360.0 * i / frames
        ax.view_init(elev=elev, azim=az)
        a = np.radians(az)
        d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])   # towards the viewer
        cf.set_facecolor(_shade(Vf, Tf, grey, d, 0.6))
        if cg is not None:
            cg.set_facecolor(_shade(Vg, Tg, red, d))
        return ()

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    out = [out_prefix + "_rotation.gif"]
    anim.save(out[0], writer=animation.PillowWriter(fps=fps), dpi=min(dpi, 150))     # GIF: keep the file small
    if animation.writers.is_available("ffmpeg"):
        out.append(out_prefix + "_rotation.mp4")
        anim.save(out[1], writer=animation.FFMpegWriter(fps=fps, bitrate=6000), dpi=dpi)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
#  3D export
# ---------------------------------------------------------------------------
def write_vtu(case, hyd, out_vtu):
    """Linear-tet (corner nodes) unstructured grid for ParaView, ASCII XML."""
    m = load_model(case)
    mesh = m["mesh"]
    idx = np.searchsorted(mesh["node_id"], mesh["conn4"])
    used = np.unique(idx)
    remap = -np.ones(len(mesh["node_id"]), dtype=np.int64); remap[used] = np.arange(len(used))
    conn = remap[idx]
    pts = mesh["node_xyz"][used]
    n, c = len(pts), len(conn)

    def arr(a, fmt):
        return "\n".join(" ".join(fmt % v for v in row) for row in np.atleast_2d(a).reshape(len(a), -1))

    with open(out_vtu, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
                f'<UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="{c}">\n')
        f.write('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
        f.write(arr(pts, "%.4f")); f.write("\n</DataArray></Points>\n<Cells>\n")
        f.write('<DataArray type="Int64" Name="connectivity" format="ascii">\n'); f.write(arr(conn, "%d"))
        f.write('\n</DataArray>\n<DataArray type="Int64" Name="offsets" format="ascii">\n')
        f.write("\n".join(str(4 * (k + 1)) for k in range(c)))
        f.write('\n</DataArray>\n<DataArray type="UInt8" Name="types" format="ascii">\n')
        f.write("\n".join(["10"] * c)); f.write("\n</DataArray>\n</Cells>\n<CellData Scalars=\"hydrogel\">\n")
        fields = [("hydrogel", hyd.astype(int), "Int32", "%d"), ("design_region", m["in_roi"].astype(int), "Int32", "%d"),
                  ("bone_bin", m["bin"], "Int32", "%d"), ("element_id", mesh["eid"], "Int64", "%d")]
        if m["E"] is not None:
            fields.append(("E_pristine_GPa", m["E"], "Float64", "%.6g"))
        for name, a, t, fmt in fields:
            f.write(f'<DataArray type="{t}" Name="{name}" format="ascii">\n')
            f.write("\n".join(fmt % v for v in a)); f.write("\n</DataArray>\n")
        f.write("</CellData>\n</Piece></UnstructuredGrid>\n</VTKFile>\n")


def write_html(case, hyd, out_html, label, smooth=True):
    """Interactive 3D view in the web browser (rotate/zoom with the mouse); no software to install.
    Femur = transparent grey surface, hydrogel = solid red volume."""
    import json
    m = load_model(case)
    (Vf, Tf), (Vg, Tg) = surfaces(m, hyd, smooth)
    r = lambda a: np.round(a, 2).tolist()
    mesh = lambda V, T, name, col, op: dict(
        type="mesh3d", name=name, showlegend=True, x=r(V[:, 0]), y=r(V[:, 1]), z=r(V[:, 2]),
        i=T[:, 0].tolist(), j=T[:, 1].tolist(), k=T[:, 2].tolist(), color=col, opacity=op, flatshading=False,
        lighting=dict(ambient=0.45, diffuse=0.8, specular=0.15, roughness=0.6), hoverinfo="skip")
    data = [mesh(Vf, Tf, "femur", "#b8bcc4", 0.18)]
    if len(Tg):
        data.append(mesh(Vg, Tg, f"hydrogel ({int(hyd.sum())} elements)", "#d62728", 1.0))
    layout = dict(title=dict(text=label, font=dict(size=14)), margin=dict(l=0, r=0, t=40, b=0),
                  scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False),
                             zaxis=dict(visible=False)),
                  legend=dict(x=0.01, y=0.98), paper_bgcolor="white")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{label}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.27.0/plotly.min.js"></script>
<style>html,body{{margin:0;height:100%;font-family:sans-serif}}#p{{width:100%;height:100%}}</style></head>
<body><div id="p"></div><script>
Plotly.newPlot("p", {json.dumps(data)}, {json.dumps(layout)}, {{responsive: true, displaylogo: false}});
</script></body></html>"""
    open(out_html, "w").write(html)


def write_set(case, hyd, out_k, sid=9900001, title="hydrogel_pattern"):
    eids = load_model(case)["mesh"]["eid"][hyd]
    with open(out_k, "w") as f:
        f.write(f"*KEYWORD\n*SET_SOLID_TITLE\n{title}\n{sid:>10d}\n")
        for k in range(0, len(eids), 8):
            f.write("".join(f"{e:>10d}" for e in eids[k:k + 8]) + "\n")
        f.write("*END\n")


# ---------------------------------------------------------------------------
#  comparison
# ---------------------------------------------------------------------------
def compare(cases, eids_file, out):
    _latex_style()
    import matplotlib.pyplot as plt
    labels = [os.path.basename(os.path.normpath(c)) for c in cases]
    pats = [load_pattern(c, eids_file) for c in cases]
    m0 = load_model(cases[0])
    for c in cases[1:]:
        if len(load_model(c)["mesh"]["eid"]) != len(m0["mesh"]["eid"]) or \
                not np.array_equal(load_model(c)["mesh"]["eid"], m0["mesh"]["eid"]):
            raise RuntimeError("the cases do not share the same mesh: patterns cannot be compared element by element")
    V = m0["vol"]
    K = len(cases)
    D = np.ones((K, K))
    for a in range(K):
        for b in range(K):
            inter = V[pats[a] & pats[b]].sum()
            D[a, b] = 2 * inter / (V[pats[a]].sum() + V[pats[b]].sum())
    with open(out + "_overlap.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dice"] + labels)
        for a in range(K):
            w.writerow([labels[a]] + [f"{D[a, b]:.3f}" for b in range(K)])
    # patterns
    fig = plt.figure(figsize=(3.4 * K, 8.4))
    for k in range(K):
        fem, gel = surfaces(m0, pats[k])
        _draw_volume(fig.add_subplot(2, K, k + 1, projection="3d"), fem, gel, VIEWS3D[1], f"{labels[k]}\nview along $y$")
        _draw_volume(fig.add_subplot(2, K, K + k + 1, projection="3d"), fem, gel, VIEWS3D[2], r"view along $x$")
    fig.suptitle("Optimised hydrogel patterns (red volume) — same views and scale", fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0.01, top=0.9, wspace=0, hspace=0.08)
    _save(fig, out + "_patterns.png"); plt.close(fig)
    # overlap matrix
    fig, ax = plt.subplots(figsize=(1.0 * K + 2.5, 0.9 * K + 1.8), constrained_layout=True)
    im = ax.imshow(D, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(K), labels, rotation=30, ha="right"); ax.set_yticks(range(K), labels)
    for a in range(K):
        for b in range(K):
            ax.text(b, a, f"{D[a, b]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if D[a, b] > 0.6 else "#1f2937")
    fig.colorbar(im, ax=ax, label="Dice overlap (volume weighted)")
    ax.set_title("How similar are the patterns?", fontsize=11, loc="left")
    _save(fig, out + "_overlap.png"); plt.close(fig)
    print(f"wrote {out}_patterns.png, {out}_overlap.png, {out}_overlap.csv")
    print("Dice overlap:\n" + "\n".join(f"  {labels[a]:>10s}: " + " ".join(f"{D[a, b]:.2f}" for b in range(K))
                                         for a in range(K)))



# ---------------------------------------------------------------------------
#  evolution of the pattern over the iterations of ONE case
# ---------------------------------------------------------------------------
def _iterations_available(case):
    ks = []
    for f in glob.glob(os.path.join(case, "opt_eids*.txt")):
        t = os.path.basename(f)[8:-4]
        if t.isdigit():
            ks.append(int(t))
    return sorted(ks)


def evolution(case, iters, out_prefix, gif=False, fps=3):
    """Pattern of iterations `iters` side by side (two views each) + history strip;
    with gif=True also an animation with one frame per available iteration."""
    _latex_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    m = load_model(case)
    avail = _iterations_available(case)
    if not avail:
        raise FileNotFoundError(f"no opt_eids<k>.txt in {case}")
    if not iters:                                   # default: ~6 evenly spaced, always first and last
        n = min(6, len(avail))
        iters = sorted({avail[int(round(i))] for i in np.linspace(0, len(avail) - 1, n)})
    iters = [k for k in iters if k in avail]
    roi_v = m["vol"][m["in_roi"]].sum()
    hist = {}
    hp = os.path.join(case, "history.csv")
    if os.path.exists(hp):
        for r in csv.DictReader(open(hp)):
            hist[int(r["iter"])] = r

    def info(k, hyd):
        f = m["vol"][hyd].sum() / roi_v
        s = f"iteration {k}\n{100 * f:.0f} % ({m['vol'][hyd].sum() / 1000:.1f} mL)"
        return s

    K = len(iters)
    fig = plt.figure(figsize=(3.3 * K, 8.6))
    for c, k in enumerate(iters):
        hyd = load_pattern(case, f"opt_eids{k}.txt")
        fem, gel = surfaces(m, hyd)
        _draw_volume(fig.add_subplot(2, K, c + 1, projection="3d"), fem, gel, VIEWS3D[1], info(k, hyd))
        _draw_volume(fig.add_subplot(2, K, K + c + 1, projection="3d"), fem, gel, VIEWS3D[2], "")
        print(f"  iteration {k}: {int(hyd.sum())} elements")
    fig.legend([Patch(color="#d62728"), Patch(color="#9ea3ad", alpha=0.4)], ["hydrogel volume", "femur (transparent)"],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"{os.path.basename(os.path.normpath(os.path.abspath(case)))}: evolution of the hydrogel pattern "
                 "(top: view along $y$, bottom: view along $x$)", fontsize=12)
    fig.subplots_adjust(left=0, right=1, bottom=0.05, top=0.88, wspace=0, hspace=0.05)
    _save(fig, out_prefix + "_evolution.png")
    plt.close(fig)
    files = [out_prefix + "_evolution.png"]
    if gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig = plt.figure(figsize=(9, 5.4))
        axy = fig.add_subplot(1, 2, 1, projection="3d")
        axx = fig.add_subplot(1, 2, 2, projection="3d")
        ttl = fig.suptitle("", fontsize=12)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.86, wspace=0)

        def frame(i):
            k = avail[i]
            hyd = load_pattern(case, f"opt_eids{k}.txt")
            fem, gel = surfaces(m, hyd)
            for ax, v in ((axy, VIEWS3D[1]), (axx, VIEWS3D[2])):
                ax.cla(); _draw_volume(ax, fem, gel, v, v[3])
            ttl.set_text(info(k, hyd).replace("\n", ":  "))
            return []
        anim = FuncAnimation(fig, frame, frames=len(avail), blit=False)
        anim.save(out_prefix + "_evolution.gif", writer=PillowWriter(fps=fps), dpi=110)
        plt.close(fig)
        files.append(out_prefix + "_evolution.gif")
    return files

# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", nargs="?", help="case folder (single-angle) or multi-angle root folder")
    p.add_argument("--eids", default="final_hydrogel_eids.txt", help="pattern file in the case folder")
    p.add_argument("--tag", default=None, help="name prefix of the output files (default: from --eids)")
    p.add_argument("--no-vtu", action="store_true", help="skip the ParaView file (~10 MB)")
    p.add_argument("--dots", action="store_true", help="also write the element-centroid (dot) plot")
    p.add_argument("--dpi", type=int, default=600, help="resolution of the PNG images (default 600)")
    p.add_argument("--no-pdf", action="store_true", help="do not write the vector PDF copies of the figures")
    p.add_argument("--animate", action="store_true",
                   help="also write a rotating 360-degree animation: <tag>_rotation.gif (+ .mp4 if ffmpeg exists)")
    p.add_argument("--no-smooth", action="store_true",
                   help="show the hydrogel exactly as the element faces (default: smooth volume, needs scipy + "
                        "scikit-image)")
    p.add_argument("--compare", nargs="+", metavar="CASE", help="compare the patterns of several case folders")
    p.add_argument("--out", default="compare", help="output prefix for --compare")
    p.add_argument("--evolution", nargs="*", type=int, metavar="K",
                   help="show how the pattern of ONE case changes over the iterations: iterations K "
                        "(default: ~6 evenly spaced from the first to the latest opt_eids<k>.txt)")
    p.add_argument("--gif", action="store_true", help="with --evolution: also an animation, one frame per iteration")
    a = p.parse_args(argv)
    global DPI, VECTOR
    DPI = a.dpi
    VECTOR = not a.no_pdf
    if a.compare:
        compare(a.compare, a.eids, a.out)
        return 0
    if not a.case:
        p.error("give a case folder or --compare")
    case = a.case
    if a.evolution is not None:
        outdir = os.path.join(case, "visualization"); os.makedirs(outdir, exist_ok=True)
        files = evolution(case, a.evolution, os.path.join(outdir, a.tag or "pattern"), gif=a.gif)
        plot_history(case, os.path.join(outdir, (a.tag or "pattern") + "_history.png"),
                     os.path.basename(os.path.normpath(os.path.abspath(case))))
        print("wrote " + ", ".join(files) + f", {(a.tag or 'pattern')}_history.png")
        return 0
    tag = a.tag or os.path.splitext(os.path.basename(a.eids))[0].replace("_hydrogel_eids", "")
    outdir = os.path.join(case, "visualization"); os.makedirs(outdir, exist_ok=True)
    label = f"{os.path.basename(os.path.normpath(os.path.abspath(case)))} ({tag})"
    hyd = load_pattern(case, a.eids)
    pre = os.path.join(outdir, tag)
    fem, gel = plot_volume(case, hyd, pre + "_pattern.png", label, smooth=not a.no_smooth)
    write_stl(*gel, pre + "_hydrogel.stl", "hydrogel")
    write_stl(*fem, pre + "_femur_proximal.stl", "femur")
    if a.dots:
        plot_pattern(case, hyd, pre + "_pattern_dots.png", label)
    plot_history(case, pre + "_history.png", label)
    write_set(case, hyd, pre + "_hydrogel_set.k")
    write_html(case, hyd, pre + "_3d.html", label, smooth=not a.no_smooth)
    if a.animate:
        files = animate(case, hyd, pre, label, smooth=not a.no_smooth)
        print("  animation: " + ", ".join(os.path.basename(f) for f in files))
    if not a.no_vtu:
        write_vtu(case, hyd, pre + ".vtu")
    print(f"wrote {outdir}/: {tag}_pattern.png, {tag}_history.png, {tag}_3d.html, {tag}_hydrogel.stl, "
          f"{tag}_femur_proximal.stl, {tag}_hydrogel_set.k"
          + ("" if a.no_vtu else f", {tag}.vtu"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
