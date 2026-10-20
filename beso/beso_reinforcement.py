#!/usr/bin/env python3
"""
beso_reinforcement.py  --  how much does the augmentation reinforce the femur?
==============================================================================

The bone model is LINEAR ELASTIC, so a simulation has no "maximum force": the force
simply grows in proportion to the pad displacement.  The reinforcement is therefore
measured in two ways, for the unaugmented femur and for any augmented design
(and, with --nonlinear, by the maximum force F_max of the elasto-plastic model run to failure):

  1. STIFFNESS        K = F / delta  -- slope of the pad force vs pad displacement curve
                      (RCFORC, mean of the two pad contact forces; linear runs: fitted over 0.5-1 mm,
                      nonlinear runs: fitted between 20 % and 60 % of F_max on the loading branch).
  2. ESTIMATED FAILURE LOAD  (linear strain criterion, the usual "FMAX" of linear FE)
                      Strains scale with the load, so the load at which the femur reaches
                      its failure strain follows from one linear solution:
                          r_e   = max( eps1_e / eps_t , -eps3_e / eps_c )   (principal strains)
                          F_fail = F(t_eval) / r_crit,
                      r_crit = value of r exceeded by --crit-volume (default 2 %) of the bone
                      volume of the proximal femur (so that single elements at the contact
                      pads do not decide), eps_t = 0.73 %, eps_c = 1.04 %  (Schileo et al. 2008).
                      Needs the stresses of ALL proximal elements: `prepare` adds an output set.

STEP 1 -- prepare evaluation folders (from the folder that holds the run folders):

    LINEAR (stiffness + strain-based failure load), e.g. iterations 0 and 26 of the 0deg run:
      python beso_reinforcement.py prepare SPEC_0deg --iters 0 26 --submit

    NONLINEAR (the validated elasto-plastic bone model, run to failure: F_max), e.g. the final
    single-direction pattern and the multi-direction pattern, both in the 0deg fall configuration:
      python beso_reinforcement.py prepare SPEC_0deg \
             --nonlinear 003_Mats_Bone_plastic_WEB.k \
             --pattern SPEC_0deg/final_hydrogel_eids.txt:single \
                       SPEC_multi/final_hydrogel_eids.txt:multi --submit

  creates  eval/<run>_unaug[_NL], eval/<run>_<tag>[_NL]  (copies of the run folder without results)
    _unaug  : the original bone (F_Mesh_mat_mapped.k)
    _itK    : the hydrogel pattern of iteration K (opt_eids<K>.txt) of this run, +delta-rho g/cm^3
    _<tag>  : any other pattern file (--pattern FILE:TAG), applied in THIS run's fall configuration
  linear   : adds an output set with every solid element (Result_set_eval.k) for the strain criterion
  nonlinear: replaces ELASTIC_MATS.k by the nonlinear table in FemurTransformation.k (the table must use the
             same density bins -- checked), TEND 12 ms, TINT 0.05 ms, as in the original unaugmented model.
  --submit runs `sbatch submit.sh` in each folder (8 CPUs; nonlinear runs get --time=24:00:00).

STEP 2 -- when the jobs have finished:

    python beso_reinforcement.py analyse eval/SPEC_0deg_*_NL --out eval/nonlinear_0deg
    python beso_reinforcement.py analyse eval/SPEC_0deg_unaug eval/SPEC_0deg_it* \
           --out eval/linear_0deg

  writes  <out>.png / .pdf and <out>.csv:
    linear   : force-displacement, stiffness K, estimated failure load F_fail, strain distribution
    nonlinear: force-displacement to failure, stiffness K, maximum force F_max, work to F_max
  each with the change relative to the unaugmented femur.
"""
import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beso_kfile as kf      # noqa: E402
import beso_core as core     # noqa: E402

G_PER_CM3 = 1.0e-6
SET_ID = 98765001
HEAD_PAD, GT_PAD = 30000000, 40000000
CURVE_T = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 10.0, 20.0]       # curve 30000000 of BCs2_S2S.k
CURVE_D = [0.0, 0.0278, 0.11, 0.25, 0.44, 0.7, 1.0, 8.0, 18.0]
IGNORE = ["binout*", "d3*", "messag*", "opt_eids*", "history*", "beso_state*", "beso_*.out", "beso_*.err",
          "glstat", "matsum", "nodout", "elout", "eloutdet", "rcforc", "secforc", "spcforc", "swforc", "nodfor",
          "rbdout", "sleout", "status.out", "output.txt", "error.txt", "visualization", "__pycache__",
          "kill_by_pid", "bg_switch", "group_file", "part_des", "*.png", "*.pdf", "*.vtu", "*.gif", "*.mp4",
          "*_unaug", "*_it[0-9]*"]


def delta_of_t(t):
    return np.interp(np.asarray(t, float), CURVE_T, CURVE_D)


# ---------------------------------------------------------------------------
#  prepare
# ---------------------------------------------------------------------------
def write_eval_set(mesh, path):
    ids = np.sort(mesh["eid"])
    with open(path, "w") as f:
        f.write("*KEYWORD\n$ extra ELOUT output: every solid element (written by beso_reinforcement.py)\n")
        f.write("*SET_SOLID\n")
        f.write(f"{SET_ID:>10d}\n")
        for i in range(0, len(ids), 8):
            f.write("".join(f"{e:>10d}" for e in ids[i:i + 8]) + "\n")
        f.write("*DATABASE_HISTORY_SOLID_SET\n")
        f.write(f"{SET_ID:>10d}\n")
        f.write("*END\n")


def add_include(run_dyn, name):
    s = open(run_dyn, newline="").read()
    if name in s:
        return
    eol = "\r\n" if "\r\n" in s else "\n"
    m = re.search(r"^\*END", s, flags=re.M)
    if not m:
        raise RuntimeError(f"no *END in {run_dyn}")
    s = s[:m.start()] + f"*INCLUDE{eol}{name}{eol}" + s[m.start():]
    open(run_dyn, "w", newline="").write(s)


def set_parameter(params_k, name, value):
    """Set `R <name>` in Parameters.k (fixed 10+10 columns), keeping the other lines."""
    lines = open(params_k, newline="").read().splitlines(keepends=True)
    done = False
    for i, l in enumerate(lines):
        m = re.match(r"^R\s+(\S+)", l)
        if m and m.group(1).upper() == name.upper():
            eol = "\r\n" if l.endswith("\r\n") else "\n"
            lines[i] = f"{'R ' + name:<10}{value:>10.4g}{eol}"
            done = True
    if not done:
        raise RuntimeError(f"no 'R {name}' line in {params_k}")
    open(params_k, "w", newline="").write("".join(lines))


def check_nonlinear_table(nl_mats, elastic_mats):
    """The nonlinear table must use the same 500 density bins as ELASTIC_MATS.k (same MID -> density)."""
    dens = {}
    L = open(nl_mats, errors="ignore").read().splitlines()
    for i, l in enumerate(L):
        if l.startswith("*MAT"):
            j = i + 1 + ("TITLE" in l.upper())
            while L[j].startswith("$"):
                j += 1
            dens[int(L[j][0:10])] = float(L[j][10:20])
    el = kf.read_elastic_mats(elastic_mats)
    common = sorted(set(dens) & set(el))
    if len(common) != len(el) or max(abs(dens[k] - el[k][0]) for k in common) > 1e-12:
        raise RuntimeError(f"{nl_mats} does not use the same density bins as {elastic_mats}: "
                           "the hydrogel mapping would not be the same")
    return len(common)



def set_contact_ignore(simcontrol_k, value=1):
    """*CONTROL_CONTACT card 4, field 1 (IGNORE): 1 = keep initial penetrations as an offset instead of
    pushing the penetrating nodes out (no spurious initial contact energy)."""
    lines = open(simcontrol_k, newline="").read().splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.upper().startswith("*CONTROL_CONTACT"))
    cards = [k for k in range(i + 1, len(lines)) if not lines[k].startswith("$")]
    c4 = cards[3]
    if lines[c4].startswith("*"):
        raise RuntimeError(f"*CONTROL_CONTACT in {simcontrol_k} has fewer than 4 cards")
    eol = "\r\n" if lines[c4].endswith("\r\n") else "\n"
    body = lines[c4].rstrip("\r\n")
    lines[c4] = f"{value:>10d}" + body[10:] + eol
    open(simcontrol_k, "w", newline="").write("".join(lines))


def set_consistent(submit_sh):
    """LS-DYNA SMP consistency mode (ncpu < 0): identical results for identical input."""
    s = open(submit_sh, newline="").read()
    if "ncpu=$NCPU" not in s:
        raise RuntimeError(f"no 'ncpu=$NCPU' in {submit_sh}")
    open(submit_sh, "w", newline="").write(s.replace("ncpu=$NCPU", "ncpu=-$NCPU"))


def prepare(run, patterns, out_root, delta_rho, submit, all_elements=True, unaug=True,
            nonlinear=None, tend=None, tint=None, ignore_pen=False, consistent=False):
    """patterns: list of (tag, eids-file) -- the hydrogel patterns to evaluate in the fall configuration of `run`."""
    run = os.path.normpath(run)
    base = os.path.basename(run)
    os.makedirs(out_root, exist_ok=True)
    p = lambda f: os.path.join(run, f)
    off1 = kf.read_off1(p("Parameters.k"))
    tab = kf.build_bin_tables(p("bonemats/ELASTIC_MATS.k"), p("bonemats/001_Prop_Bone_10node.k"))
    mesh = kf.read_mesh(p("F_Mesh_mat_mapped.k"))
    roi_ids = kf.read_id_list(p("element_ids.txt"))
    order = np.argsort(mesh["eid"])
    rows = order[np.searchsorted(mesh["eid"][order], roi_ids)]
    bin_roi = mesh["pid"][rows] - off1 - 1
    aug_idx, _ = core.augmented_bin_map(tab["ro"], delta_rho * G_PER_CM3)
    if nonlinear:
        n = check_nonlinear_table(nonlinear, p("bonemats/ELASTIC_MATS.k"))
        print(f"nonlinear material {os.path.basename(nonlinear)}: {n} bins, same densities as ELASTIC_MATS.k")
    suffix = "_NL" if nonlinear else ""
    made = []
    todo = ([("unaug", None)] if unaug else []) + list(patterns)
    for tag, eids_file in todo:
        dst = os.path.join(out_root, f"{base}_{tag}{suffix}")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(run, dst, ignore=shutil.ignore_patterns(*IGNORE), symlinks=True)
        target = os.path.join(dst, "bonemats", "subject_mesh_aug.k")
        if eids_file is None:
            shutil.copyfile(p("F_Mesh_mat_mapped.k"), target)
            info = "original bone"
        else:
            hyd = set(np.loadtxt(eids_file, dtype=np.int64, ndmin=1).tolist())
            x = np.array([e in hyd for e in roi_ids.tolist()])
            if len(hyd) and not x.any():
                raise RuntimeError(f"none of the elements in {eids_file} is in the design region of {run}")
            pid = core.design_to_pids(x, off1, bin_roi, aug_idx)
            kf.write_mesh_with_pids(p("F_Mesh_mat_mapped.k"), target, dict(zip(roi_ids.tolist(), pid.tolist())))
            info = f"pattern {eids_file}: {int(x.sum())} of {len(x)} design elements augmented"
        if nonlinear:
            shutil.copyfile(nonlinear, os.path.join(dst, "bonemats", os.path.basename(nonlinear)))
            ft = os.path.join(dst, "FemurTransformation.k")
            s_ft = open(ft, newline="").read()
            if "bonemats/ELASTIC_MATS.k" not in s_ft:
                raise RuntimeError(f"{ft} does not include bonemats/ELASTIC_MATS.k")
            open(ft, "w", newline="").write(s_ft.replace("bonemats/ELASTIC_MATS.k",
                                                         "bonemats/" + os.path.basename(nonlinear)))
            tend_, tint_ = (12.0 if tend is None else tend), (0.05 if tint is None else tint)
            set_parameter(os.path.join(dst, "Parameters.k"), "TEND", tend_)
            set_parameter(os.path.join(dst, "Parameters.k"), "TINT", tint_)
            info += f" | NONLINEAR ({os.path.basename(nonlinear)}), TEND {tend_:g} ms, TINT {tint_:g} ms"
        else:
            for name, val in (("TEND", tend), ("TINT", tint)):
                if val is not None:
                    set_parameter(os.path.join(dst, "Parameters.k"), name, val)
                    info += f" | {name} {val:g} ms"
        if not nonlinear and all_elements:
            write_eval_set(mesh, os.path.join(dst, "Result_set_eval.k"))
            add_include(os.path.join(dst, "RunFemur.dyn"), "Result_set_eval.k")
        if ignore_pen:
            set_contact_ignore(os.path.join(dst, "SimControl.k"), 1)
            info += " | contact IGNORE=1"
        if consistent:
            set_consistent(os.path.join(dst, "submit.sh"))
            info += " | consistent SMP (ncpu<0)"
        print(f"{dst}: {info}")
        made.append(dst)
        if submit:
            extra = ["--time=24:00:00"] if nonlinear else []
            r = subprocess.run(["sbatch", "-J", f"ev_{tag}{suffix}", "-o", "output.txt", "-e", "error.txt"] + extra
                               + ["submit.sh"], cwd=dst, capture_output=True, text=True)
            print("   " + (r.stdout.strip() or r.stderr.strip()))
    if not submit:
        print("\nsubmit with:\n" + "\n".join(f"  (cd {d} && sbatch -J ev -o output.txt -e error.txt submit.sh)"
                                              for d in made))
    return made


# ---------------------------------------------------------------------------
#  analyse
# ---------------------------------------------------------------------------
def _read(b, *k):
    try:
        return np.asarray(b.read(*k))
    except Exception:
        return None


def femur_axis(folder):
    """Head centre and long-axis direction of the femur in the CT frame (FemurTransformation.k, points 1-3)."""
    pts = {}
    for l in open(os.path.join(folder, "FemurTransformation.k"), errors="ignore"):
        m = re.match(r"\s*POINT\s*,\s*(\d+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)", l)
        if m:
            pts[int(m.group(1))] = np.array([float(m.group(i)) for i in (2, 3, 4)])
    a, b, c = pts[1], pts[2], pts[3]
    e1 = (b - a) / np.linalg.norm(b - a)
    e3 = np.cross(e1, c - a); e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    return a, e2


def principal_strains(sig, E, nu):
    """sig (n,6) xx yy zz xy yz zx -> principal strains (n,3), isotropic Hooke's law."""
    S = np.zeros((len(sig), 3, 3))
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = sig[:, 3]
    S[:, 1, 2] = S[:, 2, 1] = sig[:, 4]
    S[:, 2, 0] = S[:, 0, 2] = sig[:, 5]
    tr = np.trace(S, axis1=1, axis2=2)
    eps = ((1 + nu)[:, None, None] * S - (nu * tr)[:, None, None] * np.eye(3)) / E[:, None, None]
    return np.linalg.eigvalsh(eps)          # ascending: eps3 <= eps2 <= eps1


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q)])


def analyse(folder, t_eval, eps_t, eps_c, crit_volume, proximal_mm):
    from lasso.dyna import Binout
    b = Binout(os.path.join(folder, "binout"))
    res = dict(folder=folder, label=os.path.basename(os.path.normpath(folder)))
    # ---- pad forces
    t = np.atleast_1d(_read(b, "rcforc", "time"))
    ids = np.atleast_2d(_read(b, "rcforc", "ids"))[0]
    fx, fy, fz = (np.atleast_2d(_read(b, "rcforc", k)) for k in ("x_force", "y_force", "z_force"))
    if fx.shape[0] != len(t):
        fx, fy, fz = fx.T, fy.T, fz.T
    side = _read(b, "rcforc", "side")
    side = np.atleast_2d(side)[0] if side is not None else np.zeros(len(ids))
    F = {}
    for j, (i, s) in enumerate(zip(ids, side)):
        if int(s) == 0 and int(i) not in F:
            F[int(i)] = np.sqrt(fx[:, j] ** 2 + fy[:, j] ** 2 + fz[:, j] ** 2)
    if HEAD_PAD not in F or GT_PAD not in F:
        F = {int(i): np.sqrt(fx[:, j] ** 2 + fy[:, j] ** 2 + fz[:, j] ** 2) for j, i in enumerate(ids)}
    Fm = 0.5 * (F.get(HEAD_PAD, 0) + F.get(GT_PAD, 0)) if (HEAD_PAD in F and GT_PAD in F) else np.max(list(F.values()), 0)
    t_end = float(t.max())
    if t_end < t_eval - 1e-6:
        print(f"WARNING {folder}: binout ends at t = {t_end:.3f} ms < t_eval -- is the run finished?")
        t_eval = t_end
    d = delta_of_t(t)
    sel = (d >= 0.5) & (t <= t_eval + 1e-9)
    res.update(t=t, delta=d, F=Fm, F_head=F.get(HEAD_PAD), F_gt=F.get(GT_PAD), t_eval=t_eval)
    res["K"] = float(np.polyfit(d[sel], Fm[sel], 1)[0]) if sel.sum() >= 2 else float(np.interp(t_eval, t, Fm) / delta_of_t(t_eval))
    res["F_ref"] = float(np.interp(t_eval, t, Fm))
    ft = open(os.path.join(folder, "FemurTransformation.k"), errors="ignore").read()
    res["nonlinear"] = "ELASTIC_MATS.k" not in ft
    i_max = int(np.argmax(Fm))
    res["F_max"], res["d_at_Fmax"] = float(Fm[i_max]), float(d[i_max])
    res["W_to_Fmax"] = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(Fm[:i_max + 1], d[:i_max + 1]))     # kN*mm = J
    res["t_end"] = t_end
    if res["nonlinear"]:
        # stiffness of the loading branch: fit between 20 % and 60 % of F_max (skips the initial contact toe region)
        up = np.arange(i_max + 1)
        win = up[(Fm[up] >= 0.2 * res["F_max"]) & (Fm[up] <= 0.6 * res["F_max"])]
        if len(win) >= 3:
            res["K"] = float(np.polyfit(d[win], Fm[win], 1)[0])
        if i_max >= len(Fm) - 2:
            print(f"WARNING {folder}: the force is still rising at the end of the run (t = {t_end:.2f} ms): "
                  "F_max is NOT the peak -- increase TEND")
        print(f"{res['label']}: NONLINEAR  K = {res['K']:.3f} kN/mm,  F_max = {res['F_max']:.3f} kN at "
              f"delta = {res['d_at_Fmax']:.2f} mm,  work to F_max = {res['W_to_Fmax']:.2f} J  (run to {t_end:.2f} ms)")
        return res
    # ---- strains of the proximal femur at t_eval
    et = np.atleast_1d(np.asarray(b.read("elout", "solid", "time"), float))
    k = int(np.argmin(np.abs(et - t_eval)))
    pick = lambda a: (np.asarray(a)[k] if np.asarray(a).ndim > 1 else np.asarray(a))
    eid = pick(b.read("elout", "solid", "ids")).astype(np.int64)
    sig = np.column_stack([pick(b.read("elout", "solid", c)) for c in
                           ("sig_xx", "sig_yy", "sig_zz", "sig_xy", "sig_yz", "sig_zx")])
    eid, first = np.unique(eid, return_index=True)
    sig = sig[first]
    mesh = kf.read_mesh(os.path.join(folder, "bonemats", "subject_mesh_aug.k"))
    off1 = kf.read_off1(os.path.join(folder, "Parameters.k"))
    tab = kf.build_bin_tables(os.path.join(folder, "bonemats/ELASTIC_MATS.k"),
                              os.path.join(folder, "bonemats/001_Prop_Bone_10node.k"))
    vol, cen = kf.element_geometry(mesh)
    order = np.argsort(mesh["eid"])
    pos = np.searchsorted(mesh["eid"][order], eid)
    ok = (pos < len(order)) & (mesh["eid"][order][np.minimum(pos, len(order) - 1)] == eid)
    rows = order[pos[ok]]
    sig = sig[ok]
    binx = mesh["pid"][rows] - off1 - 1
    E, nu = tab["E"][binx], tab["pr"][binx]
    o, ax = femur_axis(folder)
    s_ax = (cen[rows] - o) @ ax
    prox = s_ax < proximal_mm
    if s_ax[prox].size and np.median(s_ax) < 0:                 # axis points proximally: flip
        prox = -s_ax < proximal_mm
    ev = principal_strains(sig[prox], E[prox], nu[prox])
    r = np.maximum(ev[:, 2] / eps_t, -ev[:, 0] / eps_c)
    w = vol[rows][prox]
    r_crit = wquantile(r, w, 1 - crit_volume)
    res.update(r=r, w=w, r_crit=r_crit, F_fail=res["F_ref"] / r_crit, n_elem=int(prox.sum()),
               n_all=int(len(mesh["eid"])), n_out=int(ok.sum()))
    if res["n_out"] < 0.9 * res["n_all"]:
        print(f"NOTE {folder}: stresses of only {res['n_out']} of {res['n_all']} elements in binout -- "
              "use folders made by 'prepare' (extra output set) for the failure-load estimate")
    print(f"{res['label']}: K = {res['K']:.3f} kN/mm,  F(t={t_eval:g}) = {res['F_ref']:.3f} kN,  "
          f"r_crit = {r_crit:.3f}  ->  F_fail = {res['F_fail']:.2f} kN   ({res['n_elem']} proximal elements)")
    return res


def latex_style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
                                "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                                "axes.unicode_minus": False, "font.size": 10})


def _names(results, labels):
    names = labels or [re.sub(r"_NL$", "", r["label"]).split("_")[-1] for r in results]
    pretty = []
    for n in names:
        if n == "unaug":
            pretty.append("unaugmented")
        elif re.fullmatch(r"it\d+", n):
            pretty.append(f"iteration {n[2:]}")
        else:
            pretty.append(n)
    return pretty


def _bars(ax, results, ref, key, ylabel, cols, names):
    v = [r[key] for r in results]
    bars = ax.bar(range(len(v)), v, color=cols[:len(v)], width=0.65)
    for i, (bb, val) in enumerate(zip(bars, v)):
        txt = f"{val:.2f}" if results[i] is ref else f"{val:.2f}\n({100 * (val / ref[key] - 1):+.1f} %)"
        ax.text(bb.get_x() + bb.get_width() / 2, val, txt, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(v)), names, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.22 * max(v))


def plot(results, labels, out, crit_volume, dpi=600):
    latex_style()
    import matplotlib.pyplot as plt
    nl = [r["nonlinear"] for r in results]
    if any(nl) and not all(nl):
        raise RuntimeError("do not mix linear and nonlinear evaluation folders in one plot")
    nonlinear = all(nl)
    ref = next((r for r in results if re.sub(r"_NL$", "", r["label"]).endswith("unaug")), results[0])
    cols = ["#4b5563", "#d62728", "#1f5fa8", "#b45309", "#0f766e", "#7c3aed", "#db2777", "#65a30d"]
    names = _names(results, labels)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1.25 if not nonlinear else 1]))
    for r, n, c in zip(results, names, cols):
        m = np.ones_like(r["t"], bool) if nonlinear else (r["t"] <= r["t_eval"] + 1e-9)
        axs[0].plot(r["delta"][m], r["F"][m], color=c, lw=1.6, label=n)
        if nonlinear:
            axs[0].plot(r["d_at_Fmax"], r["F_max"], "o", ms=4, color=c)
    axs[0].set(xlabel=r"pad displacement $\delta$ (mm)", ylabel=r"pad force $F$ (kN)")
    axs[0].legend(frameon=False)
    _bars(axs[1], results, ref, "K", r"stiffness $K$ (kN/mm)", cols, names)
    if nonlinear:
        _bars(axs[2], results, ref, "F_max", r"maximum force $F_{\max}$ (kN)", cols, names)
        _bars(axs[3], results, ref, "W_to_Fmax", r"work to $F_{\max}$ (J)", cols, names)
    else:
        _bars(axs[2], results, ref, "F_fail", r"estimated failure load $F_{\mathrm{fail}}$ (kN)", cols, names)
        for r, n, c in zip(results, names, cols):
            o = np.argsort(r["r"])
            cw = 1 - np.cumsum(r["w"][o]) / r["w"].sum()
            axs[3].semilogy(r["r"][o], np.maximum(cw, 1e-5) * 100, color=c, lw=1.5, label=n)
        axs[3].axhline(100 * crit_volume, color="k", lw=0.8, ls="--")
        axs[3].set(xlabel=r"strain ratio $r = \max(\varepsilon_1/\varepsilon_t,\,-\varepsilon_3/\varepsilon_c)$ at $\delta=1$ mm",
                   ylabel="proximal bone volume with ratio $> r$ (%)")
    for a in axs:
        a.grid(alpha=0.3)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=dpi, facecolor="white")
    fig.savefig(out + ".pdf", facecolor="white")
    with open(out + ".csv", "w", newline="") as f:
        wr = csv.writer(f)
        if nonlinear:
            wr.writerow(["case", "K_kN_per_mm", "K_change_pct", "F_max_kN", "F_max_change_pct", "delta_at_Fmax_mm",
                         "work_to_Fmax_J", "work_change_pct", "t_end_ms"])
            for r, n in zip(results, names):
                wr.writerow([n, f"{r['K']:.4f}", f"{100 * (r['K'] / ref['K'] - 1):.2f}", f"{r['F_max']:.4f}",
                             f"{100 * (r['F_max'] / ref['F_max'] - 1):.2f}", f"{r['d_at_Fmax']:.3f}",
                             f"{r['W_to_Fmax']:.4f}", f"{100 * (r['W_to_Fmax'] / ref['W_to_Fmax'] - 1):.2f}",
                             f"{r['t_end']:.2f}"])
        else:
            wr.writerow(["case", "K_kN_per_mm", "K_change_pct", "F_at_t_eval_kN", "r_crit", "F_fail_kN", "F_fail_change_pct"])
            for r, n in zip(results, names):
                wr.writerow([n, f"{r['K']:.4f}", f"{100 * (r['K'] / ref['K'] - 1):.2f}", f"{r['F_ref']:.4f}",
                             f"{r['r_crit']:.4f}", f"{r['F_fail']:.4f}", f"{100 * (r['F_fail'] / ref['F_fail'] - 1):.2f}"])
    print(f"wrote {out}.png, {out}.pdf, {out}.csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("run", help="run folder of ONE fall direction (gives mesh, design region and fall configuration)")
    a.add_argument("--iters", nargs="+", type=int, default=[], help="evaluate the patterns opt_eids<K>.txt of this run")
    a.add_argument("--pattern", nargs="+", default=[], metavar="FILE[:TAG]",
                   help="evaluate other pattern files, e.g. the multi-direction pattern "
                        "SPEC_multi/final_hydrogel_eids.txt:multi")
    a.add_argument("--no-unaug", action="store_true", help="do not (re)create the unaugmented folder")
    a.add_argument("--out-root", default="eval")
    a.add_argument("--delta-rho", type=float, default=0.2)
    a.add_argument("--nonlinear", metavar="MATS_K", help="evaluate with this nonlinear bone table instead of "
                   "ELASTIC_MATS.k, e.g. 003_Mats_Bone_plastic_WEB.k (folders get the suffix _NL)")
    a.add_argument("--tend", type=float, default=None,
                   help="termination time in ms (default: unchanged; 12 with --nonlinear)")
    a.add_argument("--tint", type=float, default=None,
                   help="output interval in ms (default: unchanged; 0.05 with --nonlinear)")
    a.add_argument("--ignore-initial-penetration", action="store_true",
                   help="*CONTROL_CONTACT IGNORE=1: initial pad/bone overlaps are kept as an offset instead of being "
                        "pushed out (removes the spurious initial contact energy)")
    a.add_argument("--consistent", action="store_true",
                   help="run LS-DYNA SMP in consistency mode (ncpu<0): same input -> same result")
    a.add_argument("--submit", action="store_true")
    a.add_argument("--no-all-elements", action="store_true", help="linear: do not add the extra output set")
    b = sub.add_parser("analyse")
    b.add_argument("folders", nargs="+")
    b.add_argument("--labels", nargs="+")
    b.add_argument("--t-eval", type=float, default=3.0)
    b.add_argument("--eps-t", type=float, default=0.0073)
    b.add_argument("--eps-c", type=float, default=0.0104)
    b.add_argument("--crit-volume", type=float, default=0.02)
    b.add_argument("--proximal-mm", type=float, default=120.0, help="evaluate strains up to this distance "
                   "from the head centre along the femoral reference axis")
    b.add_argument("--out", default="reinforcement")
    b.add_argument("--dpi", type=int, default=600)
    x = p.parse_args(argv)
    if x.cmd == "prepare":
        run = os.path.normpath(x.run)
        pats = [(f"it{k}", os.path.join(run, f"opt_eids{k}.txt")) for k in x.iters]
        for item in x.pattern:
            f, _, tag = item.partition(":")
            pats.append((tag or os.path.splitext(os.path.basename(f))[0], f))
        prepare(run, pats, x.out_root, x.delta_rho, x.submit, not x.no_all_elements, not x.no_unaug,
                x.nonlinear, x.tend, x.tint, x.ignore_initial_penetration, x.consistent)
    else:
        def key(f):
            n = re.sub(r"_NL$", "", f.rstrip("/"))
            if n.endswith("unaug"):
                return (0, 0, n)
            m = re.search(r"_it(\d+)$", n)
            return (1, int(m.group(1)), n) if m else (2, 0, n)
        fs = sorted(x.folders, key=key)
        res = [analyse(f, x.t_eval, x.eps_t, x.eps_c, x.crit_volume, x.proximal_mm) for f in fs]
        plot(res, x.labels, x.out, x.crit_volume, x.dpi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
