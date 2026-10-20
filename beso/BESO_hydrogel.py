#!/usr/bin/env python3
"""
BESO_hydrogel.py  --  optimise the hydrogel injection pattern of a femur model
================================================================================

Run from the case folder (the one that contains RunFemur.dyn):

    python BESO_hydrogel.py --vf 0.10 --mode slurm           # on a SLURM cluster
    python BESO_hydrogel.py --vf 0.10 --mode local --solver /path/to/ls-dyna  --ncpu 8
    python BESO_hydrogel.py --vf 0.10 --dry-run              # checks + writes the iteration-0 mesh only

Hydrogel model: every element that receives hydrogel has its bone density raised
by `--delta-rho` g/cm^3 (default 0.2) by re-assigning it to the bone bin of the
ELASTIC_MATS.k table whose density is closest to  rho + delta.

Flow of one iteration (see the PDF for the full explanation)
    x  --write-->  bonemats/subject_mesh_aug.k  --LS-DYNA-->  binout
       --read stresses-->  w (strain-energy density)  -->  objective U = sum(w V)
       --> augmentation gain per element --> filter --> history average
       --> evolutionary volume target --> new design x --> next iteration

Files written in the case folder
    history.csv             one row per iteration (volume fraction, objective, ...)
    opt_eids<k>.txt         IDs of the elements carrying hydrogel in iteration k
    final_hydrogel_eids.txt the converged (or last) pattern, same format
    beso_state.npz          restart file, updated every iteration
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

import beso_core as core
import beso_fea as fea
import beso_kfile as kf

G_PER_CM3 = 1.0e-6        # 1 g/cm^3 expressed in the solver's kg/mm^3 density unit


# ---------------------------------------------------------------------------
#  command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("optimisation")
    g.add_argument("--vf", type=float, required=True,
                   help="target hydrogel volume fraction of the design region (e.g. 0.10). "
                        "Work instruction: injected volume (from CT) / design-region volume (ANSA)")
    g.add_argument("--ert", type=float, default=0.02,
                   help="evolution ratio: max. relative reduction of the hydrogel volume per iteration (default 0.02)")
    g.add_argument("--rmin", type=float, default=5.0, help="filter radius in mm (default 5)")
    g.add_argument("--ar-max", type=float, default=0.03,
                   help="admission ratio: max. fraction of the design volume that may be ADDED per iteration "
                        "(default 0.03, 0 disables)")
    g.add_argument("--ar-decay", type=float, default=0.95,
                   help="once the target volume is reached the admission ratio is multiplied by this factor "
                        "every iteration (default 0.95) so that the pattern settles; 1 = no decay")
    g.add_argument("--ar-floor", type=float, default=0.002,
                   help="lower limit of the decaying admission ratio (default 0.002)")
    g.add_argument("--delta-rho", type=float, default=0.2,
                   help="density increase caused by the hydrogel in g/cm^3 (default 0.2)")
    g.add_argument("--max-iter", type=int, default=150)
    g.add_argument("--tol-obj", type=float, default=5e-3, help="relative objective change for convergence (default 0.005)")
    g.add_argument("--tol-changed", type=float, default=0.005,
                   help="convergence also requires the mean fraction of the design volume that changes state "
                        "per iteration (last 5 iterations) to be below this value (default 0.005)")
    s = p.add_argument_group("solver")
    s.add_argument("--mode", choices=["slurm", "local"], default="slurm")
    s.add_argument("--solver", default=os.environ.get("LSDYNA_EXE"), help="LS-DYNA executable (local mode)")
    s.add_argument("--ncpu", type=int, default=8)
    s.add_argument("--slurm-script", default="submit.sh")
    f = p.add_argument_group("files (defaults are relative to --workdir)")
    f.add_argument("--workdir", default=".")
    f.add_argument("--mesh", default="F_Mesh_mat_mapped.k", help="PRISTINE (un-augmented) mesh")
    f.add_argument("--design-ids", default="element_ids.txt", help="design-region element list from ANSA")
    f.add_argument("--mats", default="bonemats/ELASTIC_MATS.k")
    f.add_argument("--props", default="bonemats/001_Prop_Bone_10node.k")
    f.add_argument("--params", default="Parameters.k")
    f.add_argument("--out-mesh", default="bonemats/subject_mesh_aug.k")
    r = p.add_argument_group("run control")
    r.add_argument("--fresh", action="store_true", help="ignore beso_state.npz and start from iteration 0")
    r.add_argument("--dry-run", action="store_true", help="do all checks, write the iteration-0 mesh, stop")
    r.add_argument("--t-eval", type=float, default=None,
                   help="evaluate stresses/energy at this simulation time instead of the last output state "
                        "(e.g. 3.0). Use when runs can stop before TEND, so that every iteration and angle is "
                        "compared at the same prescribed displacement")
    r.add_argument("--t-window", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                   help="RECOMMENDED: average the element stresses over all output states between T0 and T1 "
                        "(ms) instead of using one state -- removes the dynamic noise of the explicit solution. "
                        "E.g. --t-window 3.5 4.5 (pad displacement 1.5-2.5 mm) with --tend 4.5 --tint 0.25")
    r.add_argument("--tend", type=float, default=None,
                   help="set R TEND in Parameters.k before starting (termination time, ms)")
    r.add_argument("--tint", type=float, default=None,
                   help="set R TINT in Parameters.k before starting (output interval, ms; with --t-window "
                        "at least 3 states must fall in the window)")
    r.add_argument("--consensus", type=int, default=10,
                   help="at the end, also write consensus_hydrogel_eids.txt: the elements augmented most often "
                        "in the last N iterations at the target volume (default 10; 0 = off)")
    r.add_argument("--discard-binout", action="store_true",
                   help="delete binout after it has been read (saves ~0.3-1 GB per folder; --reuse-results "
                        "then cannot reuse a finished solve after a crash)")
    r.add_argument("--reuse-results", action="store_true",
                   help="on restart, reuse the LS-DYNA result already in the folder if it was computed (normal "
                        "termination) for exactly the current design -- saves a solve after a crash that happened "
                        "while reading the results")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
#  helpers
# ---------------------------------------------------------------------------
def lookup(sorted_ids, order, ids):
    """Row index (into the ORIGINAL ordering) of every id; raises if one is missing."""
    pos = np.searchsorted(sorted_ids, ids)
    pos[pos >= len(sorted_ids)] = len(sorted_ids) - 1
    if not np.array_equal(sorted_ids[pos], ids):
        missing = ids[sorted_ids[pos] != ids]
        raise KeyError(f"{missing.size} element IDs not found (first: {missing[:5].tolist()})")
    return order[pos]


def preflight(a, wd):
    """Fail early, with a clear message, if the case folder is not set up for this script."""
    def p(name):
        return os.path.join(wd, name)
    for name in (a.mesh, a.design_ids, a.mats, a.props, a.params, "RunFemur.dyn", "FemurTransformation.k"):
        if not os.path.exists(p(name)):
            raise FileNotFoundError(f"{p(name)} not found (run from the case folder or use --workdir)")
    ft = open(p("FemurTransformation.k"), errors="ignore").read().replace("\\", "/")
    out_rel = a.out_mesh.replace("\\", "/")
    if out_rel not in ft:
        raise RuntimeError(f"FemurTransformation.k does not include '{out_rel}': the solver would not see the "
                           "design.  (Work instruction: change the mesh include to bonemats/subject_mesh_aug.k)")
    if "ELASTIC_MATS.k" not in ft:
        raise RuntimeError("FemurTransformation.k does not include bonemats/ELASTIC_MATS.k: the optimiser "
                           "assumes the linear-elastic bone table (the plastic/foam table would not match)")
    if a.mode == "local" and not a.solver:
        raise RuntimeError("--mode local needs --solver (or the LSDYNA_EXE environment variable)")
    if a.mode == "slurm" and not os.path.exists(p(a.slurm_script)):
        raise FileNotFoundError(f"{p(a.slurm_script)} not found")


def write_ids(path, ids):
    with open(path, "w") as f:
        f.write("\n".join(str(int(i)) for i in ids) + ("\n" if len(ids) else ""))



def write_consensus(folder_of_eids, out_path, roi_ids, V, vf, k_last, k_reach, n_last, tiebreak=None):
    """consensus_hydrogel_eids.txt from the last n_last opt_eids<k>.txt at the target volume."""
    if not n_last or k_reach < 0:
        return None
    ks = [j for j in range(max(k_reach, k_last - n_last + 1), k_last + 1)
          if os.path.exists(os.path.join(folder_of_eids, f"opt_eids{j}.txt"))]
    if len(ks) < 3:
        print(f"(consensus pattern skipped: only {len(ks)} iteration(s) at the target volume)")
        return None
    designs = [np.isin(roi_ids, np.loadtxt(os.path.join(folder_of_eids, f"opt_eids{j}.txt"), dtype=np.int64, ndmin=1))
               for j in ks]
    x_c, freq = core.consensus_design(designs, V, vf, tiebreak)
    write_ids(out_path, roi_ids[x_c])
    dice = [2 * V[x_c & d].sum() / (V[x_c].sum() + V[d].sum()) for d in designs]
    print(f"consensus pattern of iterations {ks[0]}-{ks[-1]} -> {os.path.basename(out_path)} "
          f"({int(x_c.sum())} elements; overlap with these iterations {min(dice):.3f}-{max(dice):.3f}; "
          f"{100 * np.mean((freq > 0) & (freq < 1)):.1f} % of the design elements changed state in this window)")
    return x_c

# ---------------------------------------------------------------------------
#  main
# ---------------------------------------------------------------------------
def main(argv=None, fea_hooks=None):
    """`fea_hooks` lets the unit tests replace the solver: a dict with the
    callables `run` (cfg, workdir) and `read` (binout_path, tend) -> (ids, sig, t)."""
    a = parse_args(argv)
    wd = os.path.abspath(a.workdir)
    run_fea = (fea_hooks or {}).get("run", fea.run_fea)
    read_elout = (fea_hooks or {}).get("read", lambda path, tend: fea.read_elout(path, tend, t_eval=a.t_eval, t_window=a.t_window))
    ext_work = (fea_hooks or {}).get("ext_work", lambda path: fea.read_ext_work(path, a.t_eval, a.t_window))

    def p(name):
        return os.path.join(wd, name)

    preflight(a, wd)
    for name, val in (("TEND", a.tend), ("TINT", a.tint)):
        if val is not None:
            kf.set_parameter(p(a.params), name, val)
            print(f"{a.params}: R {name} set to {val:g}")

    # ---- 1. static model data (read once) --------------------------------
    off1 = kf.read_off1(p(a.params))
    tend = kf.read_tend(p(a.params))
    if a.t_window is not None:
        if a.t_eval is not None:
            raise ValueError("use either --t-eval or --t-window, not both")
        if tend is not None and a.t_window[1] > tend + 1e-9:
            raise ValueError(f"--t-window ends at {a.t_window[1]:g} after TEND = {tend:g} (use --tend)")
        print(f"stresses averaged over the output states in t = {a.t_window[0]:g}-{a.t_window[1]:g}")
    tab = kf.build_bin_tables(p(a.mats), p(a.props))
    nb = len(tab["bin_id"])
    if not np.array_equal(tab["bin_id"], np.arange(1, nb + 1)):
        raise ValueError("bone bins are not numbered 1..N without gaps")
    ro, E_tab, nu_tab = tab["ro"], tab["E"], tab["pr"]
    if np.all(nu_tab == 0):
        print("NOTE: Poisson's ratio is blank (=0, as in the solver) for all bone bins in", a.mats)

    mesh = kf.read_mesh(p(a.mesh))
    V_all, cen_all = kf.element_geometry(mesh)
    m_order = np.argsort(mesh["eid"])
    m_sorted = mesh["eid"][m_order]
    bin_all = mesh["pid"] - off1 - 1                    # 0-based bin index of every element
    if bin_all.min() < 0 or bin_all.max() >= nb:
        raise ValueError("element PIDs are outside off1+1..off1+%d -- check 'I off1' in Parameters.k" % nb)

    roi_ids = kf.read_id_list(p(a.design_ids))
    roi_rows = lookup(m_sorted, m_order, roi_ids)
    bin_roi = bin_all[roi_rows]
    V = V_all[roi_rows]
    cen = cen_all[roi_rows]

    delta = a.delta_rho * G_PER_CM3
    aug_idx, clamped = core.augmented_bin_map(ro, delta)
    E_p = E_tab[bin_roi]
    E_a = E_tab[aug_idx[bin_roi]]
    n_clamp = int(clamped[bin_roi].sum())
    print(f"design region: {len(roi_ids)} elements, {V.sum():.0f} mm^3 | hydrogel: +{a.delta_rho} g/cm^3 "
          f"(mean realised {np.mean(ro[aug_idx[bin_roi]] - ro[bin_roi]) / G_PER_CM3:.3f}) | "
          f"{n_clamp} elements clamped at the densest bin")
    print(f"E raised by a median factor {np.median(E_a / E_p):.2f} where hydrogel is placed")

    t0 = time.time()
    F = core.build_filter(cen, V, a.rmin)
    print(f"filter built in {time.time() - t0:.1f} s ({F[0].size} neighbour pairs)")

    # ---- 2. state (fresh start or restart) -------------------------------
    state_path = p("beso_state.npz")
    hist = dict(obj=[], frac=[], changed=[])
    if os.path.exists(state_path) and not a.fresh:
        s = np.load(state_path)
        if len(s["x"]) != len(roi_ids):
            raise RuntimeError("beso_state.npz does not match the design region: use --fresh")
        x = s["x"].astype(bool)
        alpha_prev = s["alpha_prev"] if s["alpha_prev"].size else None
        k0 = int(s["k"])
        hist = dict(obj=list(s["h_obj"]), frac=list(s["h_frac"]), changed=list(s["h_changed"]))
        k_reach, best_U, best_k = int(s["k_reach"]), float(s["best_U"]), int(s["best_k"])
        print(f"resuming at iteration {k0} from beso_state.npz")
        new_csv = False
    else:
        x = np.ones(len(roi_ids), dtype=bool)           # start: hydrogel everywhere
        alpha_prev, k0, new_csv = None, 0, True
        k_reach, best_U, best_k = -1, -np.inf, -1

    csv_path = p("history.csv")
    cols = ["iter", "t_state", "fraction", "target_next", "objective", "obj_rel_to_it0",
            "ext_work", "changed", "n_hydrogel", "wall_s"]
    if new_csv:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(cols)

    cfg = dict(mode=a.mode, solver=a.solver, ncpu=a.ncpu, slurm_script=a.slurm_script, model="RunFemur.dyn")

    def save_state(x_next, k_next):
        np.savez(state_path, x=x_next, alpha_prev=np.array([]) if alpha_prev is None else alpha_prev, k=k_next,
                 h_obj=hist["obj"], h_frac=hist["frac"], h_changed=hist["changed"],
                 k_reach=k_reach, best_U=best_U, best_k=best_k)

    # ---- 3. optimisation loop --------------------------------------------
    for k in range(k0, a.max_iter):
        tic = time.time()
        print(f"\n===== iteration {k} =====", flush=True)

        # 3a. design -> property IDs -> mesh file read by the solver
        pid_roi = core.design_to_pids(x, off1, bin_roi, aug_idx)
        pid_map = dict(zip(roi_ids.tolist(), pid_roi.tolist()))
        reuse = fea.prepare_mesh_or_reuse(lambda path: kf.write_mesh_with_pids(p(a.mesh), path, pid_map),
                                          p(a.out_mesh), wd, a.reuse_results and k == k0 and not a.dry_run)
        write_ids(p(f"opt_eids{k}.txt"), roi_ids[x])
        frac = V[x].sum() / V.sum()
        if a.dry_run:
            print(f"dry run: iteration-0 mesh written to {a.out_mesh}; hydrogel fraction {frac:.3f}; stopping.")
            return 0

        # 3b. solve + read the stresses of the last state
        if reuse:
            print("reusing the existing LS-DYNA result in this folder (same design, normal termination)")
        else:
            run_fea(cfg, wd)
        ids, sig, t_state = read_elout(p("binout"), tend)
        rows = lookup(m_sorted, m_order, ids)

        # current bin (hence E, nu) of every element in the result file
        bin_cur_all = bin_all.copy()
        bin_cur_all[roi_rows] = np.where(x, aug_idx[bin_roi], bin_roi)
        b_cur = bin_cur_all[rows]
        w = core.strain_energy_density(sig, E_tab[b_cur], nu_tab[b_cur])

        # 3c. objective: total elastic strain energy stored in the femur (J in kg-mm-ms units)
        U = float(np.sum(w * V_all[rows]))

        # 3d. per-element augmentation gain for the design region
        id_order = np.argsort(ids)
        try:
            pos = lookup(ids[id_order], id_order, roi_ids)
        except KeyError:
            raise RuntimeError("some design-region elements are missing from elout: extend the solid set in "
                               "Result_set.k (*SET_SOLID_GENERATE) to cover them") from None
        E_cur_roi = E_tab[b_cur[pos]]
        alpha_raw = core.augmentation_gain(w[pos], E_cur_roi, E_p, E_a)

        hist["obj"].append(U)
        hist["frac"].append(frac)
        # first iteration at which the prescribed volume is reached; best simulated design at that volume
        if k_reach < 0 and abs(frac - a.vf) <= 5e-4:
            k_reach = k
        if abs(frac - a.vf) <= 5e-4 and U > best_U:
            best_U, best_k = U, k
            write_ids(p("best_hydrogel_eids.txt"), roi_ids[x])
        ew = ext_work(p("binout"))
        if a.discard_binout and os.path.exists(p("binout")):
            os.remove(p("binout"))
        print(f"hydrogel fraction {frac:.4f} | strain energy U = {U:.6g} | external work {ew:.6g}")

        # 3e. stop if converged (the design just evaluated is the answer) or out of iterations
        done = core.converged(hist["obj"], hist["frac"], a.vf, tol_obj=a.tol_obj,
                              history_changed=hist["changed"], tol_changed=a.tol_changed)
        last = (k == a.max_iter - 1)
        row = [k, t_state, frac, "", U, U / hist["obj"][0], ew, "", int(x.sum()), round(time.time() - tic, 1)]

        x_eval = x                                           # the design that was just simulated

        if not done:
            # 3f. sensitivity processing: filter, then average with the previous iteration
            alpha = core.apply_filter(F, alpha_raw)
            if alpha_prev is not None:
                alpha = 0.5 * (alpha + alpha_prev)
            alpha_prev = alpha.copy()

            # 3g. evolutionary target and update (also done on the last allowed iteration so that
            #     the restart file lets you continue with a larger --max-iter)
            target = core.next_target_fraction(frac, a.vf, a.ert)
            ar = a.ar_max
            if a.ar_max and k_reach >= 0:                  # volume reached: let the pattern settle
                ar = max(a.ar_floor, a.ar_max * a.ar_decay ** (k - k_reach))
            x, info = core.update_design(x, alpha, V, target, ar_max=(ar or None))
            hist["changed"].append(info["changed"])
            row[3], row[7] = target, info["changed"]
            print(f"target {target:.4f} -> next design {info['fraction']:.4f}, changed {info['changed']:.4f}")

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        save_state(x, k + 1)

        if done or last:
            write_ids(p("final_hydrogel_eids.txt"), roi_ids[x_eval])
            print("\nCONVERGED" if done else "\nSTOPPED at --max-iter (not converged; rerun with a larger "
                  "--max-iter to continue)",
                  f"-- final pattern ({int(x_eval.sum())} elements, {frac:.4f} of the design volume) "
                  "written to final_hydrogel_eids.txt; bonemats/subject_mesh_aug.k holds the same design.")
            if best_k >= 0:
                print(f"best simulated design at the target volume: iteration {best_k} "
                      f"(U = {best_U:.6g}) -> best_hydrogel_eids.txt")
            write_consensus(wd, p("consensus_hydrogel_eids.txt"), roi_ids, V, a.vf, k, k_reach, a.consensus,
                            alpha_prev)
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
