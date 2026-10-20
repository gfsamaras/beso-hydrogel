#!/usr/bin/env python3
"""
BESO_hydrogel_multiangle.py  --  ONE hydrogel pattern for SEVERAL fall angles
==============================================================================

Same algorithm as BESO_hydrogel.py (read that file and the PDF first), but every
iteration the SAME design is simulated for every fall angle, and the angles are
combined into one objective before the design update:

    x --write--> bonemats/subject_mesh_aug.k in EVERY angle folder
      --LS-DYNA, all angles in parallel (one SLURM job each)--> binout per angle
      --> U_k and the per-element gain alpha_k of every angle k
      --> normalise:  r_k = U_k / U_k(iteration 0)      (fraction of the fully-
                                                         augmented stiffness kept)
      --> combine (beso_core.combine_load_cases):
             --combine sum      J = sum_k w_k r_k          (weighted mean, default)
             --combine softmin  J = 1 - (sum_k w_k (1-r_k)^p)^(1/p)  (smooth worst case)
      --> filter --> history average --> volume target --> new design x

FOLDER LAYOUT (one specimen)
    <root>/                               run everything from here
        BESO_hydrogel_multiangle.py  BESO_hydrogel.py  beso_core.py  beso_kfile.py
        beso_fea.py  submit.sh  run_BESO_multi.sh
        <angle folder 1>/   a complete case folder (RunFemur.dyn, Parameters.k, ...,
        <angle folder 2>/   F_Mesh_mat_mapped.k, element_ids.txt, bonemats/...)
        ...
    All angle folders must have IDENTICAL F_Mesh_mat_mapped.k, element_ids.txt,
    bonemats/ELASTIC_MATS.k and bonemats/001_Prop_Bone_10node.k (only the load /
    FemurTransformation.k may differ) -- this is checked at start-up.

USAGE
    python BESO_hydrogel_multiangle.py --vf 0.10 --angles 15deg 30deg min15deg min30deg --dry-run
    sbatch --export=ALL,VF=0.10,ANGLES="15deg 30deg min15deg min30deg" run_BESO_multi.sh

FILES WRITTEN IN <root>
    history_multi.csv         one row per iteration: J, and r_k, c_k (effective weight), U_k per angle
    opt_eids<k>.txt           hydrogel elements of iteration k
    final_hydrogel_eids.txt   converged (or last) pattern
    best_hydrogel_eids.txt    best simulated design (highest J) at the target volume
    beso_state_multi.npz      restart file
"""

import argparse
import csv
import os
import shutil
import sys
import time
import hashlib

import numpy as np

import beso_core as core
import beso_fea as fea
import beso_kfile as kf
from BESO_hydrogel import G_PER_CM3, lookup, preflight, write_ids, write_consensus


# ---------------------------------------------------------------------------
#  command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_argument_group("load cases")
    m.add_argument("--angles", nargs="+", required=True,
                   help="angle folders (relative to --root), e.g. 15deg 30deg min15deg min30deg")
    m.add_argument("--weights", nargs="+", type=float, default=None,
                   help="importance of each angle, same order as --angles (default: equal). "
                        "Normalised to sum 1, e.g. fall-direction probabilities")
    m.add_argument("--combine", choices=["sum", "softmin"], default="sum",
                   help="sum = weighted mean of the normalised energies (default); "
                        "softmin = smooth worst case (favours the angle that keeps the least stiffness)")
    m.add_argument("--p", type=float, default=16.0,
                   help="exponent of the soft worst case (default 16; larger = closer to the pure worst angle)")
    g = p.add_argument_group("optimisation (same meaning as in BESO_hydrogel.py)")
    g.add_argument("--vf", type=float, required=True)
    g.add_argument("--ert", type=float, default=0.02)
    g.add_argument("--rmin", type=float, default=5.0)
    g.add_argument("--ar-max", type=float, default=0.03)
    g.add_argument("--ar-decay", type=float, default=0.95)
    g.add_argument("--ar-floor", type=float, default=0.002)
    g.add_argument("--delta-rho", type=float, default=0.2)
    g.add_argument("--max-iter", type=int, default=150)
    g.add_argument("--tol-obj", type=float, default=5e-3)
    g.add_argument("--tol-changed", type=float, default=0.005)
    s = p.add_argument_group("solver")
    s.add_argument("--mode", choices=["slurm", "local"], default="slurm",
                   help="slurm: all angles are submitted at once and run in parallel; "
                        "local: the angles are solved one after the other")
    s.add_argument("--solver", default=os.environ.get("LSDYNA_EXE"))
    s.add_argument("--ncpu", type=int, default=8)
    s.add_argument("--slurm-script", default="submit.sh", help="relative to --root")
    f = p.add_argument_group("files (relative to each angle folder)")
    f.add_argument("--root", default=".")
    f.add_argument("--mesh", default="F_Mesh_mat_mapped.k")
    f.add_argument("--design-ids", default="element_ids.txt")
    f.add_argument("--mats", default="bonemats/ELASTIC_MATS.k")
    f.add_argument("--props", default="bonemats/001_Prop_Bone_10node.k")
    f.add_argument("--params", default="Parameters.k")
    f.add_argument("--out-mesh", default="bonemats/subject_mesh_aug.k")
    r = p.add_argument_group("run control")
    r.add_argument("--fresh", action="store_true")
    r.add_argument("--dry-run", action="store_true")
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
                   help="on restart, reuse the LS-DYNA results already in the angle folders if they were computed "
                        "(normal termination) for exactly the current design; only angles without one are solved")
    a = p.parse_args(argv)
    if a.weights is not None and len(a.weights) != len(a.angles):
        p.error("--weights needs one value per angle folder")
    if a.weights is not None and (min(a.weights) < 0 or sum(a.weights) <= 0):
        p.error("--weights must be non-negative and not all zero")
    if len(set(a.angles)) != len(a.angles):
        p.error("an angle folder is listed twice")
    return a


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_same_model(a, dirs):
    """The design must mean the same thing in every angle folder."""
    for name in (a.mesh, a.design_ids, a.mats, a.props):
        sums = {d: md5(os.path.join(d, name)) for d in dirs}
        if len(set(sums.values())) > 1:
            listing = "\n  ".join(f"{os.path.basename(d)}: {s[:8]}" for d, s in sums.items())
            raise RuntimeError(f"'{name}' differs between the angle folders -- the same design cannot be "
                               f"applied to all of them:\n  {listing}")
    offs = {kf.read_off1(os.path.join(d, a.params)) for d in dirs}
    if len(offs) > 1:
        raise RuntimeError(f"'I off1' differs between the angle folders: {sorted(offs)}")


# ---------------------------------------------------------------------------
#  main
# ---------------------------------------------------------------------------
def main(argv=None, fea_hooks=None):
    """`fea_hooks` (tests only): dict with `run(cfg, workdir)` and `read(binout_path, tend)`."""
    a = parse_args(argv)
    root = os.path.abspath(a.root)
    dirs = [os.path.join(root, d) for d in a.angles]
    names = [os.path.basename(os.path.normpath(d)) for d in a.angles]
    K = len(dirs)
    weights = np.ones(K) if a.weights is None else np.asarray(a.weights, float)
    weights = weights / weights.sum()
    run_hook = (fea_hooks or {}).get("run")
    read_elout = (fea_hooks or {}).get("read", lambda path, tend: fea.read_elout(path, tend, t_eval=a.t_eval, t_window=a.t_window))

    a.slurm_script = os.path.abspath(os.path.join(root, a.slurm_script))
    for d in dirs:                                   # same checks as the single-angle driver, per folder
        if not os.path.isdir(d):
            raise FileNotFoundError(f"angle folder {d} not found")
        preflight(a, d)
        for name, val in (("TEND", a.tend), ("TINT", a.tint)):
            if val is not None:
                kf.set_parameter(os.path.join(d, a.params), name, val)
    if a.tend is not None or a.tint is not None:
        print(f"Parameters.k of every angle folder: TEND = {a.tend}, TINT = {a.tint}")
    check_same_model(a, dirs)
    print(f"{K} load cases: " + ", ".join(f"{n} (w={w:.3f})" for n, w in zip(names, weights))
          + f" | combine = {a.combine}" + (f" (p={a.p:g})" if a.combine == "softmin" else ""))

    # ---- 1. static model data (identical in all folders: read from the first) ----
    base = dirs[0]

    def pb(name):
        return os.path.join(base, name)

    off1 = kf.read_off1(pb(a.params))
    tends = [kf.read_tend(os.path.join(d, a.params)) for d in dirs]
    if a.t_window is not None:
        if a.t_eval is not None:
            raise ValueError("use either --t-eval or --t-window, not both")
        if any(t is not None and a.t_window[1] > t + 1e-9 for t in tends):
            raise ValueError(f"--t-window ends at {a.t_window[1]:g} after TEND of some angle folder (use --tend)")
        print(f"stresses averaged over the output states in t = {a.t_window[0]:g}-{a.t_window[1]:g}")
    tab = kf.build_bin_tables(pb(a.mats), pb(a.props))
    nb = len(tab["bin_id"])
    if not np.array_equal(tab["bin_id"], np.arange(1, nb + 1)):
        raise ValueError("bone bins are not numbered 1..N without gaps")
    ro, E_tab, nu_tab = tab["ro"], tab["E"], tab["pr"]
    if np.all(nu_tab == 0):
        print("NOTE: Poisson's ratio is blank (=0, as in the solver) for all bone bins in", a.mats)

    mesh = kf.read_mesh(pb(a.mesh))
    V_all, cen_all = kf.element_geometry(mesh)
    m_order = np.argsort(mesh["eid"])
    m_sorted = mesh["eid"][m_order]
    bin_all = mesh["pid"] - off1 - 1
    if bin_all.min() < 0 or bin_all.max() >= nb:
        raise ValueError("element PIDs are outside off1+1..off1+%d -- check 'I off1' in Parameters.k" % nb)

    roi_ids = kf.read_id_list(pb(a.design_ids))
    roi_rows = lookup(m_sorted, m_order, roi_ids)
    bin_roi = bin_all[roi_rows]
    V = V_all[roi_rows]
    cen = cen_all[roi_rows]

    delta = a.delta_rho * G_PER_CM3
    aug_idx, clamped = core.augmented_bin_map(ro, delta)
    E_p = E_tab[bin_roi]
    E_a = E_tab[aug_idx[bin_roi]]
    print(f"design region: {len(roi_ids)} elements, {V.sum():.0f} mm^3 | hydrogel: +{a.delta_rho} g/cm^3 | "
          f"{int(clamped[bin_roi].sum())} elements clamped | median E factor {np.median(E_a / E_p):.2f}")

    t0 = time.time()
    F = core.build_filter(cen, V, a.rmin)
    print(f"filter built in {time.time() - t0:.1f} s ({F[0].size} neighbour pairs)")

    # ---- 2. state ------------------------------------------------------------
    state_path = os.path.join(root, "beso_state_multi.npz")
    hist = dict(obj=[], frac=[], changed=[])
    U_ref = None
    if os.path.exists(state_path) and not a.fresh:
        s = np.load(state_path, allow_pickle=False)
        if len(s["x"]) != len(roi_ids):
            raise RuntimeError("beso_state_multi.npz does not match the design region: use --fresh")
        if list(s["names"]) != names:
            raise RuntimeError(f"beso_state_multi.npz was made for the angles {list(s['names'])}, "
                               f"not {names}: use the same --angles (same order) or --fresh")
        x = s["x"].astype(bool)
        alpha_prev = s["alpha_prev"] if s["alpha_prev"].size else None
        U_ref = s["U_ref"] if s["U_ref"].size else None
        k0 = int(s["k"])
        hist = dict(obj=list(s["h_obj"]), frac=list(s["h_frac"]), changed=list(s["h_changed"]))
        k_reach, best_J, best_k = int(s["k_reach"]), float(s["best_J"]), int(s["best_k"])
        print(f"resuming at iteration {k0} from beso_state_multi.npz")
        new_csv = False
    else:
        x = np.ones(len(roi_ids), dtype=bool)
        alpha_prev, k0, new_csv = None, 0, True
        k_reach, best_J, best_k = -1, -np.inf, -1

    csv_path = os.path.join(root, "history_multi.csv")
    cols = (["iter", "fraction", "target_next", "J"] + [f"r_{n}" for n in names] + [f"c_{n}" for n in names]
            + [f"U_{n}" for n in names] + ["changed", "n_hydrogel", "wall_s"])
    if new_csv:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(cols)

    def save_state(x_next, k_next):
        np.savez(state_path, x=x_next, alpha_prev=np.array([]) if alpha_prev is None else alpha_prev,
                 U_ref=np.array([]) if U_ref is None else U_ref, names=np.array(names), k=k_next,
                 h_obj=hist["obj"], h_frac=hist["frac"], h_changed=hist["changed"],
                 k_reach=k_reach, best_J=best_J, best_k=best_k)

    def evaluate(d, tend):
        """Read one angle's results -> (U, alpha_raw) for the current design x."""
        ids, sig, _ = read_elout(os.path.join(d, "binout"), tend)
        rows = lookup(m_sorted, m_order, ids)
        bin_cur_all = bin_all.copy()
        bin_cur_all[roi_rows] = np.where(x, aug_idx[bin_roi], bin_roi)
        b_cur = bin_cur_all[rows]
        w = core.strain_energy_density(sig, E_tab[b_cur], nu_tab[b_cur])
        U = float(np.sum(w * V_all[rows]))
        id_order = np.argsort(ids)
        try:
            pos = lookup(ids[id_order], id_order, roi_ids)
        except KeyError:
            raise RuntimeError(f"{d}: some design-region elements are missing from elout: extend the solid "
                               "set in Result_set.k to cover them") from None
        return U, core.augmentation_gain(w[pos], E_tab[b_cur[pos]], E_p, E_a)

    def solve_all(skip=()):
        todo = [(d, n) for d, n in zip(dirs, names) if d not in skip]
        if run_hook is not None:                     # tests
            for d, n in todo:
                run_hook({}, d)
            return
        if a.mode == "local":                        # workstation: one after the other
            for d, n in todo:
                fea.run_fea(dict(mode="local", solver=a.solver, ncpu=a.ncpu, model="RunFemur.dyn"), d)
            return
        for attempt in range(fea.RETRIES + 1):       # cluster: submit all, then wait for all
            procs = []
            for d, n in todo:
                cfg = dict(mode="slurm", slurm_script=a.slurm_script, job_name=f"beso_{n}")
                procs.append((d, n) + fea.launch_fea(cfg, d))
            errors, failed = [], []
            for d, n, proc, cmd in procs:
                try:
                    fea.wait_fea(proc, cmd, d)
                except RuntimeError as e:
                    errors.append(f"[{n}] {e}"); failed.append((d, n))
            if not errors:
                return
            if attempt == fea.RETRIES:
                raise RuntimeError("solver failed for " + str(len(errors)) + " angle(s):\n" + "\n".join(errors))
            for d, n in failed:
                fea.keep_failed_logs(d, attempt + 1)
            print(f"solver attempt {attempt + 1} failed for {[n for _, n in failed]}; resubmitting only these "
                  f"in {fea.RETRY_WAIT:.0f} s", flush=True)
            time.sleep(fea.RETRY_WAIT)
            todo = failed

    # ---- 3. optimisation loop ----------------------------------------------
    for k in range(k0, a.max_iter):
        tic = time.time()
        print(f"\n===== iteration {k} =====", flush=True)

        # 3a. the SAME mesh file in every angle folder
        pid_roi = core.design_to_pids(x, off1, bin_roi, aug_idx)
        pid_map = dict(zip(roi_ids.tolist(), pid_roi.tolist()))
        tmp = os.path.join(root, ".design_mesh.k")
        kf.write_mesh_with_pids(pb(a.mesh), tmp, pid_map)
        allow = a.reuse_results and k == k0 and not a.dry_run
        reused = [d for d in dirs
                  if fea.prepare_mesh_or_reuse(lambda path: shutil.copyfile(tmp, path),
                                               os.path.join(d, a.out_mesh), d, allow)]
        os.remove(tmp)
        if reused:
            print("reusing the existing LS-DYNA result (same design, normal termination) for: "
                  + ", ".join(os.path.basename(d) for d in reused))
        write_ids(os.path.join(root, f"opt_eids{k}.txt"), roi_ids[x])
        frac = V[x].sum() / V.sum()
        if a.dry_run:
            print(f"dry run: iteration-0 mesh written to {a.out_mesh} in all {K} angle folders; "
                  f"hydrogel fraction {frac:.3f}; stopping.")
            return 0

        # 3b. all angles
        solve_all(skip=reused)
        res = [evaluate(d, t) for d, t in zip(dirs, tends)]
        if a.discard_binout:
            for d in dirs:
                if os.path.exists(os.path.join(d, "binout")):
                    os.remove(os.path.join(d, "binout"))
        U = np.array([r[0] for r in res])
        alphas = np.array([r[1] for r in res])
        if U_ref is None:                            # iteration 0 of a fresh run = fully augmented
            U_ref = U.copy()

        # 3c. one objective, one sensitivity
        J, alpha_raw, c = core.combine_load_cases(U, U_ref, alphas, weights, a.combine, a.p)
        r = U / U_ref
        hist["obj"].append(J)
        hist["frac"].append(frac)
        if k_reach < 0 and abs(frac - a.vf) <= 5e-4:
            k_reach = k
        if abs(frac - a.vf) <= 5e-4 and J > best_J:
            best_J, best_k = J, k
            write_ids(os.path.join(root, "best_hydrogel_eids.txt"), roi_ids[x])
        print(f"hydrogel fraction {frac:.4f} | J = {J:.6f} | "
              + "  ".join(f"{n}: r={ri:.4f} c={ci:.3f}" for n, ri, ci in zip(names, r, c)))

        done = core.converged(hist["obj"], hist["frac"], a.vf, tol_obj=a.tol_obj,
                              history_changed=hist["changed"], tol_changed=a.tol_changed)
        last = (k == a.max_iter - 1)
        row = ([k, frac, "", J] + r.tolist() + c.tolist() + U.tolist() + ["", int(x.sum()), 0.0])
        x_eval = x

        if not done:
            alpha = core.apply_filter(F, alpha_raw)
            if alpha_prev is not None:
                alpha = 0.5 * (alpha + alpha_prev)
            alpha_prev = alpha.copy()
            target = core.next_target_fraction(frac, a.vf, a.ert)
            ar = a.ar_max
            if a.ar_max and k_reach >= 0:
                ar = max(a.ar_floor, a.ar_max * a.ar_decay ** (k - k_reach))
            x, info = core.update_design(x, alpha, V, target, ar_max=(ar or None))
            hist["changed"].append(info["changed"])
            row[2], row[-3] = target, info["changed"]
            print(f"target {target:.4f} -> next design {info['fraction']:.4f}, changed {info['changed']:.4f}")

        row[-1] = round(time.time() - tic, 1)
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        save_state(x, k + 1)

        if done or last:
            write_ids(os.path.join(root, "final_hydrogel_eids.txt"), roi_ids[x_eval])
            print("\nCONVERGED" if done else "\nSTOPPED at --max-iter (not converged; rerun with a larger "
                  "--max-iter to continue)",
                  f"-- final pattern ({int(x_eval.sum())} elements, {frac:.4f} of the design volume) "
                  "written to final_hydrogel_eids.txt")
            if best_k >= 0:
                print(f"best simulated design at the target volume: iteration {best_k} (J = {best_J:.6f}) "
                      "-> best_hydrogel_eids.txt")
            write_consensus(root, os.path.join(root, "consensus_hydrogel_eids.txt"), roi_ids, V, a.vf, k, k_reach,
                            a.consensus, alpha_prev)
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
