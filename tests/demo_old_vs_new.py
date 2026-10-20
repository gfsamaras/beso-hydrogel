"""
demo_old_vs_new.py -- toy comparison on the real femur design region (mock physics, NOT LS-DYNA)

Both variants use the same toy physics (see mock_physics.py), the same start (hydrogel everywhere),
the same filter and the same history averaging.  They differ only in the two things we fixed:

  OLD  : sensitivity = SED_current / x_e  with x_e = 1 (hydrogel) or 0.001 (none),
         volume target = final vf from iteration 0 (the evolutionary target was computed but not used)
  NEW  : sensitivity = augmentation gain (beso_core.augmentation_gain), evolutionary target + admission ratio

Prints, per iteration, the fraction of the hydrogel set kept from the previous iteration and the stored
energy.  Writes demo_results.json for the PDF figure.
"""
import json, os, shutil, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "beso")); sys.path.insert(0, HERE)
import beso_core as core, beso_kfile as kf
from mock_physics import MockSolver

CASE = os.environ["BESO_TEST_CASE"]
wd = tempfile.mkdtemp()
for f in ["F_Mesh_mat_mapped.k", "Parameters.k", "element_ids.txt"]:
    shutil.copy(os.path.join(CASE, f), wd)
os.makedirs(wd + "/bonemats")
for f in ["ELASTIC_MATS.k", "001_Prop_Bone_10node.k"]:
    shutil.copy(os.path.join(CASE, "bonemats", f), wd + "/bonemats")
ms = MockSolver(wd); tab = ms.tab; off1 = ms.off1
mesh = kf.read_mesh(wd + "/F_Mesh_mat_mapped.k"); V_all, cen_all = kf.element_geometry(mesh)
roi = kf.read_id_list(wd + "/element_ids.txt")
order = np.argsort(mesh["eid"]); rows = order[np.searchsorted(mesh["eid"][order], roi)]
bin_all = mesh["pid"] - off1 - 1; bin_roi = bin_all[rows]; V = V_all[rows]; cen = cen_all[rows]
aug_idx, _ = core.augmented_bin_map(tab["ro"], 0.2e-6)
Ep = tab["E"][bin_roi]; Ea = tab["E"][aug_idx[bin_roi]]
F = core.build_filter(cen, V, 5.0)


def evaluate(x):
    b = bin_all.copy(); b[rows] = np.where(x, aug_idx[bin_roi], bin_roi)
    E = tab["E"][b]; compl = np.bincount(ms.col, weights=ms.h / E); sig = ms.delta / compl[ms.col]
    w = sig**2 / (2 * E)
    return float(np.sum(w * V_all)), w[rows], E[rows]


def run(kind, vf=0.10, iters=100):
    x = np.ones(len(roi), bool); prev = None; out = []; k_reach = -1
    for k in range(iters):
        U, w, Ec = evaluate(x); frac = V[x].sum() / V.sum()
        if kind == "old":
            xe = np.where(x, 1.0, 0.001); a = w / xe
        else:
            a = core.augmentation_gain(w, Ec, Ep, Ea)
        a = core.apply_filter(F, a)
        if prev is not None: a = 0.5 * (a + prev)
        prev = a.copy()
        if kind == "old":
            xn, info = core.update_design(x, a, V, vf, ar_max=None)
        else:
            if k_reach < 0 and frac <= vf + 5e-4: k_reach = k
            ar = 0.03 if k_reach < 0 else max(0.002, 0.03 * 0.95 ** (k - k_reach))
            xn, info = core.update_design(x, a, V, core.next_target_fraction(frac, vf, 0.05), ar_max=ar)
        kept = (x & xn).sum() / max(1, x.sum())
        out.append(dict(it=k, U=U, frac=frac, kept=float(kept), changed=float(info["changed"])))
        x = xn
    return out


res = {"old": run("old"), "new": run("new")}
x0 = np.zeros(len(roi), bool); x1 = np.ones(len(roi), bool)
res["U_pristine"] = evaluate(x0)[0]; res["U_all_hydrogel"] = evaluate(x1)[0]
json.dump(res, open(os.path.join(HERE, "demo_results.json"), "w"), indent=1)
for kind in ("old", "new"):
    r = res[kind]
    print(kind, "| iterations 20-40: mean fraction of hydrogel set kept per iteration = %.2f" % np.mean([q["kept"] for q in r[20:40]]),
          "| last: U=%.4f kept=%.2f changed=%.3f" % (r[-1]["U"], r[-1]["kept"], r[-1]["changed"]))
print("U pristine %.4f | all hydrogel %.4f" % (res["U_pristine"], res["U_all_hydrogel"]))
