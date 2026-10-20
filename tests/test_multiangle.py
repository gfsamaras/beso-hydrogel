"""
Tests of the multi-angle extension.   Run:  bash run_tests.sh   (or BESO_TEST_CASE=<case folder> python tests/test_multiangle.py)

The mock solver of mock_physics.py is used with a different load direction
(`angle_deg`) per angle folder, so each "fall angle" prefers a different pattern.
"""
import csv, os, shutil, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "beso"))
sys.path.insert(0, HERE)
import beso_core as core
import beso_kfile as kf

CASE = os.environ.get("BESO_TEST_CASE")
MOCK_ANGLES = {"a_min30": -30.0, "a_0": 0.0, "a_30": 30.0}


# ---------------- combine_load_cases ----------------
def test_sum_is_weighted_mean_and_gradient():
    rng = np.random.default_rng(5)
    U, Ur = rng.uniform(1, 5, 3), rng.uniform(1, 5, 3)
    al = rng.normal(size=(3, 40))
    w = np.array([1.0, 2.0, 1.0])
    J, a, c = core.combine_load_cases(U, Ur, al, w, "sum")
    assert abs(J - np.sum(w / 4 * U / Ur)) < 1e-14
    assert np.allclose(a, (w / 4 / Ur) @ al)


def test_softmin_chain_rule_and_limit():
    rng = np.random.default_rng(6)
    Ur = rng.uniform(1, 5, 4)
    U = Ur * rng.uniform(0.80, 0.99, 4)          # every angle lost some stiffness
    w = rng.uniform(0.5, 1, 4)
    # dJ/dU_k by finite differences == c_k / Ur_k  (that is what multiplies alpha_k)
    J, _, c = core.combine_load_cases(U, Ur, np.eye(4), w, "softmin", p=8)
    for k in range(4):
        h = 1e-7 * U[k]
        Up = U.copy(); Up[k] += h
        Jp, _, _ = core.combine_load_cases(Up, Ur, np.eye(4), w, "softmin", p=8)
        assert abs((Jp - J) / h - c[k] / Ur[k]) < 1e-5 * abs(c[k] / Ur[k]) + 1e-9
    # large p -> min of the normalised energies; equal r -> J = r; iteration 0 (r = 1) -> plain weights
    Jbig, _, _ = core.combine_load_cases(U, Ur, np.eye(4), w, "softmin", p=400)
    assert abs(Jbig - np.min(U / Ur)) < 0.01 * (1 - np.min(U / Ur))
    J0, _, c0 = core.combine_load_cases(Ur, Ur, np.eye(4), w, "softmin")
    assert J0 == 1.0 and np.allclose(c0, w / w.sum())
    J1, _, c1 = core.combine_load_cases(np.full(3, 0.9), np.ones(3), np.eye(3), np.ones(3), "softmin")
    assert abs(J1 - 0.9) < 1e-12
    # the worst-off angle gets the largest effective weight
    J2, _, c2 = core.combine_load_cases(np.array([0.5, 0.9, 0.9]), np.ones(3), np.eye(3), np.ones(3), "softmin")
    assert c2[0] > c2[1] and abs(c2[1] - c2[2]) < 1e-12


# ---------------- driver on mock physics ----------------
def _angle_folder(wd):
    os.makedirs(os.path.join(wd, "bonemats"), exist_ok=True)
    for f in ["F_Mesh_mat_mapped.k", "Parameters.k", "element_ids.txt", "FemurTransformation.k", "RunFemur.dyn"]:
        shutil.copy(os.path.join(CASE, f), wd)
    for f in ["ELASTIC_MATS.k", "001_Prop_Bone_10node.k"]:
        shutil.copy(os.path.join(CASE, "bonemats", f), os.path.join(wd, "bonemats"))


def _root(names):
    root = tempfile.mkdtemp()
    for n in names:
        _angle_folder(os.path.join(root, n))
    open(os.path.join(root, "submit.sh"), "w").write("#!/bin/bash\n")
    return root


class MultiMock:
    """Dispatches the mock solver by angle folder."""
    def __init__(self, root, angles):
        from mock_physics import MockSolver
        self.s = {os.path.join(root, n): MockSolver(os.path.join(root, n), angle_deg=t) for n, t in angles.items()}

    def hooks(self):
        return dict(run=lambda cfg, wd: None,
                    read=lambda path, tend: self.s[os.path.dirname(path)].read(path, tend))


def _eval_design(root, angles, eids):
    """Normalised energy r_k of a given pattern for every mock angle (U_ref = fully augmented)."""
    from mock_physics import MockSolver
    first = os.path.join(root, next(iter(angles)))
    mesh = kf.read_mesh(os.path.join(first, "F_Mesh_mat_mapped.k"))
    off1 = kf.read_off1(os.path.join(first, "Parameters.k"))
    tab = kf.build_bin_tables(os.path.join(first, "bonemats/ELASTIC_MATS.k"),
                              os.path.join(first, "bonemats/001_Prop_Bone_10node.k"))
    roi = kf.read_id_list(os.path.join(first, "element_ids.txt"))
    aug, _ = core.augmented_bin_map(tab["ro"], 0.2e-6)
    V, _ = kf.element_geometry(mesh)
    out = {}
    for n, t in angles.items():
        d = os.path.join(root, n)
        ms = MockSolver(d, angle_deg=t)
        res = []
        for sel in (roi, eids):                       # fully augmented, then the pattern
            b = mesh["pid"] - off1 - 1
            m = np.isin(mesh["eid"], sel)
            b[m] = aug[b[m]]
            kf.write_mesh_with_pids(os.path.join(d, "F_Mesh_mat_mapped.k"), os.path.join(d, "bonemats/subject_mesh_aug.k"),
                                    dict(zip(mesh["eid"][m].tolist(), (off1 + b[m] + 1).tolist())))
            ids, sig, _ = ms.read(None, None)
            E = tab["E"][b]
            res.append(np.sum(core.strain_energy_density(sig, E, np.zeros_like(E)) * V))
        out[n] = res[1] / res[0]
    return out


def test_multiangle_loop_converges_and_beats_single_angle_designs():
    if not CASE: return
    import BESO_hydrogel_multiangle as M, BESO_hydrogel as B
    from mock_physics import MockSolver
    names = list(MOCK_ANGLES)
    root = _root(names)
    M.main(["--root", root, "--angles", *names, "--vf", "0.10", "--ert", "0.05", "--fresh"],
           fea_hooks=MultiMock(root, MOCK_ANGLES).hooks())
    rows = list(csv.DictReader(open(os.path.join(root, "history_multi.csv"))))
    assert abs(float(rows[-1]["fraction"]) - 0.10) < 5e-4 and len(rows) < 150
    assert all(abs(float(rows[0][f"r_{n}"]) - 1) < 1e-12 for n in names)     # normalised at iteration 0
    multi = open(os.path.join(root, "final_hydrogel_eids.txt")).read().split()

    # single-angle optimum of every angle, evaluated on ALL angles
    designs = {"multi": [int(i) for i in multi]}
    for n, t in MOCK_ANGLES.items():
        wd = tempfile.mkdtemp(); _angle_folder(wd)
        open(os.path.join(wd, "submit.sh"), "w").write("#!/bin/bash\n")
        B.main(["--workdir", wd, "--vf", "0.10", "--ert", "0.05", "--fresh"],
               fea_hooks=MockSolver(wd, angle_deg=t).hooks())
        designs[f"single_{n}"] = [int(i) for i in open(os.path.join(wd, "final_hydrogel_eids.txt")).read().split()]
    table = {k: _eval_design(root, MOCK_ANGLES, v) for k, v in designs.items()}
    mean = {k: np.mean(list(v.values())) for k, v in table.items()}
    worst = {k: np.min(list(v.values())) for k, v in table.items()}
    for k in table:
        print(f"  {k:16s} " + "  ".join(f"{n}={table[k][n]:.4f}" for n in names)
              + f"   mean={mean[k]:.4f} worst={worst[k]:.4f}")
    # the multi-angle design must be (essentially) at least as good on average as every single-angle design
    assert mean["multi"] >= max(v for k, v in mean.items() if k != "multi") - 2e-3
    globals()["_TABLE"] = table


def test_softmin_improves_the_worst_angle():
    if not CASE: return
    import BESO_hydrogel_multiangle as M
    names = list(MOCK_ANGLES)
    w = {}
    for comb in ("sum", "softmin"):
        root = _root(names)
        M.main(["--root", root, "--angles", *names, "--vf", "0.10", "--ert", "0.05", "--combine", comb,
                "--fresh"], fea_hooks=MultiMock(root, MOCK_ANGLES).hooks())
        eids = [int(i) for i in open(os.path.join(root, "final_hydrogel_eids.txt")).read().split()]
        r = _eval_design(root, MOCK_ANGLES, eids)
        w[comb] = min(r.values())
        print(f"  {comb:8s} worst-angle r = {w[comb]:.4f}   " + "  ".join(f"{n}={v:.4f}" for n, v in r.items()))
    assert w["softmin"] >= w["sum"] - 1e-4


def test_restart_multi():
    if not CASE: return
    import BESO_hydrogel_multiangle as M
    names = list(MOCK_ANGLES)
    res = {}
    for tag, plan in (("full", [150]), ("split", [9, 150])):
        root = _root(names); mm = MultiMock(root, MOCK_ANGLES)
        for i, mi in enumerate(plan):
            M.main(["--root", root, "--angles", *names, "--vf", "0.10", "--ert", "0.05", "--max-iter", str(mi)]
                   + (["--fresh"] if i == 0 else []), fea_hooks=mm.hooks())
        res[tag] = (open(os.path.join(root, "final_hydrogel_eids.txt")).read(),
                    [r["J"] for r in csv.DictReader(open(os.path.join(root, "history_multi.csv")))])
    assert res["full"] == res["split"]


def test_rejects_folders_with_different_design_region():
    if not CASE: return
    import BESO_hydrogel_multiangle as M
    root = _root(["a", "b"])
    p = os.path.join(root, "b", "element_ids.txt")
    lines = open(p).read().splitlines()
    open(p, "w").write("\n".join(lines[:-1]) + "\n")
    try:
        M.main(["--root", root, "--angles", "a", "b", "--vf", "0.1", "--dry-run"]); raise AssertionError
    except RuntimeError as e:
        assert "element_ids.txt" in str(e)


def test_dry_run_writes_mesh_in_every_folder():
    if not CASE: return
    import BESO_hydrogel_multiangle as M
    root = _root(["a", "b", "c"])
    M.main(["--root", root, "--angles", "a", "b", "c", "--vf", "0.1", "--dry-run"])
    s = {open(os.path.join(root, n, "bonemats/subject_mesh_aug.k"), "rb").read() for n in "abc"}
    assert len(s) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok  ", name, flush=True)
