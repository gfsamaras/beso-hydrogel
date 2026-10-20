"""
Unit + integration tests.   Run:   python -m pytest -q tests      (or:  python tests/test_beso.py)

Integration tests need a case folder: run_tests.sh builds a synthetic one, or point BESO_TEST_CASE at
your own (it must contain
F_Mesh_mat_mapped.k, bonemats/ELASTIC_MATS.k, bonemats/001_Prop_Bone_10node.k,
Parameters.k, element_ids.txt, FemurTransformation.k, RunFemur.dyn).
"""
import os, shutil, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "beso"))
sys.path.insert(0, HERE)
import beso_core as core
import beso_kfile as kf

CASE = os.environ.get("BESO_TEST_CASE")


# ---------------- pure-function tests ----------------
def test_sed_matches_compliance_matrix():
    rng = np.random.default_rng(1)
    sig = rng.normal(size=(50, 6))
    E = rng.uniform(0.1, 20, 50)
    nu = rng.uniform(0.0, 0.45, 50)
    w = core.strain_energy_density(sig, E, nu)
    for i in range(50):                       # explicit eps = S sigma, then 1/2 sigma.eps (tensor shear)
        s = sig[i]
        S = np.array([[1, -nu[i], -nu[i]], [-nu[i], 1, -nu[i]], [-nu[i], -nu[i], 1]]) / E[i]
        eps_n = S @ s[:3]
        eps_s = s[3:] * (1 + nu[i]) / E[i]    # tensor shear strain = tau/(2G)
        ref = 0.5 * (s[:3] @ eps_n) + (s[3:] @ eps_s)
        assert abs(ref - w[i]) < 1e-12 * max(1, abs(ref))


def test_gain_is_symmetric_between_states():
    # same strain: gain computed from the augmented state == from the pristine state
    Ep, Ea, eps = 2.0, 5.0, 0.01
    g_aug = core.augmentation_gain(0.5 * Ea * eps**2, Ea, Ep, Ea)
    g_pri = core.augmentation_gain(0.5 * Ep * eps**2, Ep, Ep, Ea)
    assert abs(g_aug - g_pri) < 1e-15 and abs(g_aug - 0.5 * eps**2 * (Ea - Ep)) < 1e-15


def test_update_respects_volume_and_ranking():
    rng = np.random.default_rng(2)
    V = rng.uniform(1, 10, 500)
    alpha = rng.normal(size=500)
    x0 = np.ones(500, bool)
    x, info = core.update_design(x0, alpha, V, 0.3, ar_max=None)
    assert abs(V[x].sum() / V.sum() - 0.3) < V.max() / V.sum()
    assert alpha[x].min() >= alpha[~x].max()          # everything kept is better than everything dropped


def test_admission_ratio_limits_additions():
    rng = np.random.default_rng(3)
    V = np.ones(1000)
    x = np.zeros(1000, bool); x[:100] = True
    alpha = np.concatenate([np.zeros(100), np.ones(900)])  # strongly prefers the OTHER elements
    xn, info = core.update_design(x, alpha, V, 0.10, ar_max=0.02)
    assert (xn & ~x).sum() <= 20 and abs(xn.sum() - 100) <= 1


def test_schedule():
    f, seq = 1.0, []
    while f > 0.1 + 1e-12:
        f = core.next_target_fraction(f, 0.1, 0.05); seq.append(f)
    assert seq[-1] == 0.1 and all(a >= b for a, b in zip(seq, seq[1:]))


def test_filter_rowsum_and_smoothing():
    rng = np.random.default_rng(4)
    c = rng.uniform(0, 30, (600, 3)); V = rng.uniform(1, 3, 600)
    F = core.build_filter(c, V, 5.0)
    assert np.allclose(np.bincount(F[0], weights=F[2]), 1.0)
    assert np.allclose(core.apply_filter(F, np.full(600, 7.0)), 7.0)       # constants preserved
    for i in rng.choice(600, 30, replace=False):                           # brute-force neighbours
        j = np.where(np.linalg.norm(c - c[i], axis=1) < 5.0)[0]
        assert np.array_equal(np.sort(F[1][F[0] == i]), np.sort(j))


def test_converged_needs_volume_and_flat_objective():
    n = 30
    assert not core.converged([1.0] * n, [0.2] * n, 0.1)                    # volume not reached
    assert core.converged([1.0] * n, [0.1] * n, 0.1)
    assert not core.converged(list(np.linspace(1, 2, n)), [0.1] * n, 0.1)   # objective still moving


# ---------------- real-data tests ----------------
def _case_files(wd):
    for f in ["F_Mesh_mat_mapped.k", "Parameters.k", "element_ids.txt", "FemurTransformation.k", "RunFemur.dyn"]:
        shutil.copy(os.path.join(CASE, f), wd)
    os.makedirs(os.path.join(wd, "bonemats"), exist_ok=True)
    for f in ["ELASTIC_MATS.k", "001_Prop_Bone_10node.k"]:
        shutil.copy(os.path.join(CASE, "bonemats", f), os.path.join(wd, "bonemats"))
    open(os.path.join(wd, "submit.sh"), "w").write("#!/bin/bash\n")


def test_mesh_roundtrip_changes_only_pid_field():
    if not CASE: return
    out = os.path.join(tempfile.mkdtemp(), "m.k")
    mesh = kf.read_mesh(os.path.join(CASE, "F_Mesh_mat_mapped.k"))
    ids = kf.read_id_list(os.path.join(CASE, "element_ids.txt"))
    old = dict(zip(mesh["eid"].tolist(), mesh["pid"].tolist()))
    kf.write_mesh_with_pids(os.path.join(CASE, "F_Mesh_mat_mapped.k"), out, {int(i): old[int(i)] + 1 for i in ids})
    a = open(os.path.join(CASE, "F_Mesh_mat_mapped.k"), newline="").read().split("\n")
    b = open(out, newline="").read().split("\n")
    assert len(a) == len(b)
    d = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(d) == len(ids) and all(a[i][:8] == b[i][:8] and a[i][16:] == b[i][16:] for i in d)
    new = kf.read_mesh(out)
    sel = np.isin(new["eid"], ids)
    assert (new["pid"][sel] == mesh["pid"][sel] + 1).all() and (new["pid"][~sel] == mesh["pid"][~sel]).all()


def test_full_loop_on_mock_physics():
    if not CASE: return
    import BESO_hydrogel as B
    from mock_physics import MockSolver
    wd = tempfile.mkdtemp(); _case_files(wd)
    ms = MockSolver(wd)
    argv = ["--workdir", wd, "--vf", "0.10", "--ert", "0.05", "--ar-max", "0.03", "--max-iter", "150", "--fresh"]
    B.main(argv, fea_hooks=ms.hooks())
    import csv
    rows = list(csv.DictReader(open(os.path.join(wd, "history.csv"))))
    frac = [float(r["fraction"]) for r in rows]
    obj = [float(r["objective"]) for r in rows]
    assert abs(frac[-1] - 0.10) < 5e-4 and os.path.exists(os.path.join(wd, "final_hydrogel_eids.txt"))
    assert len(rows) < 150, "did not converge"
    assert obj[-1] / obj[0] < 1.0              # fully augmented is the upper bound; 10 % must be below it
    # objective should not be worse at the end than right after the target volume was reached
    k = next(i for i, f in enumerate(frac) if f <= 0.1 + 5e-4)
    assert obj[-1] >= obj[k] * 0.999


def test_restart_reproduces_uninterrupted_run():
    if not CASE: return
    import BESO_hydrogel as B, csv
    from mock_physics import MockSolver
    res = {}
    for tag, plan in (("full", [150]), ("split", [12, 150])):
        wd = tempfile.mkdtemp(); _case_files(wd); ms = MockSolver(wd)
        for n, mi in enumerate(plan):
            argv = ["--workdir", wd, "--vf", "0.10", "--ert", "0.05", "--max-iter", str(mi)] + (["--fresh"] if n == 0 else [])
            B.main(argv, fea_hooks=ms.hooks())
        res[tag] = (open(os.path.join(wd, "final_hydrogel_eids.txt")).read(),
                    [r["objective"] for r in csv.DictReader(open(os.path.join(wd, "history.csv")))])
    assert res["full"][0] == res["split"][0] and res["full"][1] == res["split"][1]


def test_dry_run_writes_only_iteration0_mesh():
    if not CASE: return
    import BESO_hydrogel as B
    wd = tempfile.mkdtemp(); _case_files(wd)
    B.main(["--workdir", wd, "--vf", "0.1", "--dry-run", "--fresh"])
    assert os.path.exists(os.path.join(wd, "bonemats/subject_mesh_aug.k"))
    assert not os.path.exists(os.path.join(wd, "history.csv")) or len(open(os.path.join(wd, "history.csv")).read().splitlines()) == 1


def test_preflight_rejects_wrong_include():
    if not CASE: return
    import BESO_hydrogel as B
    wd = tempfile.mkdtemp(); _case_files(wd)
    ft = os.path.join(wd, "FemurTransformation.k")
    open(ft, "w").write(open(ft).read().replace("bonemats/subject_mesh_aug.k", "F_Mesh_mat_mapped.k"))
    try:
        B.main(["--workdir", wd, "--vf", "0.1", "--dry-run"]); raise AssertionError("should have failed")
    except RuntimeError as e:
        assert "subject_mesh_aug.k" in str(e)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok  ", name)
