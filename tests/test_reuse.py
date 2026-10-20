"""--reuse-results: a finished solve for the same design is reused once after a restart, never otherwise."""
import os, sys, time, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "beso"), HERE]
CASE = os.environ.get("BESO_TEST_CASE")
NORMAL = " N o r m a l    t e r m i n a t i o n\n"


def _fake_result(d):
    time.sleep(0.05)
    open(os.path.join(d, "messag"), "w").write(NORMAL)
    open(os.path.join(d, "binout"), "w").write("x")


def test_single_reuse():
    if not CASE: return
    import BESO_hydrogel as B
    from mock_physics import MockSolver
    from test_beso import _case_files
    wd = tempfile.mkdtemp(); _case_files(wd); ms = MockSolver(wd)
    B.main(["--workdir", wd, "--vf", "0.1", "--dry-run", "--fresh"])          # iteration-0 mesh, as a crashed run leaves it
    _fake_result(wd)
    calls = []
    hooks = dict(run=lambda cfg, w: calls.append(1), read=ms.read, ext_work=lambda p: float("nan"))
    B.main(["--workdir", wd, "--vf", "0.1", "--max-iter", "2", "--reuse-results", "--fresh"], fea_hooks=hooks)
    assert len(calls) == 1, calls            # iteration 0 reused, iteration 1 solved
    # different design in the folder -> no reuse
    wd2 = tempfile.mkdtemp(); _case_files(wd2); ms2 = MockSolver(wd2)
    B.main(["--workdir", wd2, "--vf", "0.1", "--dry-run", "--fresh"])
    p = os.path.join(wd2, "bonemats/subject_mesh_aug.k"); open(p, "a").write("$\n")
    _fake_result(wd2); calls.clear()
    hooks2 = dict(run=lambda cfg, w: calls.append(1), read=ms2.read, ext_work=lambda p: float("nan"))
    B.main(["--workdir", wd2, "--vf", "0.1", "--max-iter", "1", "--reuse-results", "--fresh"], fea_hooks=hooks2)
    assert len(calls) == 1
    # binout OLDER than the mesh -> no reuse
    wd3 = tempfile.mkdtemp(); _case_files(wd3); ms3 = MockSolver(wd3)
    _fake_result(wd3); time.sleep(0.05)
    B.main(["--workdir", wd3, "--vf", "0.1", "--dry-run", "--fresh"]); calls.clear()
    hooks3 = dict(run=lambda cfg, w: calls.append(1), read=ms3.read, ext_work=lambda p: float("nan"))
    B.main(["--workdir", wd3, "--vf", "0.1", "--max-iter", "1", "--reuse-results", "--fresh"], fea_hooks=hooks3)
    assert len(calls) == 1


def test_multi_reuse_partial():
    if not CASE: return
    import BESO_hydrogel_multiangle as M
    from test_multiangle import _root, MultiMock
    names = ["a_min30", "a_0", "a_30"]
    root = _root(names); mm = MultiMock(root, {"a_min30": -30.0, "a_0": 0.0, "a_30": 30.0})
    M.main(["--root", root, "--angles", *names, "--vf", "0.1", "--dry-run", "--fresh"])
    for n in names[:2]:                      # two angles finished, the third did not
        _fake_result(os.path.join(root, n))
    solved = []
    h = mm.hooks(); h["run"] = lambda cfg, d: solved.append(os.path.basename(d))
    M.main(["--root", root, "--angles", *names, "--vf", "0.1", "--max-iter", "2", "--reuse-results", "--fresh"],
           fea_hooks=h)
    assert solved == ["a_30", "a_min30", "a_0", "a_30"], solved   # it0: only a_30 solved; it1: all


if __name__ == "__main__":
    test_single_reuse(); print("ok test_single_reuse")
    test_multi_reuse_partial(); print("ok test_multi_reuse_partial")
