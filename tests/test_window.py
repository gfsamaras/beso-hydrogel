"""Tests for the noise fixes: stress averaging over a time window, Parameters.k editing, consensus design."""
import os, sys, types, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "beso"))

T = np.round(np.arange(0, 4.51, 0.25), 2)
N = 50
rng = np.random.default_rng(0)
BASE = rng.normal(size=(N, 6))


class FakeBinout:
    def __init__(self, path):
        pass

    def read(self, *k):
        if k == ("elout", "solid", "time"):
            return T
        if k == ("elout", "solid", "ids"):
            return np.tile(np.arange(1, N + 1), (len(T), 1))
        if k[:2] == ("elout", "solid"):
            j = ["sig_xx", "sig_yy", "sig_zz", "sig_xy", "sig_yz", "sig_zx"].index(k[2])
            # quasi-static part grows with t, plus an oscillation of +-30 % (period 0.5)
            return np.array([BASE[:, j] * t * (1 + 0.3 * np.sin(2 * np.pi * t / 0.5)) for t in T])
        if k == ("glstat", "time"):
            return T
        if k == ("glstat", "external_work"):
            return T ** 2
        raise KeyError(k)


lasso = types.ModuleType("lasso"); dyna = types.ModuleType("lasso.dyna"); dyna.Binout = FakeBinout
lasso.dyna = dyna; sys.modules["lasso"] = lasso; sys.modules["lasso.dyna"] = dyna
import beso_fea as fea, beso_kfile as kf, beso_core as core

# window average removes the oscillation: states 3.5,3.75,4.0,4.25,4.5 -> sin terms average to ~0
ids, sig, t = fea.read_elout("x", t_window=(3.5, 4.5))
assert len(ids) == N and abs(t - 4.0) < 1e-9
expected = BASE * np.mean([tt * (1 + 0.3 * np.sin(2 * np.pi * tt / 0.5)) for tt in T[(T >= 3.5) & (T <= 4.5)]])
assert np.allclose(sig, expected)
# a single state is off by the oscillation, the average is close to the quasi-static value 4.0*BASE
single = fea.read_elout("x", t_eval=3.25)[1]
err_single = np.abs(single / (3.25 * BASE) - 1).max()
err_window = np.abs(sig / (4.0 * BASE) - 1).max()
assert err_window < err_single, (err_window, err_single)
# too few states in the window -> clear error
try:
    fea.read_elout("x", t_window=(4.4, 4.5)); raise AssertionError("expected an error")
except RuntimeError as e:
    assert "window" in str(e)
assert abs(fea.read_ext_work("x", t_window=(3.5, 4.5)) - np.mean(T[(T >= 3.5) & (T <= 4.5)] ** 2)) < 1e-12

# Parameters.k editing keeps the fixed columns and the other lines
d = tempfile.mkdtemp(); pk = os.path.join(d, "Parameters.k")
open(pk, "w", newline="").write("*KEYWORD\r\n*PARAMETER\r\nR TEND           3.0\r\nR TINT           1.0\r\nI off1      10000000\r\n*END\r\n")
kf.set_parameter(pk, "TEND", 4.5); kf.set_parameter(pk, "TINT", 0.25)
txt = open(pk, newline="").read()
assert "R TEND           4.5\r\n" in txt and "R TINT          0.25\r\n" in txt and "I off1      10000000\r\n" in txt
assert kf.read_tend(pk) == 4.5 and kf.read_off1(pk) == 10000000

# consensus: element 0..9 always in, 10..19 alternate with 20..29 -> keeps the stable core + the more frequent half
V = np.ones(40)
designs = []
for i in range(10):
    x = np.zeros(40, bool); x[:10] = True
    x[10:20] = (i % 3 != 0)          # in 6-7 of 10
    x[20:30] = (i % 3 == 0)          # in 3-4 of 10
    designs.append(x)
xc, freq = core.consensus_design(designs, V, 0.5)
assert xc[:20].all() and not xc[20:].any(), np.where(xc)[0]
print("test_window: all checks passed")
