"""
mock_physics.py -- a cheap stand-in for LS-DYNA used ONLY by the tests/demo.

Every element belongs to a "column" (cell of the x-y plane); the elements of a
column act as springs IN SERIES, the columns act IN PARALLEL, and every column
is compressed by the same prescribed displacement.  This reproduces the two
features that matter for testing the optimiser:
  * displacement control (we maximise stored energy at a fixed displacement),
  * coupling: stiffening one element lowers the strain in it and raises the
    stress in its column, so the optimiser has to "see" interactions.
It is NOT a model of the femur.
"""
import os
import numpy as np
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "beso"))
import beso_kfile as kf


class MockSolver:
    def __init__(self, workdir, cell=6.0, delta=1.0, angle_deg=0.0):
        self.wd = workdir
        off1 = kf.read_off1(os.path.join(workdir, "Parameters.k"))
        self.off1 = off1
        self.tab = kf.build_bin_tables(os.path.join(workdir, "bonemats/ELASTIC_MATS.k"),
                                       os.path.join(workdir, "bonemats/001_Prop_Bone_10node.k"))
        mesh = kf.read_mesh(os.path.join(workdir, "F_Mesh_mat_mapped.k"))
        V, cen = kf.element_geometry(mesh)
        self.eid, self.V = mesh["eid"], V
        self.h = V ** (1 / 3)
        # load direction tilted by `angle_deg` about the x axis (used to mimic fall angles):
        # the columns are formed perpendicular to the tilted axis
        t = np.radians(angle_deg)
        R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        cen = cen @ R.T
        ij = np.floor(cen[:, :2] / cell).astype(np.int64)
        _, self.col = np.unique(ij[:, 0] * 100003 + ij[:, 1], return_inverse=True)
        self.delta = delta

    def run(self, cfg, workdir):          # the "solver" does nothing; stresses are computed on read
        pass

    def read(self, binout_path, tend):
        cur = kf.read_mesh(os.path.join(self.wd, "bonemats/subject_mesh_aug.k"))
        assert np.array_equal(cur["eid"], self.eid)
        E = self.tab["E"][cur["pid"] - self.off1 - 1]
        compl = np.bincount(self.col, weights=self.h / E)           # series compliance per column
        sigma = self.delta / compl[self.col]                        # same stress along a column
        sig = np.zeros((len(E), 6))
        sig[:, 2] = sigma
        return self.eid, sig, tend

    def hooks(self):
        return dict(run=self.run, read=self.read, ext_work=lambda p: float("nan"))
