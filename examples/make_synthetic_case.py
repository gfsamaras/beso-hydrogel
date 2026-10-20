#!/usr/bin/env python3
"""
make_synthetic_case.py  --  build a small, fully synthetic case folder
=====================================================================

    python examples/make_synthetic_case.py examples/synthetic_case [--h 3.0]

Writes a case folder with the file layout the optimiser expects, so that the
unit/integration tests, `--dry-run` and the mock-solver demo can be run without
any specimen data:

    F_Mesh_mat_mapped.k            tet10 mesh, element PID = off1 + density bin
    element_ids.txt                design region (elements allowed to receive hydrogel)
    Parameters.k                   TEND, TINT, off1
    FemurTransformation.k          includes the bone table and bonemats/subject_mesh_aug.k
    RunFemur.dyn                   top-level deck (placeholder, see below)
    bonemats/ELASTIC_MATS.k        500 *MAT_ELASTIC density bins
    bonemats/001_Prop_Bone_10node.k  500 *PART cards (PID = MID = bin) + *SECTION_SOLID

Geometry: a 24 x 24 x 81 mm block ("bone") with a dense 3 mm outer shell
("cortex") around a lower-density core whose density varies along the axis.
The design region is the core of the upper half.

IMPORTANT: this is NOT a femur and NOT a runnable LS-DYNA load case.  RunFemur.dyn
only includes the parameter and material/mesh files; the loading pads, contact,
boundary conditions, control cards and the *DATABASE_ELOUT output set must come
from your own model.  The density-modulus relation below is illustrative only.
"""
import argparse
import os

import numpy as np

NB = 500                       # number of density bins
OFF1 = 10000000                # part-ID offset (I off1 in Parameters.k)
RHO_MAX = 2.0                  # g/cm^3 of the densest bin
G_PER_CM3 = 1.0e-6             # g/cm^3 -> kg/mm^3 (kg-mm-ms unit system, stress in GPa)


def modulus_gpa(rho):
    """Illustrative power law E = 6.85 rho^1.49 GPa (rho in g/cm^3); floor 1 MPa."""
    return np.maximum(6.85 * rho ** 1.49, 1.0e-3)


def bin_of(rho):
    return np.clip(np.rint(rho / RHO_MAX * NB).astype(int), 1, NB)


def structured_tet10(nx, ny, nz, h):
    """Hex grid split into 6 tets per cube, with mid-side nodes. Returns xyz (n,3), conn (m,10)."""
    ii, jj, kk = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    corner_xyz = np.c_[ii.ravel(), jj.ravel(), kk.ravel()].astype(float) * h
    cid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k          # noqa: E731
    # Kuhn subdivision of the unit cube (6 tets sharing the 0-6 diagonal): conforming across cubes
    cube = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    tets = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    conn4 = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = [cid(i + a, j + b, k + c) for a, b, c in cube]
                conn4 += [[v[t] for t in tet] for tet in tets]
    conn4 = np.array(conn4)
    # positive orientation
    p = corner_xyz[conn4]
    s = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
    conn4[s < 0] = conn4[s < 0][:, [0, 2, 1, 3]]
    # mid-side nodes, LS-DYNA tet10 order: 5(1-2) 6(2-3) 7(3-1) 8(1-4) 9(2-4) 10(3-4)
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    mid, xyz = {}, list(corner_xyz)
    conn = np.zeros((len(conn4), 10), dtype=np.int64)
    conn[:, :4] = conn4
    for e, t in enumerate(conn4):
        for m, (a, b) in enumerate(edges):
            key = (min(t[a], t[b]), max(t[a], t[b]))
            if key not in mid:
                mid[key] = len(xyz)
                xyz.append(0.5 * (corner_xyz[t[a]] + corner_xyz[t[b]]))
            conn[e, 4 + m] = mid[key]
    return np.array(xyz), conn


def write_case(out, h=3.0, seed=0):
    rng = np.random.default_rng(seed)
    nx = ny = 8
    nz = 27
    xyz, conn = structured_tet10(nx, ny, nz, h)
    nid = np.arange(1, len(xyz) + 1)
    eid = np.arange(1, len(conn) + 1)
    cen = xyz[conn[:, :4]].mean(axis=1)
    Lx, Lz = nx * h, nz * h

    # density field: shell (cortex) + core with an axial gradient + noise
    d_wall = np.minimum.reduce([cen[:, 0], Lx - cen[:, 0], cen[:, 1], Lx - cen[:, 1]])
    shell = d_wall < h
    rho = 0.25 + 0.35 * (cen[:, 2] / Lz) + 0.05 * rng.standard_normal(len(cen))
    rho[shell] = 1.6 + 0.1 * rng.standard_normal(shell.sum())
    rho = np.clip(rho, 0.05, 1.9)
    pid = OFF1 + bin_of(rho)
    design = (~shell) & (cen[:, 2] > 0.5 * Lz)

    os.makedirs(os.path.join(out, "bonemats"), exist_ok=True)
    with open(os.path.join(out, "F_Mesh_mat_mapped.k"), "w", newline="\n") as f:
        f.write("*KEYWORD\n$ synthetic test mesh written by make_synthetic_case.py (not a femur)\n*NODE\n")
        for n, (x, y, z) in zip(nid, xyz):
            f.write(f"{n:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n")
        f.write("*ELEMENT_SOLID\n")
        for e, p, c in zip(eid, pid, conn):
            f.write(f"{e:8d}{p:8d}\n" + "".join(f"{n:8d}" for n in nid[c]) + "\n")
        f.write("*END\n")
    with open(os.path.join(out, "element_ids.txt"), "w") as f:
        f.write("\n".join(str(e) for e in eid[design]) + "\n")
    with open(os.path.join(out, "Parameters.k"), "w", newline="\n") as f:
        f.write("*KEYWORD\n*PARAMETER\nR TEND           4.5\nR TINT          0.25\n"
                f"I off1      {OFF1:d}\n*END\n")

    rho_b = np.arange(1, NB + 1) / NB * RHO_MAX
    with open(os.path.join(out, "bonemats", "ELASTIC_MATS.k"), "w", newline="\n") as f:
        f.write("*KEYWORD\n$ illustrative density bins: rho = b/500*2 g/cm^3, E = 6.85 rho^1.49 GPa, PR blank\n")
        for b, r in enumerate(rho_b, start=1):
            f.write(f"*MAT_ELASTIC_TITLE\nElastic material {b}\n"
                    f"{b:10d}{r * G_PER_CM3:10.4e}{modulus_gpa(r):10.4g}\n")
        f.write("*END\n")
    with open(os.path.join(out, "bonemats", "001_Prop_Bone_10node.k"), "w", newline="\n") as f:
        f.write("*KEYWORD\n*SECTION_SOLID\n         1        16\n")
        for b in range(1, NB + 1):
            f.write(f"*PART\nBone bin {b}\n{b:10d}{1:10d}{b:10d}\n")
        f.write("*END\n")

    inc = "&off1     " * 7 + "\n&off1     \n" + " " * 49 + "0\n"
    with open(os.path.join(out, "FemurTransformation.k"), "w", newline="\n") as f:
        f.write("*KEYWORD\n$ material tables are included with the part/material ID offset off1\n"
                f"*INCLUDE_TRANSFORM\nbonemats/ELASTIC_MATS.k\n{inc}\n"
                f"*INCLUDE_TRANSFORM\nbonemats/001_Prop_Bone_10node.k\n{inc}\n"
                "$ the optimiser writes the current design to this file every iteration\n"
                "*INCLUDE\nbonemats/subject_mesh_aug.k\n*END\n")
    with open(os.path.join(out, "RunFemur.dyn"), "w", newline="\n") as f:
        f.write("*KEYWORD\n$ PLACEHOLDER deck: add your loading pads, contact, boundary conditions,\n"
                "$ control cards and a *DATABASE_ELOUT / *DATABASE_HISTORY_SOLID_SET covering all elements.\n"
                "*INCLUDE\nParameters.k\nFemurTransformation.k\n*END\n")
    print(f"{out}: {len(nid)} nodes, {len(eid)} tet10 elements, design region {design.sum()} elements")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_case"))
    ap.add_argument("--h", type=float, default=3.0, help="grid spacing in mm (default 3)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    write_case(a.out, a.h, a.seed)
