"""
beso_kfile.py  --  minimal, dependency-free LS-DYNA keyword-file helpers
=========================================================================

WHY THIS FILE EXISTS
--------------------
The original BESO scripts used the in-house `hippy_dyna` package to read the
mesh into memory, edit element part-IDs (PIDs) and write the whole deck back.
That worked, but (i) it needs a package that is not on the cluster by default,
(ii) it re-writes the *whole* 18 MB mesh through a parser/serialiser, and
(iii) the in-memory mesh was *modified cumulatively* from one iteration to the
next (the root cause of the "bone keeps getting softer" bug).

Here we do the opposite: the pristine mesh file is only ever READ, and each
iteration we STREAM it line-by-line to `bonemats/subject_mesh_aug.k`, changing
nothing except the 8-character PID field of the design-region elements.
Everything else (node cards, connectivity, CRLF line endings) is copied
byte-for-byte.  The element's property state is therefore a pure function of
the current design -- there is no hidden memory.

ONLY THE FIXED-WIDTH (8-character field) FORMAT IS SUPPORTED, because that is
what the femur meshes use (`*NODE`: I8,3E16,2I8; `*ELEMENT_SOLID` tet10:
card 1 = EID,PID (2 x I8), card 2 = N1..N10 (10 x I8)).  If a mesh in another
format is fed in, the parser raises an explicit error instead of silently
misreading it.
"""

import re
import numpy as np

W = 8  # width of one integer field on *ELEMENT_SOLID cards


# ---------------------------------------------------------------------------
#  Small utilities
# ---------------------------------------------------------------------------
def read_off1(parameters_k):
    """Return the value of the `I off1 <int>` parameter in Parameters.k.

    `off1` is the ID offset applied (via *INCLUDE_TRANSFORM) to the material,
    part and -- through the mesh itself -- to the element PIDs, i.e.
        element PID = off1 + bone-bin number (1..500).
    """
    with open(parameters_k) as f:
        for line in f:
            m = re.match(r"\s*I\s+off1\s+(\d+)", line, re.I)
            if m:
                return int(m.group(1))
    raise ValueError(f"'I off1 <value>' not found in {parameters_k}")


def read_tend(parameters_k):
    """Return `R TEND <value>` (termination time) or None if absent."""
    with open(parameters_k) as f:
        for line in f:
            m = re.match(r"\s*R\s+TEND\s+([0-9.eE+-]+)", line, re.I)
            if m:
                return float(m.group(1))
    return None


def read_id_list(path):
    """Read the design-region element IDs exported from ANSA.

    Accepts the ANSA list format (`  10002112    CTETRA10000095`) as well as a
    plain one-ID-per-line file.  Only the FIRST token of a line is used, and
    only if it is an integer, so header/blank lines are ignored.
    """
    ids = []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if tok and tok[0].isdigit():
                ids.append(int(tok[0]))
    ids = np.array(ids, dtype=np.int64)
    if ids.size == 0:
        raise ValueError(f"no element IDs found in {path}")
    if np.unique(ids).size != ids.size:
        raise ValueError(f"duplicate element IDs in {path}")
    return ids


# ---------------------------------------------------------------------------
#  Material / part tables  (ELASTIC_MATS.k + 001_Prop_Bone_10node.k)
# ---------------------------------------------------------------------------
def read_elastic_mats(path):
    """Parse the 500 `*MAT_ELASTIC_TITLE` cards of ELASTIC_MATS.k.

    Card layout (10-character fields):  MID | RO | E | PR | ...
    Returns dict mid -> (ro, E, pr).  A blank PR field is returned as 0.0,
    which is exactly what LS-DYNA does with a blank PR.
    """
    mats = {}
    with open(path, newline="") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].upper().startswith("*MAT_ELASTIC"):
            i += 1
            # *MAT_ELASTIC_TITLE has a title line first; plain *MAT_ELASTIC does not
            if lines[i - 1].upper().startswith("*MAT_ELASTIC_TITLE"):
                i += 1
            c = lines[i]
            mid = int(c[0:10])
            ro = float(c[10:20])
            E = float(c[20:30])
            pr_str = c[30:40].strip()
            pr = float(pr_str) if pr_str else 0.0
            mats[mid] = (ro, E, pr)
        i += 1
    if not mats:
        raise ValueError(f"no *MAT_ELASTIC cards found in {path}")
    return mats


def read_part_to_mat(path):
    """Parse `*PART` cards: returns dict part-id -> material-id.

    Card layout (10-char fields):  PID | SECID | MID | ...  (title line first).
    """
    p2m = {}
    with open(path, newline="") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].upper().startswith("*PART"):
            c = lines[i + 2]  # skip the title line
            p2m[int(c[0:10])] = int(c[20:30])
            i += 2
        i += 1
    if not p2m:
        raise ValueError(f"no *PART cards found in {path}")
    return p2m


def build_bin_tables(mats_k, prop_k):
    """Build per-bin property arrays (index 0 == bin 1).

    Returns a dict of numpy arrays `bin_id`, `ro`, `E`, `pr`, sorted by bin.
    A "bin" is one of the 500 discrete bone materials; bin number == part ID
    (before the off1 offset) because pid == mid in the property file.
    """
    mats = read_elastic_mats(mats_k)
    p2m = read_part_to_mat(prop_k)
    bins = np.array(sorted(p2m), dtype=np.int64)
    ro = np.array([mats[p2m[b]][0] for b in bins])
    E = np.array([mats[p2m[b]][1] for b in bins])
    pr = np.array([mats[p2m[b]][2] for b in bins])
    if not np.all(np.diff(ro) >= 0):
        raise ValueError("bone densities are not monotonic with bin number")
    return dict(bin_id=bins, ro=ro, E=E, pr=pr)


# ---------------------------------------------------------------------------
#  Mesh reader
# ---------------------------------------------------------------------------
def read_mesh(path):
    """Read nodes and solid elements from a fixed-width keyword mesh file.

    Returns a dict with
        node_id (n,), node_xyz (n,3),
        eid (m,), pid (m,), conn4 (m,4)  -- the 4 CORNER nodes of each tet
    Only the corner nodes are needed (volumes, centroids); mid-side nodes of
    the tet10 are ignored.
    """
    nid, xyz = [], []
    eid, pid, conn = [], [], []
    sec = None
    with open(path, newline="") as f:
        lines = f.read().splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("*"):
            sec = line.strip().upper()
            i += 1
            continue
        if line.startswith("$") or not line.strip():
            i += 1
            continue
        if sec == "*NODE":
            nid.append(int(line[0:8]))
            xyz.append((float(line[8:24]), float(line[24:40]), float(line[40:56])))
        elif sec == "*ELEMENT_SOLID":
            # card 1: EID, PID            (2 x I8 = 16 characters)
            # card 2: N1 ... N10          (10 x I8 = 80 characters; tet10)
            if len(line.rstrip()) > 2 * W:
                raise ValueError(f"line {i + 1}: expected the 'EID PID' card of *ELEMENT_SOLID, got {line!r}")
            eid.append(int(line[0:W]))
            pid.append(int(line[W:2 * W]))
            i += 1
            nodes = lines[i]
            conn.append([int(nodes[k:k + W]) for k in range(0, 4 * W, W)])   # the 4 corner nodes
        i += 1
    if not nid or not eid:
        raise ValueError(f"no nodes/elements parsed from {path}")
    node_id = np.array(nid, dtype=np.int64)
    node_xyz = np.array(xyz, dtype=float)
    order = np.argsort(node_id)
    node_id, node_xyz = node_id[order], node_xyz[order]
    return dict(node_id=node_id, node_xyz=node_xyz,
                eid=np.array(eid, dtype=np.int64),
                pid=np.array(pid, dtype=np.int64),
                conn4=np.array(conn, dtype=np.int64))


def element_geometry(mesh):
    """Tet volumes (mm^3) and centroids from the 4 corner nodes.

    V = |det[b-a, c-a, d-a]| / 6   (a,b,c,d = corner nodes)
    """
    idx = np.searchsorted(mesh["node_id"], mesh["conn4"])
    if not np.array_equal(mesh["node_id"][idx], mesh["conn4"]):
        raise ValueError("element connectivity refers to a node that is not in the mesh")
    p = mesh["node_xyz"][idx]                     # (m,4,3)
    a, b, c, d = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    vol = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6.0
    cen = p.mean(axis=1)
    return vol, cen


# ---------------------------------------------------------------------------
#  Mesh writer  (stream copy + PID substitution)
# ---------------------------------------------------------------------------
def write_mesh_with_pids(src, dst, new_pid_by_eid):
    """Copy `src` to `dst`, replacing the PID of the listed elements.

    `new_pid_by_eid` : dict {element id -> new part id}.
    Every other byte of the file (including CRLF line endings) is preserved.
    Returns the number of elements whose PID was substituted (must equal
    len(new_pid_by_eid); a mismatch means an ID was not found in the mesh).
    """
    changed = 0
    sec = None
    with open(src, newline="") as fin, open(dst, "w", newline="") as fout:
        for line in fin:
            if line.startswith("*"):
                sec = line.strip().upper()
            elif sec == "*ELEMENT_SOLID" and not line.startswith("$") and line.strip():
                if len(line.rstrip("\r\n")) <= 2 * W:     # card 1 = "EID PID" (the node card is longer)
                    e = int(line[0:W])
                    p = new_pid_by_eid.get(e)
                    if p is not None:
                        s = f"{int(p):>{W}d}"
                        if len(s) != W:
                            raise ValueError(f"PID {p} does not fit in {W} characters")
                        line = line[0:W] + s + line[2 * W:]
                        changed += 1
            fout.write(line)
    if changed != len(new_pid_by_eid):
        raise RuntimeError(
            f"mesh writer substituted {changed} PIDs but {len(new_pid_by_eid)} were requested "
            "(some element IDs are not in the mesh file)")
    return changed


def set_parameter(params_k, name, value):
    """Set `R <name>` in Parameters.k (fixed 10+10 columns), keeping every other line and the line endings."""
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
