#!/usr/bin/env python3
"""
build_specimen.py -- make a clean BESO bundle <SPEC>_BESO2026 for one specimen (fall angles 0, +-15, +-30)

    python3 build_specimen.py <Topology_optimization folder> <SPEC> [--ref 0deg] [--scripts DIR] [--simcontrol FILE]

Per angle the fall-specific files (FemurTransformation.k, DistalBC.k, Potting.k) are taken from the
existing folder <SPEC>/<SPEC>_<angle>; a missing angle is GENERATED from the reference folder:
  femur rotated about the femoral reference axis (0.1736, 0.9848, 0) through the head centre,
  distal beam nodes / box / neck section rotated with it (pivot node 1 fixed),
  head pad: same y,z as the reference, x so that the pad sits like in the existing folders,
  GT pad: y,z fitted over the existing angles of THIS specimen (a sin + b cos + c), x as above.
Every existing angle is also regenerated from the reference and compared -> copies / wrong files show up.
Common files: the reference folder's BCs, mesh, design region, bone tables; SAM_TEST.k rewritten to cover
ALL solid elements; SimControl.k from --simcontrol (a reference SimControl.k of the model).
"""
import argparse, os, re, shutil, sys
import numpy as np

ANG = {'0deg': 0, '15deg': 15, '30deg': 30, 'min15deg': -15, 'min30deg': -30}


def pts(path):
    P = {}
    for l in open(path, errors='ignore'):
        m = re.match(r'\s*POINT\s*,\s*(\d+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)', l)
        if m: P[int(m.group(1))] = np.array([float(m.group(i)) for i in (2, 3, 4)])
    return P


def frame(a, b, c):
    e1 = (b-a)/np.linalg.norm(b-a); e3 = np.cross(e1, c-a); e3 /= np.linalg.norm(e3)
    return np.array([e1, np.cross(e3, e1), e3])


def Rmat(P):
    return frame(P[4], P[5], P[6]).T @ frame(P[1], P[2], P[3])


def P56(theta):
    t = np.radians(theta); e1 = np.array([0.9848, -0.1736, 0.0]); e2 = np.array([0.1736, 0.9848, 0.0])
    return np.cos(t)*e1 - np.sin(t)*np.array([0, 0, 1.0]), e2


def read_pads(path):
    lines = open(path, errors='ignore').read().splitlines(); nodes = {}; shells = []; sec = None; idx = {}
    for k, l in enumerate(lines):
        if l.startswith('*'): sec = l.strip().upper(); continue
        if l.startswith('$') or not l.strip(): continue
        if sec == '*NODE':
            nid = int(l[0:8]); nodes[nid] = np.array([float(l[8:24]), float(l[24:40]), float(l[40:56])]); idx[nid] = k
        elif sec.startswith('*ELEMENT_SHELL'):
            shells.append([int(l[0:8]), int(l[8:16])]+[int(l[16+8*j:24+8*j]) for j in range(4)])
    return lines, nodes, np.array(shells), idx


def pad_boxes(path):
    _, nodes, shells, _ = read_pads(path); out = {}
    for pid in (30000000, 40000000):
        q = np.array([nodes[n] for n in np.unique(shells[shells[:, 1] == pid][:, 2:])]); out[pid] = (q.min(0), q.max(0))
    return out


def distal_nodes(path):
    N = {}; sec = None
    for l in open(path, errors='ignore').read().splitlines():
        if l.startswith('*'): sec = l.strip().upper(); continue
        if sec == '*NODE' and l.strip() and not l.startswith('$'):
            t = l.split(); N[int(t[0])] = np.array([float(x) for x in t[1:4]])
    return N


class Specimen:
    def __init__(self, root, spec, ref, kf):
        self.root, self.spec, self.kf = root, spec, kf
        self.d = lambda a: os.path.join(root, spec, f'{spec}_{a}')
        self.ref = ref
        self.mesh = kf.read_mesh(os.path.join(self.d(ref), 'F_Mesh_mat_mapped.k'))
        self.P0 = pts(os.path.join(self.d(ref), 'FemurTransformation.k')); self.R0 = Rmat(self.P0)
        self.X0 = (self.mesh['node_xyz']-self.P0[1]) @ self.R0.T + self.P0[4]

    def X(self, P):
        return (self.mesh['node_xyz']-P[1]) @ Rmat(P).T + P[4]

    def pen(self, X, lo, hi, side):
        fp = (X[:, 1] > lo[1]) & (X[:, 1] < hi[1]) & (X[:, 2] > lo[2]) & (X[:, 2] < hi[2])
        return (X[fp, 0].max()-lo[0]) if side > 0 else (hi[0]-X[fp, 0].min()), fp

    def fit_gt(self, angles):
        th, y, z = [], [], []
        for a in angles:
            lo, hi = pad_boxes(os.path.join(self.d(a), 'Potting.k'))[40000000]; c = (lo+hi)/2
            th.append(np.radians(ANG[a])); y.append(c[1]); z.append(c[2])
        A = np.c_[np.sin(th), np.cos(th), np.ones(len(th))]
        cy = np.linalg.lstsq(A, y, rcond=None)[0]; cz = np.linalg.lstsq(A, z, rcond=None)[0]
        res = np.abs(np.r_[A @ cy - y, A @ cz - z]).max()
        return cy, cz, res

    def build(self, theta, dst, cy, cz):
        """generated FemurTransformation/DistalBC/Potting for angle theta, from the reference folder."""
        src = self.d(self.ref); P = dict(self.P0); P[5], P[6] = P56(theta); R = Rmat(P)
        Q = R @ self.R0.T
        f0 = lambda x: (np.asarray(x)-self.P0[4]) @ Q.T + P[4]
        os.makedirs(dst, exist_ok=True)
        txt = open(os.path.join(src, 'FemurTransformation.k'), errors='ignore').read()
        txt = re.sub(r'POINT,5,.*', 'POINT,5,{:10.4f},{:10.4f},{:10.4f}'.format(*P[5]), txt)
        txt = re.sub(r'POINT,6,.*', 'POINT,6,{:10.4f},{:10.4f},{:10.4f}'.format(*P[6]), txt)
        open(os.path.join(dst, 'FemurTransformation.k'), 'w').write(fix_ft(txt))
        # DistalBC
        L = open(os.path.join(src, 'DistalBC.k'), errors='ignore').read().splitlines(); out = []; sec = None; bl = 0
        N = distal_nodes(os.path.join(src, 'DistalBC.k')); n1, n2 = N[1], f0(N[2]); done = False
        for l in L:
            if l.startswith('*'): sec = l.strip().upper(); bl = 0; out.append(l); continue
            if sec == '*NODE' and l.strip() and not l.startswith('$'):
                nid = int(l.split()[0])
                if nid == 1: out.append(l)
                elif not done:
                    out.append(f'{2:8d}{n2[0]:16.10f}{n2[1]:16.10f}{n2[2]:16.10f}')
                    for m in range(3, 7):
                        x = n2 + (m-2)/5.0*(n1-n2); out.append(f'{m:8d}{x[0]:16.10f}{x[1]:16.10f}{x[2]:16.10f}')
                    done = True
                continue
            if sec.startswith('*DEFINE_BOX_LOCAL') and not l.startswith('$'):
                bl += 1
                if bl == 3:
                    v = np.array([float(l[10*j:10*j+10]) for j in range(6)])
                    out.append(''.join(f'{u:10.4f}' for u in np.r_[Q @ v[:3], Q @ v[3:]])); continue
                if bl == 4:
                    out.append(''.join(f'{u:10.4f}' for u in f0([float(l[10*j:10*j+10]) for j in range(3)]))); continue
            if sec.startswith('*DATABASE_CROSS_SECTION_PLANE') and l.startswith('         2'):
                v = [float(l[10+10*j:20+10*j]) for j in range(7)]
                out.append(f'{2:10d}' + ''.join(f'{u:10.4f}' for u in np.r_[Q @ np.array(v[:3]), Q @ np.array(v[3:6]), v[6]]))
                continue
            out.append(l)
        open(os.path.join(dst, 'DistalBC.k'), 'w').write('\n'.join(out)+'\n')
        # Potting
        lines, nodes, shells, idx = read_pads(os.path.join(src, 'Potting.k')); X = self.X(P); new = dict(nodes); info = []
        t = np.radians(theta)
        for pid, side in ((30000000, +1), (40000000, -1)):
            nn = np.unique(shells[shells[:, 1] == pid][:, 2:]); q = np.array([nodes[n] for n in nn]); lo, hi = q.min(0), q.max(0)
            c = (lo+hi)/2; face0 = lo[0] if side > 0 else hi[0]
            pen0, _ = self.pen(self.X0, lo, hi, side)
            tgt = c[1:] if side > 0 else np.array([cy @ [np.sin(t), np.cos(t), 1], cz @ [np.sin(t), np.cos(t), 1]])
            sh = np.array([0.0, tgt[0]-c[1], tgt[1]-c[2]])
            _, fp = self.pen(X, lo+sh, hi+sh, side)
            face = (X[fp, 0].max()-pen0) if side > 0 else (X[fp, 0].min()+pen0)
            sh[0] = face-face0
            for n in nn: new[n] = nodes[n]+sh
            info.append((pid, c+sh))
        for n, k in idx.items():
            l = lines[k]; x = new[n]; lines[k] = l[:8]+f'{x[0]:16.10f}{x[1]:16.10f}{x[2]:16.10f}'+l[56:]
        open(os.path.join(dst, 'Potting.k'), 'w').write('\n'.join(lines)+'\n')
        return {'n2': n2, 'pads': dict(info)}


def fix_ft(txt):
    for bad in ('bonemats/003_Mats_Bone_plastic_WEB.k', 'bonemats/003_Mats_Bone_plastic_IF_CtoT.k',
                'bonemats/004_Mats_Bone_elastic_IF.k', 'bonemats/003_Mats_Bone_NonLinear_IF_CtoT_brittle.k'):
        txt = txt.replace(bad, 'bonemats/ELASTIC_MATS.k')
    txt = re.sub(r'(?im)^\s*F_mesh_mat_mapped\.k\s*$', 'bonemats/subject_mesh_aug.k', txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('spec')
    ap.add_argument('--ref', default=None); ap.add_argument('--scripts', required=True)
    ap.add_argument('--simcontrol', required=True); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.scripts); import beso_kfile as kf
    have = [x for x in ANG if os.path.exists(os.path.join(a.root, a.spec, f'{a.spec}_{x}', 'FemurTransformation.k'))]
    ref = a.ref or ('0deg' if '0deg' in have else have[0])
    S = Specimen(a.root, a.spec, ref, kf)
    out = a.out or os.path.join(a.root, f'{a.spec}_BESO2026'); os.makedirs(out, exist_ok=True)
    report = [f'{a.spec}: reference folder {ref}; existing angles {have}']
    import tempfile; tmp = tempfile.mkdtemp(prefix='beso_regen_'); bad = []
    # pass 1: is each existing folder really its angle? (transformation + distal constraint; independent of the pads)
    valid = []
    for x in have:
        g = S.build(ANG[x], os.path.join(tmp, 'p1'), np.zeros(3), np.zeros(3))
        P = pts(os.path.join(S.d(x), 'FemurTransformation.k'))
        dp5 = np.abs(P[5]-P56(ANG[x])[0]).max()
        dn2 = np.linalg.norm(distal_nodes(os.path.join(S.d(x), 'DistalBC.k'))[2]-g['n2'])
        if dp5 < 2e-3 and dn2 < 0.5: valid.append(x)
        else: report.append(f'  {x:9s} existing folder is NOT a {ANG[x]} deg model (P5 dev {dp5:.3f}, distal node dev {dn2:.1f} mm) -> REGENERATED')
    cy, cz, res = S.fit_gt(valid)
    report.append(f'GT pad centre fit over {valid}: max residual {res:.2f} mm')
    for x, th in ANG.items():
        dst = os.path.join(out, 'angles', x); os.makedirs(dst, exist_ok=True)
        g = S.build(th, os.path.join(tmp, x), cy, cz)
        if x in valid:
            src = S.d(x)
            ft = fix_ft(open(os.path.join(src, 'FemurTransformation.k'), errors='ignore').read())
            open(os.path.join(dst, 'FemurTransformation.k'), 'w').write(ft)
            for f in ('DistalBC.k', 'Potting.k'): shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
            P = pts(os.path.join(dst, 'FemurTransformation.k'))
            pb = pad_boxes(os.path.join(dst, 'Potting.k'))
            dpad = {pid: np.linalg.norm((pb[pid][0]+pb[pid][1])/2-g['pads'][pid]) for pid in pb}
            Xa = S.X(P); pens = [S.pen(Xa, *pb[pid], s_)[0] for pid, s_ in ((30000000, 1), (40000000, -1))]
            ok = max(dpad.values()) < 4.0 and abs(pens[0]-pens[1]) < 1.5
            report.append(f'  {x:9s} existing   pad-centre dev from rule {dpad[30000000]:5.2f}/{dpad[40000000]:5.2f} mm'
                          f'   pad overlap head/GT {pens[0]:.2f}/{pens[1]:.2f} mm  {"OK" if ok else "<-- CHECK"}')
            if not ok: bad.append(x)
        else:
            for f in ('FemurTransformation.k', 'DistalBC.k', 'Potting.k'):
                shutil.copyfile(os.path.join(tmp, x, f), os.path.join(dst, f))
            P = pts(os.path.join(dst, 'FemurTransformation.k')); pb = pad_boxes(os.path.join(dst, 'Potting.k')); Xa = S.X(P)
            pens = [S.pen(Xa, *pb[pid], s_)[0] for pid, s_ in ((30000000, 1), (40000000, -1))]
            report.append(f'  {x:9s} GENERATED from {ref}   pad overlap head/GT {pens[0]:.2f}/{pens[1]:.2f} mm')
        ftx = open(os.path.join(dst, 'FemurTransformation.k')).read()
        assert 'bonemats/ELASTIC_MATS.k' in ftx and 'bonemats/subject_mesh_aug.k' in ftx, f'{x}: includes'
    shutil.rmtree(tmp)
    # common
    C = os.path.join(out, 'common'); os.makedirs(os.path.join(C, 'bonemats'), exist_ok=True); r = S.d(ref)
    # design region: the element list most angle folders agree on (and that is valid)
    import hashlib, collections
    lists = {}
    for x in have:
        f = os.path.join(S.d(x), 'element_ids.txt')
        if os.path.exists(f): lists.setdefault(hashlib.md5(open(f, 'rb').read()).hexdigest(), []).append(x)
    chosen = None
    for h, xs in sorted(lists.items(), key=lambda kv: -len(kv[1])):
        try:
            ids = kf.read_id_list(os.path.join(S.d(xs[0]), 'element_ids.txt'))
            if np.isin(ids, S.mesh['eid']).all(): chosen = xs[0]; break
        except ValueError: pass
    report.append(f'element_ids.txt variants: {list(lists.values())} -> using the one of {chosen}')
    shutil.copyfile(os.path.join(S.d(chosen), 'element_ids.txt'), os.path.join(C, 'element_ids.txt'))
    for f in ('BCs2_S2S.k', 'BCMaterials2.k', 'Parameters.k', 'F_Mesh_mat_mapped.k'):
        shutil.copyfile(os.path.join(r, f), os.path.join(C, f))
    for f in ('ELASTIC_MATS.k', '001_Prop_Bone_10node.k', '003_Mats_Bone_plastic_WEB.k'):
        shutil.copyfile(os.path.join(r, 'bonemats', f), os.path.join(C, 'bonemats', f))
    shutil.copyfile(a.simcontrol, os.path.join(C, 'SimControl.k'))
    open(os.path.join(C, 'RunFemur.dyn'), 'w').write('*KEYWORD\n*INCLUDE\nParameters.k\nSimControl.k\nPotting.k\nBCMaterials2.k\n'
                                                    'BCs2_S2S.k\nFemurTransformation.k\nDistalBC.k\nSAM_TEST.k\n*END\n')
    e = S.mesh['eid']
    open(os.path.join(C, 'SAM_TEST.k'), 'w').write(
        '*KEYWORD\n*SET_SOLID_GENERATE_TITLE\nall_femur_elements\n  10999999MECH\n'
        f'{int(e.min()):10d}{int(e.max()):10d}\n*DATABASE_HISTORY_SOLID_SET\n  10999999\n*END\n')
    V, _ = kf.element_geometry(S.mesh); ids = kf.read_id_list(os.path.join(C, 'element_ids.txt'))
    vd = V[np.isin(e, ids)].sum()
    report.append(f'mesh {len(e)} solids (eid {e.min()}-{e.max()}), femur {V.sum()/1e3:.1f} mL, design region {len(ids)} elements '
                  f'{vd/1e3:.2f} mL -> VF 0.10 = {vd/1e4:.2f} mL')
    report.append('ALL OK' if not bad else f'CHECK: {bad}')
    open(os.path.join(out, 'build_report.txt'), 'w').write('\n'.join(report)+'\n')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
