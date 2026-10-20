"""
beso_core.py  --  the BESO algorithm itself (pure numpy, no LS-DYNA, no file I/O)
==================================================================================

PROBLEM BEING SOLVED
--------------------
Choose WHERE to inject a hydrogel into the femoral head/neck so that, for a
given volume of hydrogel, the bone-hydrogel composite is as stiff as possible
under the (displacement-controlled) sideways-fall load case.

  * design variable  x_e in {0, 1}   per design-region element
        x_e = 1  ->  hydrogel present  -> bone density raised by DELTA_RHO
                      (0.2 g/cm^3), i.e. the element is re-assigned to the
                      bone bin whose density is closest to  rho_e + DELTA_RHO
        x_e = 0  ->  untouched ("pristine") bone bin
  * constraint       sum(V_e x_e) / sum(V_e)  =  vf   (hydrogel volume fraction)
  * objective        maximise the strain energy stored at the prescribed
                      displacement  (= maximise the stiffness of the femur)

WHAT IS DIFFERENT FROM THE ORIGINAL SCRIPT (and why)
----------------------------------------------------
 1. Material state is a pure function of x (see `design_to_pids`): no cumulative
    "-0.2e-6 every iteration" decrement, nothing that can only get softer.
 2. The sensitivity is the first-order ENERGY GAIN of augmenting an element
    (`augmentation_gain`), identical in form for elements that are currently
    augmented and for those that are not.  The old `SED / x_e` rescaling
    (x_e = 0.001 for "void") made void elements look 1000x better than they
    are and caused the solid set to swap every iteration.
 3. The volume target follows the evolutionary schedule  max(vf, V*(1-ert))
    (`next_target_fraction`).  The old code computed this value but passed the
    final vf to the update, so the target was hit in iteration 0.
 4. Volume is measured with real element volumes, not element counts, and the
    filter is volume-weighted -- the mesh is not uniform.
 5. An admission-ratio limit (`ar_max`) caps how much hydrogel can be ADDED in
    one iteration, which damps oscillations (classical BESO safeguard).
 6. Convergence is judged on the evaluated design (objective history + design
    change), and the design returned is one that was actually simulated.

`combine_load_cases` (section 5) is used only by the multi-angle driver
BESO_hydrogel_multiangle.py: one design, several fall angles.
"""

import numpy as np


# ---------------------------------------------------------------------------
#  1.  Property state of an element as a function of the design
# ---------------------------------------------------------------------------
def augmented_bin_map(ro_tab, delta_rho):
    """For every bone bin b find the bin whose density is closest to ro[b]+delta.

    Parameters
    ----------
    ro_tab    : (nb,) densities of the nb bone bins, in the SAME units as the
                solver deck (kg/mm^3 in this project: 1 g/cm^3 = 1.0e-6).
    delta_rho : density increase due to the hydrogel, same units.

    Returns
    -------
    aug_idx : (nb,) int array -- index (0-based) of the augmented bin for each bin
    clamped : (nb,) bool      -- True where ro[b]+delta lies beyond the densest
              bin (so the full increase cannot be represented; the element is
              given the densest available bone).

    Ties are resolved towards the lower bin (np.argmin returns the first
    minimum), which is also what the original script did.
    """
    target = ro_tab + delta_rho
    aug_idx = np.argmin(np.abs(ro_tab[None, :] - target[:, None]), axis=1)
    # beyond the table by more than half the last spacing -> representation is clamped
    half_step = 0.5 * (ro_tab[-1] - ro_tab[-2])
    clamped = target > ro_tab[-1] + half_step
    return aug_idx, clamped


def design_to_pids(x, off1, bin_idx, aug_idx):
    """Map the binary design x to the PID of every design-region element.

        x_e = 0  ->  PID = off1 + bin_number(pristine)
        x_e = 1  ->  PID = off1 + bin_number(augmented)

    `bin_idx` are the 0-based pristine bin indices of the design elements
    (bin number = index + 1 because the bins are numbered 1..500).
    """
    b = np.where(x, aug_idx[bin_idx], bin_idx)
    return off1 + b + 1


# ---------------------------------------------------------------------------
#  2.  Strain energy density and the augmentation sensitivity
# ---------------------------------------------------------------------------
def strain_energy_density(sig, E, nu):
    """Elastic strain energy density  w = 1/2 sigma:epsilon  from STRESSES only.

    sig : (n,6) stress components in the order  xx, yy, zz, xy, yz, zx
    E   : (n,)  Young's modulus of each element's CURRENT material
    nu  : (n,)  Poisson's ratio of each element's current material

    For an isotropic linear-elastic material
        w = [ sxx^2 + syy^2 + szz^2 - 2 nu (sxx syy + syy szz + szz sxx)
              + 2 (1+nu) (sxy^2 + syz^2 + szx^2) ] / (2 E)
    Using stresses avoids any ambiguity about whether the solver reports
    engineering or tensor shear strains (the original code mixed the two
    conventions inside one expression) and does not need strain output at all.
    """
    sxx, syy, szz, sxy, syz, szx = (sig[:, k] for k in range(6))
    normal = sxx**2 + syy**2 + szz**2 - 2.0 * nu * (sxx * syy + syy * szz + szz * sxx)
    shear = 2.0 * (1.0 + nu) * (sxy**2 + syz**2 + szx**2)
    return (normal + shear) / (2.0 * E)


def augmentation_gain(w_cur, E_cur, E_pristine, E_aug):
    """First-order energy gain PER UNIT VOLUME from having the element augmented.

    At a prescribed displacement the stored energy U = 1/2 u^T K u is maximised
    when stiffness is maximised.  Changing the modulus of ONE element from
    E_pristine to E_aug while keeping its strain eps fixed (the usual BESO
    linearisation) changes the stored energy by
            dU_e / V_e  =  1/2 eps^2 (E_aug - E_pristine)
    and since the energy density currently measured is  w_cur = 1/2 E_cur eps^2,
            gain_e = w_cur * (E_aug - E_pristine) / E_cur.
    For an augmented element E_cur = E_aug  ->  w * (1 - E_pristine/E_aug)
    For a pristine  element E_cur = E_pristine -> w * (E_aug/E_pristine - 1)
    so both kinds of element are ranked on the SAME scale, "how much would this
    element contribute if it carried hydrogel".
    """
    return w_cur * (E_aug - E_pristine) / E_cur


# ---------------------------------------------------------------------------
#  3.  Mesh-independence filter (volume-weighted, linear cone)
# ---------------------------------------------------------------------------
def build_filter(centroids, volumes, rmin):
    """Neighbour list + normalised weights for sensitivity smoothing.

        alpha_filtered_i = sum_j w_ij alpha_j / sum_j w_ij ,
        w_ij = max(0, rmin - |c_i - c_j|) * V_j

    The volume factor V_j makes the filter independent of local mesh density.
    Neighbours are found with a uniform cell grid of edge `rmin`, so the cost
    is O(N) instead of the O(N^2) double loop of the original.

    Returns (rows, cols, vals): a sparse matrix in COO form; apply with
    `apply_filter`.
    """
    n = len(centroids)
    cell = np.floor(centroids / rmin).astype(np.int64)
    # group elements by cell
    key = cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663 ^ cell[:, 2] * 83492791
    order = np.argsort(key, kind="stable")
    skey = key[order]
    uniq, start = np.unique(skey, return_index=True)
    end = np.append(start[1:], n)
    cells = {int(k): order[s:e] for k, s, e in zip(uniq, start, end)}
    # NOTE: the hash can (rarely) put two different cells in one bucket; that is
    # harmless because distances are always re-checked below.

    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    rows, cols, vals = [], [], []
    for i in range(n):
        ci = cell[i]
        cand = []
        for o in offs:
            c = ci + o
            h = int(c[0] * 73856093 ^ c[1] * 19349663 ^ c[2] * 83492791)
            arr = cells.get(h)
            if arr is not None:
                cand.append(arr)
        cand = np.unique(np.concatenate(cand))
        d = np.linalg.norm(centroids[cand] - centroids[i], axis=1)
        m = d < rmin
        j = cand[m]
        w = (rmin - d[m]) * volumes[j]
        w = w / w.sum()                      # row-normalise
        rows.append(np.full(j.size, i))
        cols.append(j)
        vals.append(w)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def apply_filter(F, alpha):
    """Multiply the sparse filter F=(rows,cols,vals) with the vector alpha."""
    rows, cols, vals = F
    return np.bincount(rows, weights=vals * alpha[cols], minlength=len(alpha))


# ---------------------------------------------------------------------------
#  4.  Evolutionary volume schedule and the design update
# ---------------------------------------------------------------------------
def next_target_fraction(current_fraction, vf, ert):
    """Target hydrogel volume fraction for the NEXT design.

    The design starts fully augmented (fraction 1.0) and the hydrogel is
    withdrawn by at most `ert` (evolution ratio, e.g. 0.02 = 2 %) of the
    current amount per iteration until the prescribed fraction `vf` is reached.
    """
    return max(vf, current_fraction * (1.0 - ert))


def update_design(x, alpha, V, target_fraction, ar_max=None):
    """BESO update of the binary design.

    1. Rank elements by sensitivity `alpha` (high = hydrogel is valuable) and
       keep the best ones until the volume target is filled.   This is the
       exact version of the "bisection on a threshold" in the original code
       and it respects element volumes.
    2. Admission-ratio limit: if more than `ar_max * total volume` would be
       ADDED (0 -> 1) in this iteration, only the best candidates are added
       and the lowest-sensitivity current members are removed instead until the
       volume target is met.  This limits how fast the pattern can change.

    Returns (x_new, info) where info holds the volume fraction after the update
    and the fraction of the total volume that changed state.
    """
    x = x.astype(bool)
    Vtot = V.sum()
    Vtarget = target_fraction * Vtot

    order = np.argsort(-alpha, kind="stable")          # best first
    cum = np.cumsum(V[order])
    n_fit = int(np.searchsorted(cum, Vtarget, side="right"))
    desired = np.zeros_like(x)
    desired[order[:n_fit]] = True

    x_new = desired
    if ar_max is not None:
        adds = np.where(desired & ~x)[0]
        adds = adds[np.argsort(-alpha[adds], kind="stable")]
        keep = np.cumsum(V[adds]) <= ar_max * Vtot
        accepted = adds[keep]
        x_new = x.copy()
        x_new[accepted] = True
        excess = V[x_new].sum() - Vtarget
        if excess > 0:                                  # drop weakest members
            members = np.where(x_new)[0]
            members = members[np.argsort(alpha[members], kind="stable")]  # worst first
            k = int(np.searchsorted(np.cumsum(V[members]), excess, side="left")) + 1
            x_new[members[:k]] = False

    info = dict(fraction=V[x_new].sum() / Vtot,
                changed=V[x_new != x].sum() / Vtot)
    return x_new, info


# ---------------------------------------------------------------------------
#  5.  Several load cases (fall angles) -> one objective, one sensitivity
# ---------------------------------------------------------------------------
def combine_load_cases(U, U_ref, alphas, weights, method="sum", p=8.0):
    """Combine the results of K load cases that share ONE design.

    U       : (K,)   strain energy of every load case for the current design
    U_ref   : (K,)   reference energy of every load case (iteration 0, fully
                     augmented).  Normalising by it puts all angles on the same
                     scale ("fraction of the fully-augmented stiffness that is
                     kept"), whatever the absolute energy of each angle is.
    alphas  : (K,n)  per-element augmentation gain of every load case
                     (`augmentation_gain`, unfiltered)
    weights : (K,)   importance of each load case (normalised here to sum 1),
                     e.g. equal, or the probability of each fall direction
    method  : "sum"     J = sum_k w_k r_k                      (weighted mean)
              "softmin" J = 1 - ( sum_k w_k L_k^p )^(1/p)     (smooth worst case)
              with r_k = U_k / U_ref_k  and the stiffness LOSS  L_k = 1 - r_k.
              "softmin" tends to min_k r_k (= 1 - max_k L_k) for large p: the
              design is driven by the fall angle that currently loses the MOST
              stiffness, without the hard switching of a plain min (which makes
              the design oscillate between angles).
              Why the loss and not r itself: all r_k stay close to 1 (e.g.
              0.985 vs 0.983), so a soft minimum of r barely distinguishes the
              angles, whereas the losses (0.015 vs 0.017) differ by ~10 %.
              The p-norm of the losses is independent of their overall size.

    Returns (J, alpha, c) with
        alpha = sum_k c_k alpha_k / U_ref_k   the sensitivity of J  (n,)
        c     = dJ/dr_k                       the effective weight of each angle
    Because every alpha_k is the first-order energy gain dU_k of augmenting an
    element, alpha is the first-order gain dJ: the chain rule applied to J.
    """
    U = np.asarray(U, float)
    U_ref = np.asarray(U_ref, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    r = U / U_ref
    if method == "sum":
        J = float(np.sum(w * r))
        c = w.copy()
    elif method == "softmin":
        L = np.maximum(1.0 - r, 0.0)        # an angle that gained stiffness (L<0) is no concern
        Lmax = L.max()
        if Lmax <= 1e-14:                   # iteration 0 (nothing lost yet): plain weights
            J, c = 1.0 - Lmax, w.copy()
        else:
            Lh = L / Lmax                   # scaled for numerical safety; the result is unchanged
            S = np.sum(w * Lh ** p)
            J = float(1.0 - Lmax * S ** (1.0 / p))
            c = w * Lh ** (p - 1.0) * S ** (1.0 / p - 1.0)     # dJ/dr_k  (>= 0, largest for the worst angle)
    else:
        raise ValueError(f"unknown method {method!r} (use 'sum' or 'softmin')")
    alpha = np.einsum("k,kn->n", c / U_ref, np.asarray(alphas, float))
    return J, alpha, c


# ---------------------------------------------------------------------------
#  6.  Convergence test
# ---------------------------------------------------------------------------
def converged(history_obj, history_frac, vf, tol_obj=1e-3, tol_frac=5e-4,
              window=5, history_changed=None, tol_changed=None):
    """True when the optimisation has settled.

    Requirements (all must hold):
      * the hydrogel volume fraction has reached `vf` (within `tol_frac`,
        absolute; one tet is ~1e-4 of the design volume so it cannot be exact)
        and has been there for at least 2*window iterations,
      * the objective changed by less than `tol_obj` (relative) between the
        mean of the last `window` iterations and the mean of the `window`
        before them -- the criterion of the original code, but applied only
        once the volume constraint is active,
      * (optional) the fraction of volume that changed state in the last
        `window` iterations is below `tol_changed`.
    """
    n = len(history_obj)
    if n < 2 * window:
        return False
    if not np.all(np.abs(np.array(history_frac[-2 * window:]) - vf) <= tol_frac + 1e-12):
        return False
    a = np.mean(history_obj[-window:])
    b = np.mean(history_obj[-2 * window:-window])
    if abs(a - b) / abs(b) >= tol_obj:
        return False
    if tol_changed is not None and history_changed is not None:
        if np.mean(history_changed[-window:]) >= tol_changed:
            return False
    return True


# ---------------------------------------------------------------------------
#  6.  Consensus design over the last iterations
# ---------------------------------------------------------------------------
def consensus_design(designs, V, target_fraction, tiebreak=None):
    """Pattern made of the elements augmented most often in `designs` (list of bool arrays, all
    at the target volume), filled to exactly `target_fraction` of the design volume.

    Removes the iteration-to-iteration noise that is left at the end of a BESO run: an element
    that is only sometimes selected (because its sensitivity is close to the threshold) is kept
    only if it is selected more often than the competing ones.  Ties are broken by `tiebreak`
    (e.g. the last filtered sensitivity), otherwise by the last design.
    Returns (x, frequency).
    """
    D = np.asarray(designs, dtype=float)
    freq = D.mean(axis=0)
    tb = np.asarray(tiebreak, float) if tiebreak is not None else D[-1]
    tb = (tb - tb.min()) / (np.ptp(tb) + 1e-30)
    score = freq + 1e-6 * tb
    order = np.argsort(-score, kind="stable")
    n = int(np.searchsorted(np.cumsum(V[order]), target_fraction * V.sum(), side="right"))
    x = np.zeros(D.shape[1], bool)
    x[order[:n]] = True
    return x, freq
