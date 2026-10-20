# Method

## Problem

Choose which elements *e* of a design region Ω_d receive hydrogel (x_e ∈ {0, 1}). The aim is to make the femur as stiff as possible in a displacement-controlled sideways fall, for a prescribed hydrogel volume:

```
maximise   U(x) = Σ_e w_e V_e                      (strain energy at the prescribed displacement)
subject to Σ_e x_e V_e / Σ_e V_e = VF              (hydrogel volume fraction of the design region)
           x_e ∈ {0, 1}
```

At a prescribed displacement δ, U = ½ K δ², so maximising U maximises the stiffness K.

**Hydrogel model.** Bone is represented by *N* density bins (ρ_b, E_b) of a linear-elastic material table. Augmenting an element moves it from its bin *b* to the bin whose density is closest to ρ_b + Δρ (default Δρ = 0.2 g/cm³). The material state is a pure function of *x*, so nothing accumulates between iterations.

## One iteration

1. **Write and solve.** Write the mesh with the PIDs of design *x* (`bonemats/subject_mesh_aug.k`) and solve it with LS-DYNA. For a multi-angle run, all fall directions are solved in parallel.
2. **Strain energy density from stresses.** For an isotropic element with modulus E and Poisson's ratio ν:
   ```
   w = [σxx² + σyy² + σzz² − 2ν(σxxσyy + σyyσzz + σzzσxx) + 2(1+ν)(τxy² + τyz² + τzx²)] / (2E)
   ```
   With `--t-window t0 t1`, the stresses are first averaged over all output states in [t0, t1], and then *w* is computed. This removes the design-to-design noise of explicit dynamics that a single output state shows.
3. **Sensitivity: first-order energy gain of augmenting element *e*.** The strain is held fixed:
   ```
   α_e = w_e (E_aug,e − E_pristine,e) / E_current,e
   ```
   Augmented and pristine elements are ranked on the same scale.
4. **Filter.** The filter has a linear cone of radius r_min (default 5 mm) and is volume weighted, so it does not depend on mesh density:
   ```
   α̃_i = Σ_j H_ij V_j α_j / Σ_j H_ij V_j ,    H_ij = max(0, r_min − |c_i − c_j|)
   ```
5. **History averaging.** α̂ᵏ = ½ (α̃ᵏ + α̂ᵏ⁻¹).
6. **Volume schedule.** The design starts fully augmented (fraction 1). The next target is
   ```
   Vᵏ⁺¹ = max(VF, Vᵏ (1 − ER))          (evolution ratio ER, e.g. 0.05)
   ```
   The schedule does not depend on the design, so every run reaches VF at the same iteration. With ER = 0.05 and VF = 0.10, that is iteration 45.
7. **Update.**
   * Elements are ranked by α̂ and the best ones are kept until the target volume is filled.
   * Admission ratio: at most AR × the design volume may switch 0 → 1 per iteration. When fewer additions are accepted, the weakest current members are removed so the volume target is still met.
   * AR starts at `--ar-max` (default 3 %). After VF is reached, it is multiplied by `--ar-decay` (0.95) every iteration, down to `--ar-floor` (0.2 %). This damps the oscillation of elements whose sensitivity lies near the threshold.

## Convergence and final pattern

The run stops when all three of the following hold:

* the volume fraction has been at VF for 10 iterations;
* the mean objective of the last 5 iterations differs from that of the 5 before by less than `--tol-obj` (0.5 %);
* the mean changed volume of the last 5 iterations is below `--tol-changed` (0.5 %).

**What the iteration count does and does not tell you.** Once at VF, the changed volume is bounded by about 2 × AR, and AR decays on a fixed schedule. The third criterion is therefore met after a number of iterations set by the schedule. With the defaults above, that is around iteration 96–97, independent of the load case. The **objective plateau** (second criterion) and the **stability of the pattern** are the meaningful evidence of convergence.

Three patterns are written at the end:

* `final_hydrogel_eids.txt`: the last evaluated design.
* `consensus_hydrogel_eids.txt`: the elements augmented most often over the last `--consensus` iterations (default 10) at VF. The pattern is filled to exactly VF, and ties are broken by the last sensitivity. The log reports the overlap (Dice) of this pattern with each of those iterations and the share of design elements that switched state. This is the recommended final pattern.
* `best_hydrogel_eids.txt`: the simulated design with the highest objective at VF.

## Several fall directions, one pattern

All fall directions *k* share the design *x*. Each energy is normalised by its iteration-0 (fully augmented) value, r_k = U_k / U_k⁰, so that angles with very different absolute energies weigh equally. The angles can be combined in two ways:

```
sum:      J = Σ_k w_k r_k                                   (weighted mean, default)
softmin:  J = 1 − (Σ_k w_k L_k^p)^(1/p),   L_k = 1 − r_k    (smooth worst case, p = 16)
```

The sensitivity follows from the chain rule, α = Σ_k (∂J/∂r_k) α_k / U_k⁰. It is then filtered, averaged and used exactly as in the single-direction case.

## Evaluation metrics (`beso_crosseval.py`)

Every pattern *i* is evaluated at every fall angle *j* with the same linear load case and the same window-averaged energy, together with the unaugmented model:

| metric | definition |
|---|---|
| stiffness gain | G_ij = U_ij / U_unaug,j − 1 |
| efficiency | η_ij = G_ij / G_jj (the pattern optimised for angle *j*; if absent, the best pattern evaluated at *j*) |
| worst case | min_j η_ij |

`beso_similarity.py` reports the volume-weighted Dice overlap between patterns:

```
D(A, B) = 2 V(A ∩ B) / (V(A) + V(B))
```

Two random patterns of fraction VF overlap by about VF.
