# Method

## Problem

Let $x_e \in \lbrace 0, 1 \rbrace$ indicate whether element $e$ of the design region $\Omega_d$ receives hydrogel. The optimisation seeks the pattern that makes the femur as stiff as possible in a displacement-controlled sideways fall, for a prescribed hydrogel volume fraction $\mathrm{VF}$:

```math
\begin{aligned}
\max_{\mathbf{x}} \quad & U(\mathbf{x}) = \sum_{e} w_e \, V_e \\
\text{subject to} \quad & \frac{\sum_{e \in \Omega_d} x_e V_e}{\sum_{e \in \Omega_d} V_e} = \mathrm{VF}, \qquad x_e \in \lbrace 0, 1 \rbrace
\end{aligned}
```

Here $w_e$ is the strain energy density and $V_e$ the volume of element $e$. At a prescribed displacement $\delta$ the stored energy is $U = \tfrac{1}{2} K \delta^2$, so maximising $U$ maximises the stiffness $K$.

**Hydrogel model.** Bone is represented by $N$ density bins $(\rho_b, E_b)$ of a linear-elastic material table. Augmenting an element moves it from its bin $b$ to the bin whose density is closest to $\rho_b + \Delta\rho$ (default $\Delta\rho = 0.2\ \mathrm{g/cm^3}$). The material state is a pure function of $\mathbf{x}$, so nothing accumulates between iterations.

## One iteration

**1. Solve.** The mesh with the part IDs of the current design is written to `bonemats/subject_mesh_aug.k` and solved with LS-DYNA. In a multi-angle run, all fall directions are solved in parallel.

**2. Strain energy density.** It is computed from the stresses of each isotropic element with modulus $E$ and Poisson's ratio $\nu$:

```math
w = \frac{1}{2E} \Big[ \sigma_{xx}^2 + \sigma_{yy}^2 + \sigma_{zz}^2
    - 2\nu \left( \sigma_{xx}\sigma_{yy} + \sigma_{yy}\sigma_{zz} + \sigma_{zz}\sigma_{xx} \right)
    + 2(1+\nu) \left( \tau_{xy}^2 + \tau_{yz}^2 + \tau_{zx}^2 \right) \Big]
```

With `--t-window` $[t_0, t_1]$, the stresses are first averaged over all output states in that window and then $w$ is computed. This removes the design-to-design noise that a single output state of an explicit solve shows.

**3. Sensitivity.** The sensitivity of element $e$ is the first-order energy gain of augmenting it, with its strain held fixed:

```math
\alpha_e = w_e \, \frac{E_e^{\mathrm{aug}} - E_e^{\mathrm{pri}}}{E_e^{\mathrm{cur}}}
```

$E^{\mathrm{pri}}$, $E^{\mathrm{aug}}$ and $E^{\mathrm{cur}}$ are the element's pristine, augmented and current moduli. Augmented and pristine elements are therefore ranked on the same scale.

**4. Filter.** A volume-weighted linear-cone filter of radius $r_{\min}$ (default 5 mm) makes the result independent of mesh density:

```math
\tilde{\alpha}_i = \frac{\sum_j H_{ij} V_j \, \alpha_j}{\sum_j H_{ij} V_j},
\qquad
H_{ij} = \max\!\left(0,\; r_{\min} - \lVert \mathbf{c}_i - \mathbf{c}_j \rVert \right)
```

Here $\mathbf{c}_i$ is the centroid of element $i$.

**5. History averaging.**

```math
\hat{\alpha}^{(k)} = \tfrac{1}{2} \left( \tilde{\alpha}^{(k)} + \hat{\alpha}^{(k-1)} \right)
```

**6. Volume schedule.** The design starts fully augmented ($V^{(0)} = 1$). The hydrogel volume is then reduced by the evolution ratio $\mathrm{ER}$ until the target is reached:

```math
V^{(k+1)} = \max\!\left( \mathrm{VF},\; V^{(k)} \left(1 - \mathrm{ER}\right) \right)
```

The schedule does not depend on the design, so every run reaches $\mathrm{VF}$ at the same iteration (iteration 45 for $\mathrm{ER} = 0.05,\ \mathrm{VF} = 0.10$).

**7. Update.** Elements are ranked by $\hat{\alpha}$ and the best are kept until the target volume is filled. An admission ratio $\mathrm{AR}$ limits the volume that may switch from 0 to 1 in one iteration to $\mathrm{AR} \sum_e V_e$. If fewer additions are accepted, the weakest current members are removed so that the volume target is still met.

$\mathrm{AR}$ starts at `--ar-max` (3 %). After $\mathrm{VF}$ is reached, it decays geometrically to damp the oscillation of elements whose sensitivity lies close to the threshold:

```math
\mathrm{AR}^{(k)} = \max\!\left( \mathrm{AR}_{\min},\; \mathrm{AR}_{\max}\, \gamma^{\,k - k_{\mathrm{VF}}} \right),
\qquad \gamma = 0.95, \quad \mathrm{AR}_{\min} = 0.2\,\%
```

## Convergence and final pattern

The run stops when all three of the following hold:

1. the volume fraction has been at $\mathrm{VF}$ for 10 iterations;
2. the mean objective of the last 5 iterations differs from that of the 5 before them by less than `--tol-obj` (0.5 %):

   ```math
   \frac{\left| \bar{U}_{k-4\ldots k} - \bar{U}_{k-9\ldots k-5} \right|}{\bar{U}_{k-9\ldots k-5}} < 0.005
   ```

3. the mean changed volume of the last 5 iterations is below `--tol-changed` (0.5 %).

**What the iteration count does and does not tell you.** At $\mathrm{VF}$ the changed volume is bounded by about $2\,\mathrm{AR}^{(k)}$, which decays on a fixed schedule. Criterion 3 is therefore met after a schedule-dependent number of iterations, around iteration 96–97 with the default settings, independent of the load case. The meaningful evidence of convergence is the objective plateau (criterion 2) and the stability of the pattern.

Three patterns are written at the end:

| file | pattern |
|---|---|
| `final_hydrogel_eids.txt` | last evaluated design |
| `consensus_hydrogel_eids.txt` | elements augmented most often over the last `--consensus` iterations (default 10) at $\mathrm{VF}$, filled to exactly $\mathrm{VF}$, ties broken by the last sensitivity. The log reports its Dice overlap with each of those iterations. **Recommended final pattern.** |
| `best_hydrogel_eids.txt` | simulated design with the highest objective at $\mathrm{VF}$ |

## Several fall directions, one pattern

All fall directions $k = 1, \ldots, K$ share the design $\mathbf{x}$. Each energy is normalised by its iteration-0 (fully augmented) value, $r_k = U_k / U_k^{(0)}$, so that angles with very different absolute energies weigh equally. With weights $w_k$ ($\sum_k w_k = 1$), the angles are combined either as a weighted mean (default) or as a smooth worst case:

```math
J_{\mathrm{sum}} = \sum_{k=1}^{K} w_k \, r_k,
\qquad
J_{\mathrm{softmin}} = 1 - \Big( \sum_{k=1}^{K} w_k \, L_k^{\,p} \Big)^{1/p},
\quad L_k = 1 - r_k, \quad p = 16
```

The sensitivity of $J$ follows from the chain rule. It is then filtered, averaged and used exactly as in the single-direction case:

```math
\alpha_e = \sum_{k=1}^{K} \frac{\partial J}{\partial r_k} \, \frac{\alpha_{e,k}}{U_k^{(0)}}
```

## Evaluation metrics

`beso_crosseval.py` evaluates every pattern $i$ at every fall angle $j$, with the same linear load case and window-averaged energy, together with the unaugmented model:

```math
G_{ij} = \frac{U_{ij}}{U_j^{\mathrm{unaug}}} - 1,
\qquad
\eta_{ij} = \frac{G_{ij}}{G_{jj}},
\qquad
\eta_i^{\mathrm{worst}} = \min_j \, \eta_{ij}
```

- $G_{ij}$ is the stiffness gain of pattern $i$ at fall angle $j$.
- $\eta_{ij}$ is its efficiency relative to the pattern optimised for angle $j$. If that pattern was not evaluated, the best pattern available at angle $j$ is used instead.
- $\eta_i^{\mathrm{worst}}$ is the worst-case efficiency of pattern $i$ over all fall angles.

`beso_similarity.py` reports the volume-weighted Dice overlap of two patterns $A$ and $B$:

```math
D(A, B) = \frac{2\, V(A \cap B)}{V(A) + V(B)}
```

Two random patterns of fraction $\mathrm{VF}$ overlap by $D \approx \mathrm{VF}$.
