# beso-hydrogel

This is a bi-directional evolutionary structural optimisation (BESO) of **where to place an injectable hydrogel** inside a finite-element femur model so that the augmented proximal femur is as stiff as possible in a sideways fall. A fixed hydrogel volume is placed in a design region. The finite-element solves run in **LS-DYNA**, and the optimiser is pure Python/NumPy.

* **Single-angle optimisation.** One pattern is optimised per fall direction.
* **Multi-angle optimisation.** One pattern is optimised for several fall directions at once (weighted mean or smooth worst case).
* **Post-processing.**
  * 3-D pattern figures;
  * pattern similarity (volume-weighted Dice);
  * cross-evaluation of every pattern at every fall angle (stiffness gain, efficiency, worst case);
  * nonlinear evaluation to failure (F_max, stiffness, work).
* **Runs on a SLURM cluster or a workstation.** The optimisation resumes after interruption, and the solver is retried automatically when it fails to start.

The method is described in [docs/ALGORITHM.md](docs/ALGORITHM.md).

> Research code. It is not a medical device and not intended for clinical decision making. No specimen data are included. You need your own LS-DYNA model and licence.

---

## Repository layout

```
beso/                         the optimiser and the post-processing scripts
  BESO_hydrogel.py            driver: single fall direction
  BESO_hydrogel_multiangle.py driver: one pattern for several fall directions
  beso_core.py                the algorithm (sensitivity, filter, update, convergence, consensus) -- pure NumPy
  beso_kfile.py               LS-DYNA keyword reading / writing (mesh, material bins, parameters)
  beso_fea.py                 solver launch (SLURM / local), checks, retries, binout reading
  beso_objective.py           strain energy of finished solves (single state or time window)
  beso_consensus.py           consensus pattern of the last iterations of a run
  beso_visualize.py           pattern / history / evolution / comparison figures, STL, VTU, HTML
  beso_similarity.py          Dice similarity matrix between patterns
  beso_reinforcement.py       evaluation runs of given patterns (linear or nonlinear model) + analysis
  beso_crosseval.py           pattern x fall-angle matrix: gain, efficiency, worst case
  beso_forcecheck.py          contact-force / energy-balance check of the loading pads
slurm/                        job scripts: master job (single / multi) and one solver job (submit.sh)
tools/                        helpers to assemble case folders for several fall angles
examples/                     synthetic case generator + mock-solver demo (no LS-DYNA needed)
tests/                        tests (mock solver; run with run_tests.sh)
docs/ALGORITHM.md             method description
```

## Installation

```bash
git clone https://github.com/<OWNER>/beso-hydrogel.git
cd beso-hydrogel
python -m pip install -r requirements.txt      # Python >= 3.10
bash run_tests.sh                              # builds a synthetic case and runs all tests
```

`lasso-python` is only needed to read LS-DYNA `binout` files, so the tests, `--dry-run` and the demo run without it.

## Try it without LS-DYNA

```bash
python examples/make_synthetic_case.py examples/synthetic_case
python examples/run_mock_demo.py examples/synthetic_case --vf 0.10
python beso/beso_visualize.py examples/synthetic_case_mockrun --no-vtu
```

The demo runs the complete optimisation loop on a synthetic block mesh. The "solver" is a toy spring model (`tests/mock_physics.py`), so the resulting pattern has no biomechanical meaning. The demo shows the following:

* the volume schedule;
* the admission-ratio stabilisation;
* the convergence test;
* all output files.

## Using it with your own LS-DYNA model

### 1. Case folder (one per fall direction)

| file | content |
|---|---|
| `RunFemur.dyn` | top-level deck. It must write `*DATABASE_ELOUT` for a solid set covering all elements (or at least the design region). |
| `FemurTransformation.k` | must `*INCLUDE` `bonemats/ELASTIC_MATS.k` and **`bonemats/subject_mesh_aug.k`**. The optimiser rewrites this mesh every iteration. |
| `F_Mesh_mat_mapped.k` | the **pristine** (unaugmented) tet mesh, with element PID = `off1` + density bin |
| `element_ids.txt` | design region: IDs of the elements allowed to receive hydrogel |
| `Parameters.k` | `R TEND`, `R TINT`, `I off1` |
| `bonemats/ELASTIC_MATS.k` | `*MAT_ELASTIC` density bins (bin $b$: density $\rho_b$, modulus $E_b$) |
| `bonemats/001_Prop_Bone_10node.k` | `*PART` per bin (PID = MID = bin) |

Copy the files of `beso/` and `slurm/` into the case folder. The scripts are run from there.

The hydrogel is modelled as a density increase. An element that receives hydrogel is moved to the bin whose density is closest to $\rho + \Delta\rho$ (default $\Delta\rho = 0.2\ \mathrm{g/cm^3}$, `--delta-rho`).

### 2. Solver settings

In `submit.sh`, set the following (or export them before `sbatch`):

* `LSDYNA_EXE`, the LS-DYNA SMP executable;
* `LSTC_LICENSE_SERVER`, the licence server.

Solves run in SMP consistency mode (`ncpu=-N`), so the same input gives the same result.

### 3. Check, then run

```bash
python BESO_hydrogel.py --vf 0.10 --dry-run --tend 4.5 --tint 0.25 --t-window 3.5 4.5   # checks + iteration-0 mesh

# SLURM: the master job submits one solver job per iteration
sbatch --export=ALL,VF=0.10,BESO_ARGS="--ert 0.05 --t-window 3.5 4.5 --tend 4.5 --tint 0.25 --discard-binout --fresh" run_BESO.sh

# workstation
python BESO_hydrogel.py --vf 0.10 --mode local --solver /path/to/lsdyna --ncpu 8 --ert 0.05 --t-window 3.5 4.5
```

If a run stops, submit the same command again **without `--fresh`**. It resumes from `beso_state.npz`.

### Multi-angle optimisation

Create one root folder that holds a complete case folder per fall direction (e.g. `0deg/ 15deg/ min15deg/ …`) and the scripts. All direction folders must share the mesh, design region and bone tables. The script checks this.

```bash
python BESO_hydrogel_multiangle.py --vf 0.10 --angles 0deg 15deg 30deg min15deg min30deg --dry-run
sbatch --export=ALL,VF=0.10,ANGLES="0deg 15deg 30deg min15deg min30deg",BESO_ARGS="--ert 0.05 --t-window 3.5 4.5 --discard-binout --fresh" run_BESO_multi.sh
```

There are two ways to combine the angles:

* `--combine sum` (the default) maximises the weighted mean of $r_k = U_k / U_k^{(0)}$.
* `--combine softmin --p 16` maximises a smooth worst case.

`--weights` sets the importance of each angle, for example the probability of each fall direction.

### Outputs (in the case / root folder)

| file | content |
|---|---|
| `history.csv` / `history_multi.csv` | one row per iteration: volume fraction, objective, design change, … |
| `opt_eids<k>.txt` | hydrogel element IDs of iteration *k* |
| `final_hydrogel_eids.txt` | pattern at convergence |
| `consensus_hydrogel_eids.txt` | consensus of the last `--consensus` iterations (recommended final pattern) |
| `best_hydrogel_eids.txt` | best simulated design at the target volume |
| `beso_state*.npz` | restart state |

## Post-processing

```bash
python beso_visualize.py <case> --eids consensus_hydrogel_eids.txt --tag consensus   # pattern figures, STL, HTML, VTU
python beso_visualize.py <case> --evolution                                          # pattern vs iteration
python beso_visualize.py --compare <case1> <case2> ... --out compare
python beso_similarity.py <case1> <case2> ... --eids consensus_hydrogel_eids.txt --out similarity

# cross-evaluation: every pattern at every fall angle (linear model, same load case as the optimisation)
python beso_reinforcement.py prepare <case_angle> --pattern p0.txt:p_0 pmulti.txt:p_multi \
       --tend 4.5 --tint 0.25 --no-all-elements --out-root crosseval/runs --submit
python beso_crosseval.py crosseval/runs --out crosseval

# nonlinear evaluation to failure (F_max, stiffness, work)
python beso_reinforcement.py prepare <case_angle> --nonlinear bonemats/<plastic_table>.k \
       --pattern <case_angle>/consensus_hydrogel_eids.txt:single --out-root eval --submit
python beso_reinforcement.py analyse eval/<...>_unaug_NL eval/<...>_single_NL --labels unaugmented single
```

Every script prints its full usage with `--help`.

## Notes and limitations

* **Explicit dynamics.** The strain energy at a single output state of an explicit solve oscillates from design to design. The objective therefore uses stresses averaged over a time window (`--t-window`) near the end of the loading ramp. Check the window for your load case with `beso_objective.py`.
* **Poisson's ratio.** The value is taken from the material table. A blank field is 0, exactly as in LS-DYNA.
* **Convergence.** After the target volume is reached, the admission ratio decays geometrically to stabilise the design. The design-change criterion is therefore met after a schedule-dependent number of iterations. The objective-plateau criterion and the consensus pattern are the meaningful convergence evidence, and the log reports the overlap of the consensus with the last iterations (see [docs/ALGORITHM.md](docs/ALGORITHM.md)).
* **Linear objective.** The optimisation uses a linear-elastic bone model. Evaluate final patterns with your nonlinear/failure model (`beso_reinforcement.py --nonlinear`).

## Citation

If you use this code, please cite it using [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button) and the associated article *(reference to be added)*.

## License

[MIT](LICENSE) © 2026 Georgios Samaras
