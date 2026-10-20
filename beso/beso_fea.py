"""
beso_fea.py  --  everything that touches the LS-DYNA solver
==============================================================

Three jobs:
  1. run_fea()        launch LS-DYNA (SLURM cluster, or directly on a workstation),
                      wait for it, and make SURE it finished normally;
  2. read_elout()     read the element stresses of the final state from `binout`;
  3. read_ext_work()  read the external work from `glstat` (logged for reference).

SAFETY CHECKS THAT THE ORIGINAL SCRIPTS LACKED
----------------------------------------------
 * Old result files are deleted BEFORE every run.  Previously, if a run failed
   (the folder `Troubles/` contains several "E r r o r termination" logs), the
   optimiser silently read the stale `binout` of the previous iteration and
   carried on as if nothing had happened.
 * After the run, `messag` must contain the "N o r m a l  t e r m i n a t i o n"
   banner, otherwise a RuntimeError is raised and the optimisation stops.  The
   state is saved every iteration, so after fixing the problem you simply
   restart the script and it resumes.
 * The time of the state that is read is compared with the termination time.
"""

import glob
import os
import re
import subprocess

import numpy as np

# files created by LS-DYNA that must not survive from one iteration to the next
STALE_PATTERNS = ["binout*", "messag", "d3hsp", "d3dump*", "d3plot*", "d3full*",
                  "status.out", "glstat", "matsum", "rcforc", "secforc", "nodout",
                  "elout", "eloutdet", "nodfor", "rbdout", "sleout", "spcforc", "swforc"]

NORMAL = re.compile(r"N\s*o\s*r\s*m\s*a\s*l\s+t\s*e\s*r\s*m\s*i\s*n\s*a\s*t\s*i\s*o\s*n")
ERROR = re.compile(r"E\s*r\s*r\s*o\s*r\s+t\s*e\s*r\s*m\s*i\s*n\s*a\s*t\s*i\s*o\s*n")


def clean_outputs(workdir):
    """Delete the result files of the previous run (see module docstring)."""
    for pat in STALE_PATTERNS:
        for f in glob.glob(os.path.join(workdir, pat)):
            try:
                os.remove(f)
            except OSError:
                pass


def check_termination(workdir):
    """Raise RuntimeError unless LS-DYNA reports a normal termination."""
    msg = os.path.join(workdir, "messag")
    if not os.path.exists(msg):
        raise RuntimeError("no 'messag' file after the run: the solver did not start "
                           "(check output.txt / error.txt and the licence settings)")
    with open(msg, errors="ignore") as f:
        text = f.read()
    if ERROR.search(text):
        raise RuntimeError("LS-DYNA finished with 'E r r o r  t e r m i n a t i o n' "
                           "-- see messag / d3hsp in the working directory")
    if not NORMAL.search(text):
        raise RuntimeError("no 'N o r m a l  t e r m i n a t i o n' banner in messag "
                           "(run killed by wall time or out of memory?)")


def prepare_mesh_or_reuse(write_new_mesh, out_mesh, workdir, allow_reuse):
    """Write the mesh of the current design and decide whether a solve is needed.

    `write_new_mesh(path)` writes the current design's mesh to `path`.
    With `allow_reuse` (option --reuse-results, first iteration after a restart
    only) the existing result in `workdir` is reused instead of solving again if
      * the mesh in the folder is byte-identical to the current design's mesh,
      * LS-DYNA terminated normally (messag), and
      * binout is newer than that mesh (so it was computed from it).
    This avoids re-running a finished simulation when the optimiser stopped
    AFTER the solve (e.g. a Python problem while reading the results).
    Returns True if the existing result is reused.
    """
    import filecmp
    new = out_mesh + ".new"
    write_new_mesh(new)
    if allow_reuse and os.path.exists(out_mesh) and filecmp.cmp(new, out_mesh, shallow=False):
        b = os.path.join(workdir, "binout")
        try:
            check_termination(workdir)
            ok = os.path.exists(b) and os.path.getmtime(b) > os.path.getmtime(out_mesh)
        except RuntimeError:
            ok = False
        if ok:
            os.remove(new)                  # keep the existing mesh (and its time stamp)
            return True
    os.replace(new, out_mesh)
    return False


def launch_fea(cfg, workdir="."):
    """Start one solver run in `workdir` WITHOUT waiting for it.

    Returns (process, cmd).  Used directly by the multi-angle driver, which
    launches all fall angles first and then waits for all of them, so the
    angles run in parallel on the cluster.

    cfg["mode"] == "slurm":  `sbatch --wait submit.sh`  -- sbatch blocks until the
                             job has left the queue and returns the job's exit code,
                             so there is no polling loop hammering the scheduler.
                             (The job runs with `workdir` as its working directory.)
    cfg["mode"] == "local":  run the solver executable directly (workstation).
    """
    clean_outputs(workdir)
    if cfg["mode"] == "slurm":
        cmd = ["sbatch", "--wait", "-J", cfg.get("job_name", "beso_fea"),
               "-o", cfg.get("stdout", "output.txt"),
               "-e", cfg.get("stderr", "error.txt"), cfg.get("slurm_script", "submit.sh")]
    elif cfg["mode"] == "local":
        cmd = [cfg["solver"], f"i={cfg.get('model', 'RunFemur.dyn')}",
               f"ncpu={cfg.get('ncpu', 8)}", f"memory={cfg.get('memory', '900m')}"]
        os.environ.setdefault("LSTC_LICENSE", "network")
    else:
        raise ValueError(f"unknown mode {cfg['mode']!r} (use 'slurm' or 'local')")
    return subprocess.Popen(cmd, cwd=workdir), cmd


def wait_fea(proc, cmd, workdir="."):
    """Wait for a run started by `launch_fea` and verify that it terminated normally."""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"solver command failed with exit code {rc}: {' '.join(cmd)} (in {workdir})")
    check_termination(workdir)


RETRIES = int(os.environ.get("BESO_RETRIES", "3"))      # extra attempts after a failed solve
RETRY_WAIT = float(os.environ.get("BESO_RETRY_WAIT", "120"))   # seconds between attempts


def keep_failed_logs(workdir, attempt):
    """Keep output/error/messag of a failed attempt as *_failN.* (they are overwritten by the retry)."""
    import shutil
    for f in ("output.txt", "error.txt", "messag"):
        src = os.path.join(workdir, f)
        if os.path.exists(src):
            root, ext = os.path.splitext(f)
            shutil.copyfile(src, os.path.join(workdir, f"{root}_fail{attempt}{ext or '.txt'}"))


def run_fea(cfg, workdir=".", retries=None, wait=None):
    """Run RunFemur.dyn, wait for it and verify the outcome (single-angle driver).

    A failed solve (licence not available, node problem, solver killed) is retried up to
    `retries` times (env BESO_RETRIES, default 3) after `wait` seconds (BESO_RETRY_WAIT, 120),
    so a transient cluster problem does not stop a multi-day optimisation."""
    import time
    retries = RETRIES if retries is None else retries
    wait = RETRY_WAIT if wait is None else wait
    for attempt in range(retries + 1):
        proc, cmd = launch_fea(cfg, workdir)
        try:
            wait_fea(proc, cmd, workdir)
            return
        except RuntimeError as e:
            if attempt == retries:
                raise
            keep_failed_logs(workdir, attempt + 1)
            print(f"solver attempt {attempt + 1} failed ({e}); retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)


def _last(a):
    """lasso returns arrays shaped (n_states, n_elements); some versions return a
    1-D array when only one state exists.  Always return the LAST state, 1-D."""
    a = np.asarray(a)
    return a[-1] if a.ndim > 1 else a


def read_elout(binout_path, tend=None, t_eval=None, t_window=None):
    """Read the stress tensor of every solid element from `binout`.

    t_window = (t0, t1): AVERAGE the stresses over all output states with t0 <= t <= t1
                    (option --t-window).  Recommended: an explicit run oscillates, so the
                    stresses of a single state carry dynamic noise that changes from design to
                    design; the average over a window of the loading (e.g. pad displacement
                    1.5-2.5 mm) is a quasi-static measure.  Needs at least 3 states in the
                    window (set TINT accordingly, e.g. --tint 0.25).
    t_eval = None : the LAST output state (original behaviour)
    t_eval = t    : the output state at time t (option --t-eval).
                    A run that stopped before t raises an error.

    Returns (ids, sig, t) with ids (n,), sig (n,6) in the order
    xx, yy, zz, xy, yz, zx, and the time of the state used (mean time for a window).

    Needs `*DATABASE_ELOUT` + `*DATABASE_HISTORY_SOLID_SET` (Result_set.k) to
    cover all design elements.
    """
    from lasso.dyna import Binout       # imported here so the rest of the package
    b = Binout(binout_path)             # (and the unit tests) work without lasso
    try:
        times = np.atleast_1d(np.asarray(b.read("elout", "solid", "time"), float))
    except Exception:                   # time vector not stored under 'solid' in this lasso version
        times = None
    comps = ["sig_xx", "sig_yy", "sig_zz", "sig_xy", "sig_yz", "sig_zx"]

    if t_window is not None:
        if times is None:
            raise RuntimeError("--t-window needs the elout time vector, which this binout/lasso version does not provide")
        t0, t1 = t_window
        sel = np.where((times >= t0 - 1e-6) & (times <= t1 + 1e-6))[0]
        if len(sel) < 3:
            raise RuntimeError(f"only {len(sel)} elout state(s) in the window {t0:g}-{t1:g} "
                               f"(states: {np.round(times, 4).tolist()}): the run stopped early or TINT is too coarse")
        ids_all = np.asarray(b.read("elout", "solid", "ids"))
        ids = (ids_all[sel[0]] if ids_all.ndim > 1 else ids_all).astype(np.int64)
        sig = np.zeros((len(ids), 6))
        for j, c in enumerate(comps):
            a = np.asarray(b.read("elout", "solid", c))
            sig[:, j] = a[sel].mean(axis=0)
        return ids, sig, float(times[sel].mean())

    if t_eval is None:
        idx = -1
    else:
        if times is None:
            raise RuntimeError("--t-eval needs the elout time vector, which this binout/lasso version does not provide")
        idx = int(np.argmin(np.abs(times - t_eval)))
        if abs(times[idx] - t_eval) > 1e-3 * max(1.0, abs(t_eval)):
            raise RuntimeError(f"no elout state at t={t_eval:g} (states: {np.round(times, 4).tolist()}); "
                               "the run stopped earlier or TINT does not divide t_eval -- lower --t-eval")

    def pick(a):
        a = np.asarray(a)
        return a[idx] if a.ndim > 1 else a

    ids = pick(b.read("elout", "solid", "ids")).astype(np.int64)
    sig = np.column_stack([pick(b.read("elout", "solid", c)) for c in comps])
    t = float(times[idx]) if times is not None else None
    if t_eval is None and tend is not None and t is not None and abs(t - tend) > 1e-6 * max(1.0, abs(tend)):
        print(f"WARNING: last elout state is at t={t:g} but TEND={tend:g} (the run stopped early, e.g. DTMIN in "
              "*CONTROL_TERMINATION, or TINT does not divide TEND); consider --t-eval / --t-window")
    return ids, sig, t


def read_ext_work(binout_path, t_eval=None, t_window=None):
    """External work from glstat at t_eval, its mean over t_window, or the final state; logged only."""
    try:
        from lasso.dyna import Binout
        b = Binout(binout_path)
        w = np.atleast_1d(np.asarray(b.read("glstat", "external_work"), float))
        t = np.atleast_1d(np.asarray(b.read("glstat", "time"), float))
        if t_window is not None:
            sel = (t >= t_window[0] - 1e-6) & (t <= t_window[1] + 1e-6)
            return float(w[sel].mean()) if sel.any() else float("nan")
        if t_eval is None:
            return float(w[-1])
        return float(np.interp(t_eval, t, w))
    except Exception:                    # purely informational
        return float("nan")
