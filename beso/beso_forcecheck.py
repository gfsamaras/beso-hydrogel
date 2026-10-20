#!/usr/bin/env python3
"""
beso_forcecheck.py  --  is the explicit solution quasi-static?  what is the stiffness?
=====================================================================================

    python beso_forcecheck.py <run folder> [<run folder> ...] [--t-eval 3.0] [--out forcecheck]

Reads <run folder>/binout (the LAST solve in that folder) and writes <out>.png with
  (1) contact force between the femur and each pad vs time        (RCFORC)
  (2) force vs prescribed pad displacement (curve 30000000 of BCs2_S2S.k)
  (3) energies vs time: internal, kinetic, external work, damping  (GLSTAT)
and prints, at t-eval:
  F            resultant contact force on the head pad (kN)
  K_force      F / delta                                  (kN/mm)
  K_work       2 W_ext / delta^2                          (kN/mm)
  K_slope      slope of F vs delta over the last 1 ms     (kN/mm)
  KE/IE        kinetic / internal energy (should be < ~0.05 for a quasi-static result)

Units kg-mm-ms: force kN, energy J, stiffness kN/mm.
"""
import argparse
import os

import numpy as np


def delta_of_t(t):
    """Pad displacement (mm): curve 30000000 in BCs2_S2S.k, linearly interpolated as LS-DYNA does."""
    ta = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 10.0, 20.0]
    da = [0.0, 0.0278, 0.11, 0.25, 0.44, 0.7, 1.0, 8.0, 18.0]
    return np.interp(np.asarray(t, float), ta, da)


def read(b, *path):
    try:
        return np.asarray(b.read(*path))
    except Exception:
        return None


def analyse(folder, t_eval, delta_override=None):
    from lasso.dyna import Binout
    b = Binout(os.path.join(folder, "binout"))
    out = {"folder": folder}
    # ---- contact forces
    rc = {}
    t_rc = read(b, "rcforc", "time")
    ids = read(b, "rcforc", "ids")
    fx, fy, fz = (read(b, "rcforc", k) for k in ("x_force", "y_force", "z_force"))
    if t_rc is not None and fx is not None:
        t_rc = np.atleast_1d(t_rc)
        fx, fy, fz = (np.atleast_2d(a) for a in (fx, fy, fz))
        if fx.shape[0] != len(t_rc):
            fx, fy, fz = fx.T, fy.T, fz.T
        ids_ = np.atleast_2d(ids)[0] if ids is not None else np.arange(fx.shape[1])
        side = read(b, "rcforc", "side")
        side_ = np.atleast_2d(side)[0] if side is not None else np.zeros(fx.shape[1])
        for j in range(fx.shape[1]):
            rc[f"interface {int(ids_[j])} side {int(side_[j])}"] = np.c_[fx[:, j], fy[:, j], fz[:, j]]
    out["t_rc"], out["rc"] = t_rc, rc
    # ---- energies
    t_gl = read(b, "glstat", "time")
    out["t_gl"] = t_gl
    for k in ("internal_energy", "kinetic_energy", "external_work", "total_energy",
              "system_damping_energy", "sliding_interface_energy", "hourglass_energy"):
        out[k] = read(b, "glstat", k)
    # ---- numbers at t_eval
    d_eval = delta_override if delta_override else float(delta_of_t(t_eval))
    print(f"\n=== {folder}   (t = {t_eval} ms, delta = {d_eval:.3f} mm)")
    t_end = max(float(np.max(t_gl)) if t_gl is not None else 0.0, float(np.max(t_rc)) if t_rc is not None else 0.0)
    print(f"  binout covers t = 0 ... {t_end:.3f} ms")
    if t_end < t_eval - 1e-6:
        print(f"  !! the run has not reached t = {t_eval} ms (still running, or stopped early):"
              f" the numbers below are NOT at t_eval -- evaluating at t = {t_end:.3f} ms instead")
        t_eval = t_end
        d_eval = float(delta_of_t(t_eval))
    if t_gl is not None and out["external_work"] is not None:
        W = float(np.interp(t_eval, t_gl, out["external_work"]))
        IE = float(np.interp(t_eval, t_gl, out["internal_energy"]))
        KE = float(np.interp(t_eval, t_gl, out["kinetic_energy"]))
        print(f"  W_ext = {W:.4f} J   IE = {IE:.4f} J   KE = {KE:.5f} J   KE/IE = {KE / max(IE, 1e-12):.4f}")
        print(f"  K_work  = 2 W/delta^2 = {2 * W / d_eval ** 2:.3f} kN/mm")
        out["K_work"] = 2 * W / d_eval ** 2
    if rc:
        print("  contact forces at t_eval (kN):")
        best = None
        for name, F in rc.items():
            Fe = np.array([np.interp(t_eval, t_rc, F[:, i]) for i in range(3)])
            print(f"    {name:28s} Fx={Fe[0]:8.4f}  Fy={Fe[1]:8.4f}  Fz={Fe[2]:8.4f}  |F|={np.linalg.norm(Fe):8.4f}")
            if best is None or abs(Fe[0]) > abs(best[1][0]):
                best = (name, Fe, F)
        name, Fe, F = best
        Fx = np.abs(F[:, 0])
        sel = (t_rc >= t_eval - 1.0) & (t_rc <= t_eval + 1e-9)
        k_slope = np.polyfit(delta_of_t(t_rc[sel]), Fx[sel], 1)[0] if sel.sum() > 2 else np.nan
        print(f"  using '{name}' (largest x-force):")
        print(f"  K_force = |Fx|/delta = {abs(Fe[0]) / d_eval:.3f} kN/mm   K_slope (last 1 ms) = {k_slope:.3f} kN/mm")
        out["K_force"], out["K_slope"], out["main"] = abs(Fe[0]) / d_eval, k_slope, name
    else:
        print("  no rcforc data found in binout")
    return out


def plot(results, t_eval, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for r in results:
        lab = os.path.basename(os.path.normpath(r["folder"]))
        if r["rc"]:
            F = r["rc"][r["main"]]
            ax[0].plot(r["t_rc"], np.abs(F[:, 0]), lw=1.2, label=lab)
            ax[1].plot(delta_of_t(r["t_rc"]), np.abs(F[:, 0]), lw=1.2, label=lab)
        if r["t_gl"] is not None and r["internal_energy"] is not None:
            l, = ax[2].plot(r["t_gl"], r["internal_energy"], lw=1.2, label=f"{lab}: internal")
            ax[2].plot(r["t_gl"], r["external_work"], lw=1, ls="--", color=l.get_color(), label="external work")
            ax[2].plot(r["t_gl"], r["kinetic_energy"], lw=1, ls=":", color=l.get_color(), label="kinetic")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].axvline(t_eval, color="k", lw=0.8, ls="--")
    ax[0].set(xlabel="time (ms)", ylabel="|F_x| head-pad contact (kN)", title="contact force")
    ax[1].set(xlabel="pad displacement δ (mm)", ylabel="|F_x| (kN)", title="force–displacement")
    ax[2].set(xlabel="time (ms)", ylabel="energy (J)", title="energies (GLSTAT)")
    ax[0].legend(fontsize=8)
    ax[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print(f"\nplot written to {png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--t-eval", type=float, default=3.0)
    p.add_argument("--out", default="forcecheck")
    a = p.parse_args()
    res = [analyse(f, a.t_eval) for f in a.folders]
    plot(res, a.t_eval, a.out + ".png")
