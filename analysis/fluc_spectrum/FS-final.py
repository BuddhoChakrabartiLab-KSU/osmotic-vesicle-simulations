#!/usr/bin/env python3
"""
Mid-surface vesicle fluctuation spectrum -> kappa and surface tension sigma via 2-step fit.

We build a mid-surface r_mid(theta,phi) from head beads (type=1) using angular binning:
  r_in  = PIN percentile in each angular bin
  r_out = POUT percentile
  r_mid = 0.5*(r_in + r_out)

Then u(theta,phi) = (r_mid - R0)/R0, compute spherical-harmonic spectrum <|u_l|^2>.

Model (l>=2) with noise floor:
  <|u_l|^2> = kBT / [ kappa*(l-1)*l*(l+1)*(l+2) + (sigmaR2)*l*(l+1) ] + C

2-step fit:
  Step A (high-l): fit kappa and C with sigmaR2 fixed to 0
  Step B (low-l):  fit sigmaR2 with kappa and C fixed from Step A

Outputs:
  - spectrum_ul_midsurface-k-sig.dat  (l, mean, std)
  - vesicle_ul_midsurface_fit-k-sig.png  (plot using final parameters)

Requires: numpy, scipy, matplotlib
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # no GUI on cluster

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import sph_harm_y
from scipy.optimize import curve_fit

# =========================
# USER SETTINGS
# =========================
DUMP_FILE  = "vesicle_prod_0.lammpstrj"
HEAD_TYPE  = 1
T          = 1.1

LMAX        = 24
SKIP_FRAMES = 0
STRIDE      = 1

# Mid-surface angular grid
NTH = 24
NPH = 48

# Percentiles for inner/outer radii per angular bin
PIN  = 15
POUT = 85

# --- 2-step fit windows ---
# Step A: bending-dominated region (avoid very low l; include plateau region so C is learned)
KAPPA_LMIN = 6
KAPPA_LMAX = 20

# Step B: tension-sensitive low-l region (include l=2 if shape is stable; else start at 3)
SIGMA_LMIN = 2
SIGMA_LMAX = 6

# If you know l=2 is contaminated by global ellipsoidal modes, set SIGMA_LMIN=3.
# --------------------------

OUT_DAT = "spectrum_ul_midsurface-k-sig.dat"
OUT_PNG = "vesicle_ul_midsurface_fit-k-sig.png"
# =========================


def dump_frames(fname: str):
    with open(fname, "r") as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                raise RuntimeError("Unexpected dump format (expected ITEM: TIMESTEP)")

            f.readline()  # timestep
            f.readline()  # ITEM: NUMBER OF ATOMS
            n = int(f.readline().strip())

            f.readline()  # ITEM: BOX BOUNDS
            f.readline(); f.readline(); f.readline()

            header = f.readline().split()[2:]
            idx = {c: i for i, c in enumerate(header)}
            data = np.array([[float(x) for x in f.readline().split()] for _ in range(n)])
            yield idx, data


def angles_from_xyz(xyz: np.ndarray):
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    r = np.sqrt(x*x + y*y + z*z)
    theta = np.arccos(np.clip(z / r, -1.0, 1.0))
    phi = np.arctan2(y, x)
    phi = np.where(phi < 0, phi + 2*np.pi, phi)
    return r, theta, phi


def build_midsurface_u(r, theta, phi, nth, nph, pin, pout):
    it = np.floor(theta / np.pi * nth).astype(int)
    ip = np.floor(phi / (2*np.pi) * nph).astype(int)
    it = np.clip(it, 0, nth - 1)
    ip = np.clip(ip, 0, nph - 1)

    bins = [[[] for _ in range(nph)] for _ in range(nth)]
    for rr, a, b in zip(r, it, ip):
        bins[a][b].append(rr)

    rmid = np.full((nth, nph), np.nan, dtype=float)
    for a in range(nth):
        for b in range(nph):
            vals = bins[a][b]
            if len(vals) < 5:
                continue
            vals = np.asarray(vals, float)
            rin = np.percentile(vals, pin)
            rout = np.percentile(vals, pout)
            rmid[a, b] = 0.5 * (rin + rout)

    good = np.isfinite(rmid)
    fill_frac = float(np.mean(good))
    if not np.any(good):
        raise RuntimeError("All angular bins empty. Decrease NTH/NPH.")

    rmid_mean = float(np.nanmean(rmid))
    rmid[~good] = rmid_mean

    R0 = float(np.mean(rmid))
    u_grid = (rmid - R0) / R0

    theta_c = (np.arange(nth) + 0.5) * (np.pi / nth)
    phi_c   = (np.arange(nph) + 0.5) * (2*np.pi / nph)
    return theta_c, phi_c, u_grid, R0, fill_frac


def ul_from_u_grid(theta_c, phi_c, u_grid, lmax):
    nth = len(theta_c)
    nph = len(phi_c)
    dth = np.pi / nth
    dph = 2*np.pi / nph

    TH, PH = np.meshgrid(theta_c, phi_c, indexing="ij")
    w = np.sin(TH) * dth * dph

    Ul = np.zeros(lmax + 1, dtype=float)
    for l in range(lmax + 1):
        alm = np.zeros(2*l + 1, dtype=np.complex128)
        for j, m in enumerate(range(-l, l + 1)):
            Y = sph_harm_y(m, l, PH, TH)
            alm[j] = np.sum(u_grid * np.conjugate(Y) * w)
        Ul[l] = np.sum(np.abs(alm)**2) / (2*l + 1)
    return Ul


def Ul_model(l, kappa, sigmaR2, C, kbt):
    l = np.asarray(l, float)
    denom = (kappa * (l - 1.0) * l * (l + 1.0) * (l + 2.0)) + (sigmaR2 * l * (l + 1.0))
    return (kbt / denom) + C


def main():
    need = {"type", "x", "y", "z"}

    Ul_list, R0_list, fill_list = [], [], []
    n_used, n_seen = 0, 0

    for iframe, (idx, data) in enumerate(dump_frames(DUMP_FILE)):
        n_seen += 1
        if iframe < SKIP_FRAMES or ((iframe - SKIP_FRAMES) % STRIDE != 0):
            continue

        if not need.issubset(idx.keys()):
            raise RuntimeError(f"Dump missing columns. Need {need}, have {list(idx.keys())}")

        typ = data[:, idx["type"]].astype(int)
        sel = (typ == HEAD_TYPE)
        if not np.any(sel):
            continue

        pos = np.column_stack([data[sel, idx["x"]],
                               data[sel, idx["y"]],
                               data[sel, idx["z"]]])
        pos = pos - pos.mean(axis=0)

        r, th, ph = angles_from_xyz(pos)
        theta_c, phi_c, u_grid, R0, fill_frac = build_midsurface_u(r, th, ph, NTH, NPH, PIN, POUT)
        Ul = ul_from_u_grid(theta_c, phi_c, u_grid, LMAX)

        Ul_list.append(Ul)
        R0_list.append(R0)
        fill_list.append(fill_frac)
        n_used += 1

    if n_used < 50:
        raise RuntimeError(f"Too few usable frames ({n_used}). Aim for >=100.")

    Ul_arr  = np.vstack(Ul_list)
    Ul_mean = Ul_arr.mean(axis=0)
    Ul_std  = Ul_arr.std(axis=0, ddof=1)
    R0_mean = float(np.mean(R0_list))
    fill_mean = float(np.mean(fill_list))

    print(f"Seen frames: {n_seen}")
    print(f"Used frames: {n_used}")
    print(f"Mean R0 (mid-surface): {R0_mean:.6g}")
    print(f"Mean angular fill fraction: {fill_mean:.3f}")

    ls = np.arange(LMAX + 1)
    np.savetxt(OUT_DAT, np.column_stack([ls, Ul_mean, Ul_std]),
               header=f"# l  <|u_l|^2>  std (mid-surface NTH={NTH} NPH={NPH} PIN={PIN} POUT={POUT})")
    print(f"Wrote {OUT_DAT}")

    # Helper: safe errors
    def get_y_and_err(lmin, lmax):
        lmin = max(2, lmin)
        lmax = min(LMAX, lmax)
        lvals = np.arange(lmin, lmax + 1, dtype=float)
        y = Ul_mean[lmin:lmax + 1]
        yerr = Ul_std[lmin:lmax + 1]
        yerr = np.where((yerr <= 0) | ~np.isfinite(yerr), np.maximum(1e-12, 0.1*y), yerr)
        return lmin, lmax, lvals, y, yerr

    # -----------------------------
    # Step A: fit kappa and C with sigmaR2=0
    # -----------------------------
    k_lmin, k_lmax, l_k, y_k, yerr_k = get_y_and_err(KAPPA_LMIN, KAPPA_LMAX)

    # initial C0 from highest l values
    C0 = float(np.median(Ul_mean[max(2, int(0.7 * LMAX)) : ]))
    C0 = max(C0, 0.0)

    def fit_kappaC(l, kappa, C):
        return Ul_model(l, kappa=kappa, sigmaR2=0.0, C=C, kbt=T)

    p0_k = (10.0 * T, C0)
    bounds_k = ([1e-6, 0.0], [np.inf, np.inf])

    popt_k, pcov_k = curve_fit(
        fit_kappaC, l_k, y_k, p0=p0_k, sigma=yerr_k, absolute_sigma=True,
        bounds=bounds_k, maxfev=200000
    )
    kappa_hat, C_hat = popt_k
    kappa_err, C_err = np.sqrt(np.diag(pcov_k))

    print("\n=== Step A (fit kappa & C; sigma=0) ===")
    print(f"l-range: {k_lmin}..{k_lmax}")
    print(f"kappa = {kappa_hat:.6g} ± {kappa_err:.2g} (kBT)")
    print(f"C     = {C_hat:.6g} ± {C_err:.2g}\n")

    # -----------------------------
    # Step B: fit sigmaR2 with kappa and C fixed
    # -----------------------------
    s_lmin, s_lmax, l_s, y_s, yerr_s = get_y_and_err(SIGMA_LMIN, SIGMA_LMAX)

    def fit_sigmaR2(l, sigmaR2):
        return Ul_model(l, kappa=kappa_hat, sigmaR2=sigmaR2, C=C_hat, kbt=T)

    p0_s = (0.1 * T,)
    bounds_s = ([0.0], [np.inf])

    popt_s, pcov_s = curve_fit(
        fit_sigmaR2, l_s, y_s, p0=p0_s, sigma=yerr_s, absolute_sigma=True,
        bounds=bounds_s, maxfev=200000
    )
    sigmaR2_hat = float(popt_s[0])
    sigmaR2_err = float(np.sqrt(pcov_s[0, 0])) if pcov_s.size else np.nan

    sigma_hat = sigmaR2_hat / (R0_mean**2)
    sigma_err = sigmaR2_err / (R0_mean**2) if np.isfinite(sigmaR2_err) else np.nan

    print("=== Step B (fit sigmaR^2; kappa,C fixed) ===")
    print(f"l-range: {s_lmin}..{s_lmax}")
    print(f"sigmaR^2 = {sigmaR2_hat:.6g} ± {sigmaR2_err:.2g} (kBT)")
    print(f"sigma    = {sigma_hat:.6g} ± {sigma_err:.2g} (kBT/len^2)\n")

    # Final combined parameters
    print("=== Final (2-step) ===")
    print(f"kappa = {kappa_hat:.6g} ± {kappa_err:.2g} (kBT)")
    print(f"sigma = {sigma_hat:.6g} ± {sigma_err:.2g} (kBT/len^2)")
    print(f"C     = {C_hat:.6g} ± {C_err:.2g}\n")

    # Plot full spectrum with final parameters
    lplot = np.arange(2, LMAX + 1, dtype=float)
    yfit = Ul_model(lplot, kappa_hat, sigmaR2_hat, C_hat, T)

    plt.figure()
    plt.errorbar(ls[2:], Ul_mean[2:], yerr=Ul_std[2:], fmt="o", capsize=3, label="Measured")
    plt.plot(lplot, yfit, "-", label="2-step fit")
    plt.yscale("log")
    plt.xlabel("l")
    plt.ylabel(r"$\langle |u_l|^2 \rangle$ (avg over m)")
    plt.title("Vesicle spectrum from mid-surface (2-step fit)")
    plt.axvline(KAPPA_LMIN, alpha=0.25)
    plt.axvline(KAPPA_LMAX, alpha=0.25)
    plt.axvline(SIGMA_LMIN, alpha=0.25, linestyle="--")
    plt.axvline(SIGMA_LMAX, alpha=0.25, linestyle="--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Saved plot: {OUT_PNG}")


if __name__ == "__main__":
    main()

