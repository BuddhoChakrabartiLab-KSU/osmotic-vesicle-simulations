#!/usr/bin/env python3
"""
Compute vesicle mid-surface asphericity from ONE production LAMMPS dump file.

Input:
  vesicle_prod_${NPART}.lammpstrj

Output:
  asphericity_${NPART}.dat

Assumes dump columns include:
  id type x y z

Example:
  python3 asphericity_prod.py \
      --prod vesicle_prod_10000.lammpstrj \
      --type 2 \
      --n 10000 \
      -o asphericity_10000.dat
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


# ----------------------------
# LAMMPS dump helpers
# ----------------------------
def read_required_line(f, context: str) -> str:
    line = f.readline()
    if not line:
        raise EOFError(f"Unexpected EOF while reading {context}")
    return line


def parse_box_bounds(f) -> np.ndarray:
    bounds = []

    for _ in range(3):
        lo, hi = read_required_line(f, "BOX BOUNDS line").split()[:2]
        bounds.append([float(lo), float(hi)])

    return np.array(bounds, dtype=float)


def read_frames_xyz_type(
    dump_path: str,
    bead_type: int,
    stride: int = 1,
) -> tuple[list[int], list[np.ndarray]]:
    """
    Read timesteps and selected bead positions from a LAMMPS text dump.

    Returns:
      timesteps: list of timesteps
      positions: list of arrays, each with shape (N_selected, 3)
    """
    timesteps: list[int] = []
    positions: list[np.ndarray] = []

    with Path(dump_path).open("r") as f:
        frame_idx = 0

        while True:
            line = f.readline()

            if not line:
                break

            if not line.startswith("ITEM: TIMESTEP"):
                continue

            ts = int(read_required_line(f, "TIMESTEP value").strip())

            _ = read_required_line(f, "NUMBER OF ATOMS header")
            natoms = int(read_required_line(f, "NUMBER OF ATOMS value").strip())

            _ = read_required_line(f, "BOX BOUNDS header")
            _bounds = parse_box_bounds(f)

            hdr = read_required_line(f, "ATOMS header").strip()
            cols = hdr.split()[2:]
            col_index = {c: i for i, c in enumerate(cols)}

            for need in ("type", "x", "y", "z"):
                if need not in col_index:
                    raise ValueError(
                        f"{dump_path}: missing required column '{need}'. "
                        f"Found columns: {cols}"
                    )

            type_col = col_index["type"]
            x_col = col_index["x"]
            y_col = col_index["y"]
            z_col = col_index["z"]

            if frame_idx % stride != 0:
                for _ in range(natoms):
                    _ = read_required_line(f, "skipped atom line")
                frame_idx += 1
                continue

            pos = []

            for _ in range(natoms):
                parts = read_required_line(f, "atom line").split()

                atype = int(float(parts[type_col]))

                if atype != bead_type:
                    continue

                x = float(parts[x_col])
                y = float(parts[y_col])
                z = float(parts[z_col])

                pos.append((x, y, z))

            timesteps.append(ts)
            positions.append(np.asarray(pos, dtype=float))

            frame_idx += 1

    return timesteps, positions


# ----------------------------
# Mid-surface construction
# ----------------------------
def sph_angles(v: np.ndarray):
    r = np.linalg.norm(v, axis=1)

    z = np.clip(v[:, 2] / np.maximum(r, 1e-15), -1.0, 1.0)

    theta = np.arccos(z)
    phi = np.mod(np.arctan2(v[:, 1], v[:, 0]), 2.0 * np.pi)

    return r, theta, phi


def build_mid_surface_points(
    pos: np.ndarray,
    n_theta: int,
    n_phi: int,
    min_per_side: int,
) -> np.ndarray:
    """
    Build mid-surface point cloud using angular binning.

    Tail beads are split into inner and outer leaflets by median radius.
    For each angular bin, the midpoint between inner and outer leaflet radius is used.
    """
    if pos.shape[0] < 10:
        return np.empty((0, 3), dtype=float)

    com = pos.mean(axis=0)

    v = pos - com
    r, theta, phi = sph_angles(v)

    r_med = np.median(r)

    inner = r < r_med
    outer = ~inner

    it = np.clip((theta / np.pi * n_theta).astype(int), 0, n_theta - 1)
    ip = np.clip((phi / (2.0 * np.pi) * n_phi).astype(int), 0, n_phi - 1)

    bin_id = it * n_phi + ip
    nbins = n_theta * n_phi

    u = v / np.maximum(r[:, None], 1e-15)

    def accum(mask: np.ndarray):
        ids = bin_id[mask]

        rsum = np.bincount(ids, weights=r[mask], minlength=nbins)
        cnt = np.bincount(ids, minlength=nbins).astype(int)

        ux = np.bincount(ids, weights=u[mask, 0], minlength=nbins)
        uy = np.bincount(ids, weights=u[mask, 1], minlength=nbins)
        uz = np.bincount(ids, weights=u[mask, 2], minlength=nbins)

        usum = np.vstack([ux, uy, uz]).T

        return rsum, cnt, usum

    rsum_in, cnt_in, u_in = accum(inner)
    rsum_out, cnt_out, u_out = accum(outer)

    good = (cnt_in >= min_per_side) & (cnt_out >= min_per_side)

    if not np.any(good):
        return np.empty((0, 3), dtype=float)

    r_in = rsum_in[good] / cnt_in[good]
    r_out = rsum_out[good] / cnt_out[good]

    r_mid = 0.5 * (r_in + r_out)

    u_mid = u_in[good] + u_out[good]
    u_mid /= np.maximum(np.linalg.norm(u_mid, axis=1)[:, None], 1e-15)

    mid = com + r_mid[:, None] * u_mid

    return mid


# ----------------------------
# Inertia and shape metrics
# ----------------------------
def inertia_tensor(points: np.ndarray) -> np.ndarray:
    com = points.mean(axis=0)

    x = points - com

    x0 = x[:, 0]
    x1 = x[:, 1]
    x2 = x[:, 2]

    Ixx = np.sum(x1 * x1 + x2 * x2)
    Iyy = np.sum(x0 * x0 + x2 * x2)
    Izz = np.sum(x0 * x0 + x1 * x1)

    Ixy = -np.sum(x0 * x1)
    Ixz = -np.sum(x0 * x2)
    Iyz = -np.sum(x1 * x2)

    I = np.array(
        [
            [Ixx, Ixy, Ixz],
            [Ixy, Iyy, Iyz],
            [Ixz, Iyz, Izz],
        ],
        dtype=float,
    )

    return I


def shape_metrics_from_I(evals_desc: np.ndarray):
    """
    Compute AI, kappa2, and P from descending inertia eigenvalues.
    """
    I1, I2, I3 = evals_desc

    Itot = I1 + I2 + I3

    if Itot <= 0:
        return np.nan, np.nan, np.nan

    AI = (
        (I1 - I2) ** 2
        + (I2 - I3) ** 2
        + (I3 - I1) ** 2
    ) / (Itot ** 2)

    kappa2 = 1.5 * ((I1 * I1 + I2 * I2 + I3 * I3) / (Itot * Itot)) - 0.5

    Ibar = Itot / 3.0

    q1 = I1 - Ibar
    q2 = I2 - Ibar
    q3 = I3 - Ibar

    J2 = q1 * q1 + q2 * q2 + q3 * q3
    J3 = q1 * q2 * q3

    if J2 <= 1e-30:
        P = 0.0
    else:
        P = (3.0 * np.sqrt(6.0) * J3) / (J2 ** 1.5)

    return AI, kappa2, P


def compute_series(
    timesteps: list[int],
    positions: list[np.ndarray],
    n_theta: int,
    n_phi: int,
    min_per_side: int,
):
    """
    Compute mid-surface inertia metrics for each production frame.
    """
    Nmid_list = []
    I1_list = []
    I2_list = []
    I3_list = []
    AI_list = []
    k2_list = []
    P_list = []

    for ts, pos in zip(timesteps, positions):
        mid = build_mid_surface_points(
            pos,
            n_theta=n_theta,
            n_phi=n_phi,
            min_per_side=min_per_side,
        )

        Nmid_list.append(int(mid.shape[0]))

        if mid.shape[0] < 3:
            I1_list.append(np.nan)
            I2_list.append(np.nan)
            I3_list.append(np.nan)

            AI_list.append(np.nan)
            k2_list.append(np.nan)
            P_list.append(np.nan)

            continue

        I = inertia_tensor(mid)

        evals = np.linalg.eigvalsh(I)
        evals = np.sort(evals)[::-1]

        AI, kappa2, P = shape_metrics_from_I(evals)

        I1_list.append(float(evals[0]))
        I2_list.append(float(evals[1]))
        I3_list.append(float(evals[2]))

        AI_list.append(float(AI))
        k2_list.append(float(kappa2))
        P_list.append(float(P))

    return (
        timesteps,
        Nmid_list,
        I1_list,
        I2_list,
        I3_list,
        AI_list,
        k2_list,
        P_list,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prod",
        required=True,
        help="Production dump file, for example vesicle_prod_10000.lammpstrj",
    )

    parser.add_argument(
        "--type",
        type=int,
        default=2,
        help="Bead type to use. Default: 2",
    )

    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="NPART value written to output file",
    )

    parser.add_argument(
        "-o",
        "--out",
        required=True,
        help="Output .dat file, for example asphericity_10000.dat",
    )

    parser.add_argument("--ntheta", type=int, default=30)
    parser.add_argument("--nphi", type=int, default=60)
    parser.add_argument("--min_per_side", type=int, default=3)

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every stride-th frame. Default: 1",
    )

    args = parser.parse_args()

    prod_ts, prod_pos = read_frames_xyz_type(
        args.prod,
        bead_type=args.type,
        stride=args.stride,
    )

    if len(prod_ts) == 0:
        raise RuntimeError(f"No frames were read from {args.prod}")

    print(f"[info] Read {len(prod_ts)} production frames from: {args.prod}")

    series = compute_series(
        prod_ts,
        prod_pos,
        n_theta=args.ntheta,
        n_phi=args.nphi,
        min_per_side=args.min_per_side,
    )

    time = np.array(series[0], dtype=float)
    Nmid = np.array(series[1], dtype=float)
    I1 = np.array(series[2], dtype=float)
    I2 = np.array(series[3], dtype=float)
    I3 = np.array(series[4], dtype=float)
    AI = np.array(series[5], dtype=float)
    k2 = np.array(series[6], dtype=float)
    P = np.array(series[7], dtype=float)

    order = np.argsort(time)

    time = time[order]
    Nmid = Nmid[order]
    I1 = I1[order]
    I2 = I2[order]
    I3 = I3[order]
    AI = AI[order]
    k2 = k2[order]
    P = P[order]

    out_path = Path(args.out)

    with out_path.open("w") as out:
        out.write("# n timestep Nmid I1 I2 I3 AI kappa2 P\n")

        for t, nm, a1, a2, a3, ai, kk, pp in zip(
            time, Nmid, I1, I2, I3, AI, k2, P
        ):
            out.write(
                f"{args.n:d} {int(t):d} {int(nm):d} "
                f"{a1:.8e} {a2:.8e} {a3:.8e} "
                f"{ai:.8e} {kk:.8e} {pp:.8e}\n"
            )

    print(f"[ok] Wrote: {out_path}")


if __name__ == "__main__":
    main()
