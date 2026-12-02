#!/usr/bin/env python3
"""
Vesicle volume ONLY from a LAMMPS text dump (sweep-safe).

What it does (per processed frame):
  1) Reconstruct vesicle enclosed volume V_ves from membrane beads using
     voxelization + flood-fill (outside) -> inside voxels -> V_ves = N_inside_vox * dx^3

Outputs (plain text):
  • Timeseries: vesicle_volume_N{Nlabel}_timeseries.dat
  • Summary:    vesicle_volume_N{Nlabel}_summary.dat

Where Nlabel is extracted from the dump filename, e.g.
  vesicle_prod_0.lammpstrj      -> Nlabel=0
  vesicle_prod_10000.lammpstrj  -> Nlabel=10000

Averaging window:
  --start and --stop define the processed-frame indices used for summary stats:
      frames [start, stop)
  Use --start to discard equilibration.

Usage example:
  python vesicle_volume.py \
    --dump vesicle_prod_10000.lammpstrj \
    --membrane-types 1 2 \
    --dx 1.0 --dilate 1 \
    --stride 1 \
    --start 200 --stop -1
"""

from __future__ import annotations

import argparse
import math
import os
import re
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


# -------------------------
# Helpers: filename label
# -------------------------
def extract_last_integer_label(path: str) -> str:
    """Extract the LAST integer substring from the dump filename; else 'unknown'."""
    name = os.path.basename(path)
    nums = re.findall(r"\d+", name)
    return nums[-1] if nums else "unknown"


# -------------------------
# LAMMPS dump reader
# -------------------------
@dataclass
class Frame:
    timestep: int
    bounds: np.ndarray  # shape (3,2): [[xlo,xhi],[ylo,yhi],[zlo,zhi]]
    cols: List[str]
    data: np.ndarray    # shape (Natoms, ncols), float


def _readline_required(f, ctx: str) -> str:
    line = f.readline()
    if not line:
        raise EOFError(f"Unexpected EOF while reading {ctx}")
    return line.strip()


def dump_frames(path: str) -> Iterable[Frame]:
    """
    Standard LAMMPS text dump frames:
      ITEM: TIMESTEP
      t
      ITEM: NUMBER OF ATOMS
      N
      ITEM: BOX BOUNDS ...
      xlo xhi
      ylo yhi
      zlo zhi
      ITEM: ATOMS <cols...>
      N lines
    """
    with open(path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                return
            line = line.strip()
            if not line:
                continue
            if not line.startswith("ITEM: TIMESTEP"):
                raise ValueError(f"Expected 'ITEM: TIMESTEP', got: {line}")

            timestep = int(_readline_required(f, "timestep"))

            line = _readline_required(f, "NUMBER OF ATOMS header")
            if not line.startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"Expected 'ITEM: NUMBER OF ATOMS', got: {line}")
            n = int(_readline_required(f, "number of atoms"))

            line = _readline_required(f, "BOX BOUNDS header")
            if not line.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"Expected 'ITEM: BOX BOUNDS', got: {line}")

            bounds = np.zeros((3, 2), dtype=float)
            for i in range(3):
                lohi = _readline_required(f, f"box bounds line {i}").split()
                bounds[i, 0] = float(lohi[0])
                bounds[i, 1] = float(lohi[1])

            line = _readline_required(f, "ATOMS header")
            if not line.startswith("ITEM: ATOMS"):
                raise ValueError(f"Expected 'ITEM: ATOMS', got: {line}")
            cols = line.split()[2:]

            raw = []
            for _ in range(n):
                raw.append(_readline_required(f, "atom line").split())
            data = np.array(raw, dtype=float)

            yield Frame(timestep=timestep, bounds=bounds, cols=cols, data=data)


# -------------------------
# PBC-safe recentering
# -------------------------
def pbc_center_of_mass_1d(x: np.ndarray, L: float) -> float:
    """PBC-safe 1D COM in [0,L): circular mean."""
    ang = (2.0 * math.pi * x) / L
    c = float(np.mean(np.cos(ang)))
    s = float(np.mean(np.sin(ang)))
    mean_ang = math.atan2(s, c)
    if mean_ang < 0:
        mean_ang += 2.0 * math.pi
    return (mean_ang * L) / (2.0 * math.pi)


def recenter_positions(pos: np.ndarray, L: np.ndarray, ref_pos: np.ndarray) -> np.ndarray:
    """
    Shift pos so that PBC-COM of ref_pos is moved to box center.
    pos and ref_pos must be in [0,L).
    """
    com = np.array([pbc_center_of_mass_1d(ref_pos[:, i], float(L[i])) for i in range(3)], dtype=float)
    shift = 0.5 * L - com
    return (pos + shift) % L


# -------------------------
# Voxel volume reconstruction
# -------------------------
def build_solid_mask(mem_pos: np.ndarray, L: np.ndarray, dx: float, dilate: int) -> np.ndarray:
    """
    Build voxel occupancy mask for membrane beads (solid=True).
    Dilation helps close small gaps.
    """
    nxyz = np.maximum(1, (L / dx).astype(int))
    nx, ny, nz = int(nxyz[0]), int(nxyz[1]), int(nxyz[2])
    solid = np.zeros((nx, ny, nz), dtype=bool)

    idx = np.floor(mem_pos / dx).astype(int)
    idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
    idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)
    solid[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    if dilate > 0:
        for _ in range(dilate):
            s = solid
            expanded = s.copy()
            expanded[:-1, :, :] |= s[1:, :, :]
            expanded[1:, :, :] |= s[:-1, :, :]
            expanded[:, :-1, :] |= s[:, 1:, :]
            expanded[:, 1:, :] |= s[:, :-1, :]
            expanded[:, :, :-1] |= s[:, :, 1:]
            expanded[:, :, 1:] |= s[:, :, :-1]
            solid = expanded

    return solid


def flood_fill_outside(solid: np.ndarray) -> np.ndarray:
    """
    Flood-fill empty space starting from boundaries to label "outside".
    Returns outside mask (True = outside empty voxel).
    """
    nx, ny, nz = solid.shape
    outside = np.zeros_like(solid, dtype=bool)
    q: deque[Tuple[int, int, int]] = deque()

    def try_push(i: int, j: int, k: int):
        if not solid[i, j, k] and not outside[i, j, k]:
            outside[i, j, k] = True
            q.append((i, j, k))

    # seed with boundary empty voxels
    for i in range(nx):
        for j in range(ny):
            try_push(i, j, 0)
            try_push(i, j, nz - 1)
    for i in range(nx):
        for k in range(nz):
            try_push(i, 0, k)
            try_push(i, ny - 1, k)
    for j in range(ny):
        for k in range(nz):
            try_push(0, j, k)
            try_push(nx - 1, j, k)

    neigh = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    while q:
        i, j, k = q.popleft()
        for di, dj, dk in neigh:
            ii, jj, kk = i + di, j + dj, k + dk
            if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
                try_push(ii, jj, kk)

    return outside


# -------------------------
# Stats
# -------------------------
def mean_std_stderr(x: np.ndarray) -> Tuple[float, float, float, int]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else 0.0
    stderr = float(std / math.sqrt(n)) if n > 1 else 0.0
    return mean, std, stderr, n


# -------------------------
# Main
# -------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="LAMMPS dump file (text)")
    ap.add_argument("--membrane-types", nargs="+", type=int, required=True, help="Atom types for membrane beads")
    ap.add_argument("--dx", type=float, default=1.0, help="voxel size (default 1.0)")
    ap.add_argument("--dilate", type=int, default=1, help="voxel dilation steps (default 1)")
    ap.add_argument("--stride", type=int, default=1, help="process every STRIDE-th frame (default 1)")
    ap.add_argument("--max-frames", type=int, default=0, help="if >0, stop after this many processed frames")
    ap.add_argument("--start", type=int, default=0, help="start processed-frame index for averaging (inclusive)")
    ap.add_argument("--stop", type=int, default=-1, help="stop processed-frame index for averaging (exclusive), -1=end")
    ap.add_argument("--out", default="", help="timeseries .dat (default auto-named by N from filename)")
    ap.add_argument("--summary", default="", help="summary .dat (default auto-named by N from filename)")
    args = ap.parse_args()

    label = extract_last_integer_label(args.dump)
    if not args.out:
        args.out = f"vesicle_volume-2_N{label}_timeseries.dat"
    if not args.summary:
        args.summary = f"vesicle_volume-2_N{label}_summary.dat"

    mem_types = set(args.membrane_types)

    rows: List[Tuple[int, int, float]] = []  # frame_idx, timestep, V_ves
    processed = 0
    seen = 0

    for fr in dump_frames(args.dump):
        seen += 1
        if (seen - 1) % args.stride != 0:
            continue

        processed += 1
        if args.max_frames > 0 and processed > args.max_frames:
            break

        cols = fr.cols
        ci: Dict[str, int] = {c: i for i, c in enumerate(cols)}
        if "type" not in ci:
            raise ValueError(f"Dump missing 'type' column. Have: {cols}")

        # box and positions in [0,L)
        box_lo = fr.bounds[:, 0]
        box_hi = fr.bounds[:, 1]
        L = box_hi - box_lo

        if all(c in ci for c in ("x", "y", "z")):
            pos = fr.data[:, [ci["x"], ci["y"], ci["z"]]].astype(float)
            pos = (pos - box_lo) % L
        elif all(c in ci for c in ("xs", "ys", "zs")):
            xs = fr.data[:, ci["xs"]]
            ys = fr.data[:, ci["ys"]]
            zs = fr.data[:, ci["zs"]]
            pos = np.stack([xs * L[0], ys * L[1], zs * L[2]], axis=1) % L
        else:
            raise ValueError(f"Need either x y z or xs ys zs. Have: {cols}")

        types = fr.data[:, ci["type"]].astype(int)
        mem_mask = np.isin(types, list(mem_types))
        mem_pos = pos[mem_mask]

        if mem_pos.shape[0] < 10:
            raise ValueError("Too few membrane atoms found. Check --membrane-types.")

        # Recenter to keep vesicle away from boundaries for flood fill
        pos_c = recenter_positions(pos, L=L, ref_pos=mem_pos)
        mem_pos_c = pos_c[mem_mask]

        solid = build_solid_mask(mem_pos_c, L=L, dx=args.dx, dilate=args.dilate)
        outside = flood_fill_outside(solid)
        inside = (~solid) & (~outside)

        V_ves = float(np.count_nonzero(inside) * (args.dx ** 3))
        rows.append((processed - 1, fr.timestep, V_ves))

    if not rows:
        raise RuntimeError("No frames processed. Check your dump file, --stride, or --max-frames.")

    # -------------------------
    # Write timeseries .dat
    # -------------------------
    with open(args.out, "w") as f:
        f.write(f"# Dump file: {args.dump}\n")
        f.write(f"# Label (from filename): {label}\n")
        f.write(f"# dx={args.dx}  dilate={args.dilate}  stride={args.stride}\n")
        f.write("# Columns: frame timestep V_vesicle\n")
        for frame_i, ts, V in rows:
            f.write(f"{frame_i} {ts} {V:.6f}\n")

    # -------------------------
    # Summary stats over window
    # -------------------------
    start = max(0, args.start)
    stop = (len(rows) if args.stop < 0 else min(len(rows), args.stop))
    if stop <= start:
        raise ValueError(f"Invalid averaging window: start={start}, stop={stop}, nframes={len(rows)}")

    window = rows[start:stop]
    Varr = np.array([r[2] for r in window], dtype=float)

    with open(args.summary, "w") as f:
        f.write(f"# Dump file: {args.dump}\n")
        f.write(f"# Label (from filename): {label}\n")
        f.write(f"# Averaging window (processed frames): [{start}, {stop})  (n={stop-start})\n")
        f.write(f"# dx={args.dx}  dilate={args.dilate}  stride={args.stride}\n\n")

        mean, std, stderr, n = mean_std_stderr(Varr)
        f.write(f"V_vesicle_mean   {mean:.6f}\n")
        f.write(f"V_vesicle_std    {std:.6f}\n")
        f.write(f"V_vesicle_stderr {stderr:.6f}\n")
        f.write(f"V_vesicle_n      {n}\n")

    print("Wrote:")
    print(f"  {args.out}")
    print(f"  {args.summary}")


if __name__ == "__main__":
    main()

