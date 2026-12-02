#!/usr/bin/env python3
"""
Analyze vesicle shape from a LAMMPS text dump.

What this script does:
  1) reads a standard LAMMPS dump file
  2) selects membrane beads by atom type
  3) recenters the vesicle using a PBC-safe center of mass
  4) calculates global shape measures from the gyration tensor
  5) calculates radial thickness and asymmetry measures
  6) classifies each frame into a simple shape label

Shape labels:
  sphere
  near_sphere
  prolate
  prolate_transition
  oblate
  oblate_discocyte_transition
  discocyte
  discocyte_stomatocyte_transition
  stomatocyte
  irregular/intermediate
  unknown

Notes:
  - This script assumes an orthorhombic box.
  - It works with x y z, xu yu zu, or xs ys zs columns.
  - Thresholds are empirical and may need small tuning for your data.

Usage:
  python analyze_vesicle_shape.py \
      --dump ../vesicle_prod_10000.lammpstrj \
      --membrane-types 1 2 \
      --stride 1 \
      --start 200 \
      --stop -1 \
      --outdir .
"""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


# ------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------
def extract_last_integer_label(path: str) -> str:
    """
    Extract the last integer from the file name.

    Example:
      vesicle_prod_30000.lammpstrj -> 30000
    """
    name = os.path.basename(path)
    nums = re.findall(r"\d+", name)
    return nums[-1] if nums else "unknown"


def mean_std_stderr(x: np.ndarray) -> Tuple[float, float, float, int]:
    """
    Return mean, std, stderr, and sample size.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = int(x.size)
    if n == 0:
        return np.nan, np.nan, np.nan, 0

    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else 0.0
    stderr = float(std / math.sqrt(n)) if n > 1 else 0.0
    return mean, std, stderr, n


# ------------------------------------------------------------
# LAMMPS dump reader
# ------------------------------------------------------------
@dataclass
class Frame:
    timestep: int
    bounds: np.ndarray
    cols: List[str]
    data: np.ndarray


def _readline_required(f, ctx: str) -> str:
    line = f.readline()
    if not line:
        raise EOFError(f"Unexpected EOF while reading {ctx}")
    return line.strip()


def dump_frames(path: str) -> Iterable[Frame]:
    """
    Read a standard LAMMPS text dump.

    Expected structure:
      ITEM: TIMESTEP
      timestep
      ITEM: NUMBER OF ATOMS
      N
      ITEM: BOX BOUNDS ...
      xlo xhi
      ylo yhi
      zlo zhi
      ITEM: ATOMS ...
      atom lines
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

            n_atoms = int(_readline_required(f, "number of atoms"))

            line = _readline_required(f, "BOX BOUNDS header")
            if not line.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"Expected 'ITEM: BOX BOUNDS', got: {line}")

            # Simple version: orthorhombic box only.
            if "xy" in line or "xz" in line or "yz" in line:
                raise ValueError(
                    "Triclinic boxes are not supported in this simple script."
                )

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
            for _ in range(n_atoms):
                raw.append(_readline_required(f, "atom line").split())

            data = np.array(raw, dtype=float)

            yield Frame(
                timestep=timestep,
                bounds=bounds,
                cols=cols,
                data=data,
            )


# ------------------------------------------------------------
# PBC-safe recentering
# ------------------------------------------------------------
def pbc_center_of_mass_1d(x: np.ndarray, L: float) -> float:
    """
    PBC-safe 1D center using the circular mean.

    Input x should be in [0, L).
    Output is also in [0, L).
    """
    ang = 2.0 * math.pi * x / L
    c = float(np.mean(np.cos(ang)))
    s = float(np.mean(np.sin(ang)))

    mean_ang = math.atan2(s, c)
    if mean_ang < 0:
        mean_ang += 2.0 * math.pi

    return mean_ang * L / (2.0 * math.pi)


def recenter_positions(pos: np.ndarray, L: np.ndarray, ref_pos: np.ndarray) -> np.ndarray:
    """
    Shift positions so the PBC-safe COM of ref_pos sits at the box center.

    pos and ref_pos should be wrapped into [0, L).
    """
    com = np.array(
        [pbc_center_of_mass_1d(ref_pos[:, i], float(L[i])) for i in range(3)],
        dtype=float,
    )
    shift = 0.5 * L - com
    return (pos + shift) % L


# ------------------------------------------------------------
# Extract positions from a frame
# ------------------------------------------------------------
def get_positions_from_frame(fr: Frame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return positions in [0, L) and box lengths L.

    Supports:
      x y z
      xu yu zu
      xs ys zs
    """
    ci: Dict[str, int] = {c: i for i, c in enumerate(fr.cols)}

    box_lo = fr.bounds[:, 0]
    box_hi = fr.bounds[:, 1]
    L = box_hi - box_lo

    if all(c in ci for c in ("x", "y", "z")):
        pos = fr.data[:, [ci["x"], ci["y"], ci["z"]]].astype(float)
        pos = (pos - box_lo) % L

    elif all(c in ci for c in ("xu", "yu", "zu")):
        pos = fr.data[:, [ci["xu"], ci["yu"], ci["zu"]]].astype(float)
        pos = (pos - box_lo) % L

    elif all(c in ci for c in ("xs", "ys", "zs")):
        xs = fr.data[:, ci["xs"]]
        ys = fr.data[:, ci["ys"]]
        zs = fr.data[:, ci["zs"]]

        pos = np.stack(
            [
                xs * L[0],
                ys * L[1],
                zs * L[2],
            ],
            axis=1,
        ) % L

    else:
        raise ValueError(
            f"Need x y z, xu yu zu, or xs ys zs columns. Found: {fr.cols}"
        )

    return pos, L


# ------------------------------------------------------------
# Shape descriptors from gyration tensor
# ------------------------------------------------------------
def gyration_shape_descriptors(pos: np.ndarray) -> Dict[str, float]:
    """
    Compute shape descriptors from the gyration tensor.

    Returns:
      Rg
      lambda1 >= lambda2 >= lambda3
      r21, r31
      asphericity
      acylindricity
      rel_shape_anisotropy
    """
    x = pos - np.mean(pos, axis=0)

    G = (x.T @ x) / x.shape[0]

    # np.linalg.eigvalsh returns eigenvalues in ascending order
    lambda3, lambda2, lambda1 = np.linalg.eigvalsh(G)

    Rg2 = lambda1 + lambda2 + lambda3
    Rg = math.sqrt(Rg2) if Rg2 > 0 else np.nan

    r21 = math.sqrt(lambda2 / lambda1) if lambda1 > 0 else np.nan
    r31 = math.sqrt(lambda3 / lambda1) if lambda1 > 0 else np.nan

    asphericity = lambda1 - 0.5 * (lambda2 + lambda3)
    acylindricity = lambda2 - lambda3

    if Rg2 > 0:
        rel_shape_anisotropy = (
            1.5 * (lambda1**2 + lambda2**2 + lambda3**2) / (Rg2**2) - 0.5
        )
    else:
        rel_shape_anisotropy = np.nan

    return {
        "Rg": Rg,
        "lambda1": lambda1,
        "lambda2": lambda2,
        "lambda3": lambda3,
        "r21": r21,
        "r31": r31,
        "asphericity": asphericity,
        "acylindricity": acylindricity,
        "rel_shape_anisotropy": rel_shape_anisotropy,
    }


# ------------------------------------------------------------
# Radial concavity and asymmetry metrics
# ------------------------------------------------------------
def radial_concavity_metrics(
    pos: np.ndarray,
    nbins: int = 25,
    min_bin_points: int = 25,
) -> Dict[str, float]:
    """
    Compute thickness-based shape measures.

    Steps:
      1) rotate into the principal-axis frame
      2) use the shortest principal axis as the thickness direction
      3) define r = sqrt(x'^2 + y'^2)
      4) in each radial bin, estimate top and bottom surfaces
      5) compute thickness profile h(r)
      6) compute several asymmetry measures

    Outputs:
      biconcavity
      mirror_asymmetry
      midplane_offset
      midplane_slope
      midplane_half_asymmetry
      mean_thickness
      center_thickness
      rim_thickness

    Notes:
      - center thickness = mean of inner radial bins
      - rim thickness = mean of outer radial bins
      - midplane metrics help separate discocyte from stomatocyte
    """
    x = pos - np.mean(pos, axis=0)

    G = (x.T @ x) / x.shape[0]
    evals, evecs = np.linalg.eigh(G)

    # eigenvectors are sorted with eigenvalues:
    # evals[0] = smallest, evals[2] = largest
    axes = np.column_stack([evecs[:, 2], evecs[:, 1], evecs[:, 0]])

    xp = x @ axes

    X = xp[:, 0]
    Y = xp[:, 1]
    Z = xp[:, 2]

    r = np.sqrt(X**2 + Y**2)
    rmax = np.percentile(r, 99.0)

    if rmax <= 0:
        return {
            "biconcavity": np.nan,
            "mirror_asymmetry": np.nan,
            "midplane_offset": np.nan,
            "midplane_slope": np.nan,
            "midplane_half_asymmetry": np.nan,
            "mean_thickness": np.nan,
            "center_thickness": np.nan,
            "rim_thickness": np.nan,
        }

    bins = np.linspace(0.0, rmax, nbins + 1)

    ztop = []
    zbot = []

    for i in range(nbins):
        mask = (r >= bins[i]) & (r < bins[i + 1])

        if np.count_nonzero(mask) < min_bin_points:
            continue

        ztop.append(np.percentile(Z[mask], 95.0))
        zbot.append(np.percentile(Z[mask], 5.0))

    ztop = np.asarray(ztop, dtype=float)
    zbot = np.asarray(zbot, dtype=float)

    if len(ztop) < 5:
        return {
            "biconcavity": np.nan,
            "mirror_asymmetry": np.nan,
            "midplane_offset": np.nan,
            "midplane_slope": np.nan,
            "midplane_half_asymmetry": np.nan,
            "mean_thickness": np.nan,
            "center_thickness": np.nan,
            "rim_thickness": np.nan,
        }

    thickness = ztop - zbot
    midplane = 0.5 * (ztop + zbot)

    mean_thickness = float(np.mean(thickness))

    # Center = first 20% of valid radial bins
    ncenter = max(1, int(0.20 * len(thickness)))
    center_thickness = float(np.mean(thickness[:ncenter]))

    # Rim = last 20% of valid radial bins
    nrim = max(1, int(0.20 * len(thickness)))
    rim_thickness = float(np.mean(thickness[-nrim:]))

    if rim_thickness > 0:
        biconcavity = (rim_thickness - center_thickness) / rim_thickness
    else:
        biconcavity = np.nan

    if mean_thickness > 0:
        mirror_asymmetry = float(np.mean(np.abs(midplane)) / mean_thickness)
    else:
        mirror_asymmetry = np.nan

    # Midplane offset between inner and outer parts
    half = max(1, len(midplane) // 2)
    inner_mid = float(np.mean(midplane[:half]))
    outer_mid = float(np.mean(midplane[half:]))
    if mean_thickness > 0:
        midplane_half_asymmetry = abs(outer_mid - inner_mid) / mean_thickness
    else:
        midplane_half_asymmetry = np.nan

    # Midplane slope from a simple linear fit
    rr = np.linspace(0.0, 1.0, len(midplane))
    if len(midplane) >= 2:
        slope, intercept = np.polyfit(rr, midplane, 1)
        midplane_slope = abs(float(slope)) / mean_thickness if mean_thickness > 0 else np.nan
    else:
        midplane_slope = np.nan

    return {
        "biconcavity": biconcavity,
        "mirror_asymmetry": mirror_asymmetry,
        "midplane_offset": abs(outer_mid - inner_mid),
        "midplane_slope": midplane_slope,
        "midplane_half_asymmetry": midplane_half_asymmetry,
        "mean_thickness": mean_thickness,
        "center_thickness": center_thickness,
        "rim_thickness": rim_thickness,
    }


# ------------------------------------------------------------
# Shape classifier
# ------------------------------------------------------------
def classify_shape(desc: Dict[str, float], conc: Dict[str, float]) -> str:
    """
    Simple rule-based classifier.

    The logic is:
      1) sphere / near_sphere
      2) prolate
      3) oblate family
      4) discocyte vs stomatocyte based on biconcavity + asymmetry

    Important:
      - The threshold values are empirical.
      - They may need small tuning for your system.
    """
    r21 = desc["r21"]
    r31 = desc["r31"]

    biconcavity = conc["biconcavity"]
    mirror_asymmetry = conc["mirror_asymmetry"]
    midplane_half_asymmetry = conc["midplane_half_asymmetry"]
    midplane_slope = conc["midplane_slope"]

    if not np.isfinite(r21) or not np.isfinite(r31):
        return "unknown"

    # --------------------------------------------------------
    # 1) Sphere-like
    # --------------------------------------------------------
    if r21 >= 0.93 and r31 >= 0.90:
        return "sphere"

    if r21 >= 0.88 and r31 >= 0.84:
        return "near_sphere"

    # --------------------------------------------------------
    # 2) Prolate vs oblate tendency
    # --------------------------------------------------------
    E = 1.0 - r21   # elongation measure
    F = r21 - r31   # flattening measure

    if E > F + 0.05 and E > 0.08:
        if E > 0.14:
            return "prolate"
        return "prolate_transition"

    if F > E + 0.05 and F > 0.08:
        # ----------------------------------------------------
        # 3) Oblate family
        # ----------------------------------------------------
        if not np.isfinite(biconcavity):
            return "oblate"

        # Weak flattening, not really biconcave
        if biconcavity < 0.20:
            return "oblate"

        # Borderline between oblate and discocyte
        if 0.20 <= biconcavity < 0.35:
            return "oblate_discocyte_transition"

        # Strong biconcavity:
        # Use asymmetry metrics to split discocyte and stomatocyte.
        if not np.isfinite(mirror_asymmetry):
            return "discocyte"

        if not np.isfinite(midplane_half_asymmetry):
            return "discocyte"

        if not np.isfinite(midplane_slope):
            return "discocyte"

        # Combine asymmetry measures into one simple score.
        # Small score -> symmetric discocyte
        # Large score -> asymmetric stomatocyte-like shape
        asym_score = 0.5 * mirror_asymmetry + 0.3 * midplane_half_asymmetry + 0.2 * midplane_slope

        if asym_score < 0.20:
            return "discocyte"

        if 0.20 <= asym_score < 0.32:
            return "discocyte_stomatocyte_transition"

        return "stomatocyte"

    # --------------------------------------------------------
    # 4) If it does not fit cleanly, call it intermediate
    # --------------------------------------------------------
    return "irregular/intermediate"


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--dump", required=True, help="LAMMPS dump file")
    ap.add_argument(
        "--membrane-types",
        nargs="+",
        type=int,
        required=True,
        help="Atom types that belong to the vesicle membrane",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every STRIDE-th frame",
    )
    ap.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="If > 0, stop after this many processed frames",
    )
    ap.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start processed-frame index for summary",
    )
    ap.add_argument(
        "--stop",
        type=int,
        default=-1,
        help="Stop processed-frame index for summary, -1 means end",
    )
    ap.add_argument(
        "--nbins",
        type=int,
        default=25,
        help="Number of radial bins for concavity analysis",
    )
    ap.add_argument(
        "--min-bin-points",
        type=int,
        default=25,
        help="Minimum number of beads in a radial bin",
    )
    ap.add_argument(
        "--outdir",
        default=".",
        help="Output directory",
    )
    ap.add_argument(
        "--prefix",
        default="vesicle_shape",
        help="Output file prefix",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Output time series file. If given, overrides outdir/prefix.",
    )
    ap.add_argument(
        "--summary",
        default="",
        help="Output summary file. If given, overrides outdir/prefix.",
    )

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    dump_label = extract_last_integer_label(args.dump)

    if not args.out:
        args.out = os.path.join(
            args.outdir,
            f"{args.prefix}_N{dump_label}_timeseries.dat",
        )

    if not args.summary:
        args.summary = os.path.join(
            args.outdir,
            f"{args.prefix}_N{dump_label}_summary.dat",
        )

    mem_types = set(args.membrane_types)

    rows = []
    seen = 0
    processed = 0

    for fr in dump_frames(args.dump):
        seen += 1

        if (seen - 1) % args.stride != 0:
            continue

        processed += 1

        if args.max_frames > 0 and processed > args.max_frames:
            break

        ci: Dict[str, int] = {c: i for i, c in enumerate(fr.cols)}

        if "type" not in ci:
            raise ValueError(f"Dump file does not contain a 'type' column: {fr.cols}")

        pos, L = get_positions_from_frame(fr)

        types = fr.data[:, ci["type"]].astype(int)
        mem_mask = np.isin(types, list(mem_types))
        mem_pos = pos[mem_mask]

        if mem_pos.shape[0] < 20:
            raise ValueError(
                "Too few membrane beads found. Check --membrane-types."
            )

        # Recenter using membrane beads as the reference.
        pos_c = recenter_positions(pos, L=L, ref_pos=mem_pos)
        mem_pos_c = pos_c[mem_mask]

        desc = gyration_shape_descriptors(mem_pos_c)
        conc = radial_concavity_metrics(
            mem_pos_c,
            nbins=args.nbins,
            min_bin_points=args.min_bin_points,
        )

        shape_label = classify_shape(desc, conc)

        rows.append(
            {
                "frame": processed - 1,
                "timestep": fr.timestep,
                "Rg": desc["Rg"],
                "lambda1": desc["lambda1"],
                "lambda2": desc["lambda2"],
                "lambda3": desc["lambda3"],
                "r21": desc["r21"],
                "r31": desc["r31"],
                "asphericity": desc["asphericity"],
                "acylindricity": desc["acylindricity"],
                "rel_shape_anisotropy": desc["rel_shape_anisotropy"],
                "biconcavity": conc["biconcavity"],
                "mirror_asymmetry": conc["mirror_asymmetry"],
                "midplane_offset": conc["midplane_offset"],
                "midplane_slope": conc["midplane_slope"],
                "midplane_half_asymmetry": conc["midplane_half_asymmetry"],
                "mean_thickness": conc["mean_thickness"],
                "center_thickness": conc["center_thickness"],
                "rim_thickness": conc["rim_thickness"],
                "shape_label": shape_label,
            }
        )

    if not rows:
        raise RuntimeError("No frames processed. Check dump, stride, or max-frames.")

    # --------------------------------------------------------
    # Write time series
    # --------------------------------------------------------
    header = [
        "frame",
        "timestep",
        "Rg",
        "lambda1",
        "lambda2",
        "lambda3",
        "r21",
        "r31",
        "asphericity",
        "acylindricity",
        "rel_shape_anisotropy",
        "biconcavity",
        "mirror_asymmetry",
        "midplane_offset",
        "midplane_slope",
        "midplane_half_asymmetry",
        "mean_thickness",
        "center_thickness",
        "rim_thickness",
        "shape_label",
    ]

    with open(args.out, "w") as f:
        f.write(f"# Dump file: {args.dump}\n")
        f.write(f"# Label from filename: {dump_label}\n")
        f.write(f"# membrane_types: {' '.join(map(str, args.membrane_types))}\n")
        f.write(f"# stride={args.stride}\n")
        f.write(f"# nbins={args.nbins}\n")
        f.write(f"# min_bin_points={args.min_bin_points}\n")
        f.write("# " + " ".join(header) + "\n")

        for r in rows:
            f.write(
                f"{r['frame']} "
                f"{r['timestep']} "
                f"{r['Rg']:.8g} "
                f"{r['lambda1']:.8g} "
                f"{r['lambda2']:.8g} "
                f"{r['lambda3']:.8g} "
                f"{r['r21']:.8g} "
                f"{r['r31']:.8g} "
                f"{r['asphericity']:.8g} "
                f"{r['acylindricity']:.8g} "
                f"{r['rel_shape_anisotropy']:.8g} "
                f"{r['biconcavity']:.8g} "
                f"{r['mirror_asymmetry']:.8g} "
                f"{r['midplane_offset']:.8g} "
                f"{r['midplane_slope']:.8g} "
                f"{r['midplane_half_asymmetry']:.8g} "
                f"{r['mean_thickness']:.8g} "
                f"{r['center_thickness']:.8g} "
                f"{r['rim_thickness']:.8g} "
                f"{r['shape_label']}\n"
            )

    # --------------------------------------------------------
    # Summary file
    # --------------------------------------------------------
    start = max(0, args.start)
    stop = len(rows) if args.stop < 0 else min(len(rows), args.stop)

    if stop <= start:
        raise ValueError(
            f"Invalid averaging window: start={start}, stop={stop}, nframes={len(rows)}"
        )

    window = rows[start:stop]

    numeric_cols = [
        "Rg",
        "lambda1",
        "lambda2",
        "lambda3",
        "r21",
        "r31",
        "asphericity",
        "acylindricity",
        "rel_shape_anisotropy",
        "biconcavity",
        "mirror_asymmetry",
        "midplane_offset",
        "midplane_slope",
        "midplane_half_asymmetry",
        "mean_thickness",
        "center_thickness",
        "rim_thickness",
    ]

    label_counts: Dict[str, int] = {}
    for r in window:
        shape_label = r["shape_label"]
        label_counts[shape_label] = label_counts.get(shape_label, 0) + 1

    dominant_shape = max(label_counts.items(), key=lambda x: x[1])[0]

    with open(args.summary, "w") as f:
        f.write(f"# Dump file: {args.dump}\n")
        f.write(f"# Label from filename: {dump_label}\n")
        f.write(f"# Averaging window: [{start}, {stop}) n={stop - start}\n")
        f.write(f"# stride={args.stride}\n")
        f.write(f"# nbins={args.nbins}\n")
        f.write(f"# min_bin_points={args.min_bin_points}\n\n")

        f.write(f"dominant_shape {dominant_shape}\n\n")

        f.write("# Shape label counts in averaging window:\n")
        for k, v in sorted(label_counts.items()):
            frac = v / float(stop - start)
            f.write(f"shape_count {k} {v} {frac:.6f}\n")

        f.write("\n# Numeric means/std/stderr:\n")
        for col in numeric_cols:
            arr = np.array([r[col] for r in window], dtype=float)
            mean, std, stderr, n = mean_std_stderr(arr)

            f.write(f"{col}_mean {mean:.8g}\n")
            f.write(f"{col}_std {std:.8g}\n")
            f.write(f"{col}_stderr {stderr:.8g}\n")
            f.write(f"{col}_n {n}\n")

    print("Wrote:")
    print(f"  {args.out}")
    print(f"  {args.summary}")


if __name__ == "__main__":
    main()
