from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd


def parse_osim_coordinates(osim_path: Path) -> dict[str, tuple[float | None, float | None]]:
    """
    Parse all <Coordinate name="..."> entries from an OpenSim .osim XML file.
    Returns {coord_name: (range_min_rad, range_max_rad)}.
    Note: OpenSim .osim XML stores rotational coordinate <range> in radians.
    """
    tree = ET.parse(osim_path)
    root = tree.getroot()

    coords: dict[str, tuple[float | None, float | None]] = {}
    for elem in root.iter("Coordinate"):
        name = elem.attrib.get("name")
        if not name:
            continue
        range_el = elem.find("range")
        r_min, r_max = None, None
        if range_el is not None and range_el.text:
            parts = range_el.text.strip().split()
            if len(parts) == 2:
                try:
                    r_min, r_max = float(parts[0]), float(parts[1])
                except ValueError:
                    pass
        coords[name] = (r_min, r_max)
    return coords


def read_sto(sto_path: Path) -> tuple[dict[str, str], pd.DataFrame]:
    """Read an OpenSim .sto file into a header dict and a pandas DataFrame."""
    header: dict[str, str] = {}
    header_end_idx = None

    lines = sto_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "endheader":
            header_end_idx = i
            break
        if "=" in stripped:
            k, v = stripped.split("=", 1)
            header[k.strip()] = v.strip()

    if header_end_idx is None:
        raise ValueError(f"Missing 'endheader' in {sto_path}")

    df = pd.read_csv(sto_path, sep=r"\s+", skiprows=header_end_idx + 1, engine="python")
    return header, df


def validate_sto(
    sto_path: Path,
    osim_coords: dict[str, tuple[float | None, float | None]],
    tolerance_deg: float = 0.5,
) -> bool:
    """Validate one .sto file against wrist.osim coordinates, NaNs, timestamps, and ROM limits."""
    header, df = read_sto(sto_path)
    in_degrees = header.get("inDegrees", "no").strip().lower() in {"yes", "true", "1"}

    print(f"\n=== Validating: {sto_path.name} ===")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)} | inDegrees={in_degrees}")

    all_ok = True

    # 1. Check time column
    if "time" not in df.columns:
        print("[FAIL] Missing 'time' column.")
        return False

    t = df["time"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(t)):
        print("[FAIL] 'time' column contains NaN/inf.")
        all_ok = False
    elif len(t) > 1:
        diffs = np.diff(t)
        if np.any(diffs <= 0):
            print("[FAIL] 'time' column is not strictly increasing.")
            all_ok = False
        else:
            print(f"[PASS] time: start={t[0]:.4f}s, end={t[-1]:.4f}s, median dt={np.median(diffs):.4f}s")

    # 2. Check NaN / inf across all data
    num_df = df.apply(pd.to_numeric, errors="coerce")
    nan_counts = num_df.isna().sum()
    bad_nan_cols = nan_counts[nan_counts > 0]
    inf_mask = np.isinf(num_df.to_numpy(dtype=np.float64))
    if len(bad_nan_cols) > 0 or np.any(inf_mask):
        print(f"[FAIL] Found NaN/inf values in columns: {bad_nan_cols.to_dict()}")
        all_ok = False
    else:
        print("[PASS] Zero NaN / inf values detected.")

    # 3. Check coordinate names against wrist.osim
    data_cols = [c for c in df.columns if c != "time"]
    unknown_cols = [c for c in data_cols if c not in osim_coords]
    if unknown_cols:
        print(f"[FAIL] Columns not found in .osim model: {unknown_cols}")
        all_ok = False
    else:
        print(f"[PASS] All {len(data_cols)} coordinate columns match .osim model.")

    # 4. Check joint range-of-motion (ROM) limits
    rom_violations = []
    for col in data_cols:
        if col not in osim_coords:
            continue
        r_min_rad, r_max_rad = osim_coords[col]
        if r_min_rad is None or r_max_rad is None:
            continue

        lo = math.degrees(r_min_rad) if in_degrees else r_min_rad
        hi = math.degrees(r_max_rad) if in_degrees else r_max_rad
        vals = num_df[col].to_numpy(dtype=np.float64)
        v_min, v_max = float(np.min(vals)), float(np.max(vals))

        tol = tolerance_deg if in_degrees else math.radians(tolerance_deg)
        if v_min < lo - tol or v_max > hi + tol:
            rom_violations.append((col, v_min, v_max, lo, hi))

    if rom_violations:
        unit = "deg" if in_degrees else "rad"
        print(f"[WARN] {len(rom_violations)} coordinate(s) exceed .osim ROM limits:")
        for col, v_min, v_max, lo, hi in rom_violations:
            print(f"  - {col}: actual [{v_min:.2f}, {v_max:.2f}] vs limit [{lo:.2f}, {hi:.2f}] {unit}")
        all_ok = False
    else:
        print("[PASS] All coordinates stay within .osim joint ROM limits.")

    status = "VALID" if all_ok else "ISSUES FOUND"
    print(f"-> Result: {status}")
    return all_ok


def main() -> None:
    p = argparse.ArgumentParser(description="Pure-Python validator for OpenSim .sto files against an .osim model.")
    p.add_argument("--osim", type=Path, required=True, help="Path to wrist.osim")
    p.add_argument("--sto", type=Path, nargs="+", required=True, help="One or more .sto files (or folder)")
    p.add_argument("--tol-deg", type=float, default=0.5, help="Allowed ROM tolerance in degrees")
    args = p.parse_args()

    if not args.osim.exists():
        raise FileNotFoundError(f"Model file not found: {args.osim}")

    osim_coords = parse_osim_coordinates(args.osim)
    print(f"[INFO] Loaded {len(osim_coords)} coordinates from {args.osim.name}")

    sto_files: list[Path] = []
    for item in args.sto:
        if item.is_dir():
            sto_files.extend(sorted(item.glob("*.sto")))
        else:
            sto_files.append(item)

    if not sto_files:
        raise FileNotFoundError("No .sto files found to validate.")

    results = [validate_sto(f, osim_coords, tolerance_deg=args.tol_deg) for f in sto_files]
    passed = sum(results)
    print(f"\n=== Summary: {passed}/{len(results)} .sto file(s) passed all checks ===")


if __name__ == "__main__":
    main()
