from __future__ import annotations

import argparse
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import xarray as xr

import config


SCENARIOS = {"historical", "ssp370"}
VARIABLES = {"pr", "tas"}

VAR_ALIASES = {
    "pr": ("pr", "precip"),
    "tas": ("tas", "temp"),
}

PERIODS = {
    "historical": (1981, 2014),
    "ssp370": (2015, 2099),
}

SAMPLE_DIMS = {"sample", "samples"}

COORD_ALIASES = {
    "lat": ("lat", "latitude", "nav_lat"),
    "lon": ("lon", "longitude", "nav_lon"),
}

# Keep the same model-chain pooling logic, but make the final member ordering reproducible.
GCM_ORDER = ["EC-Earth3-Veg", "MPI-ESM1-2-HR", "NorESM2-MM"]
GCM_PRIORITY = {g: i for i, g in enumerate(GCM_ORDER)}


def resolve_input_folder(folder_arg: str) -> Path:
    p = Path(folder_arg)
    if p.exists():
        return p
    alp_root = Path(config.BASE_DIR) / "ALP-FINEv1.0/RCM_pipeline"
    return alp_root / folder_arg


def resolve_output_root() -> Path:
    return Path(config.BASE_DIR) / "ALP-FINEv1.0/RCM_pipeline/EnsPooled_CFM"


def parse_folder_arg(args, unknown) -> Optional[str]:
    if args.folder:
        return args.folder
    if len(unknown) == 1 and unknown[0].startswith("--"):
        return unknown[0][2:]
    return None


def extract_scenario(rel_parts):
    return next((p for p in rel_parts if p in SCENARIOS), None)


def extract_version(rel_parts):
    try:
        day_idx = rel_parts.index("day")
        return rel_parts[day_idx + 2]
    except (ValueError, IndexError):
        return "unknown_version"


def _extract_gcm_from_path(path: Path) -> str:
    s = str(path)
    for g in GCM_ORDER:
        if g in s:
            return g
    return "unknown_gcm"


def _overlaps_period(scenario: str, y1: int, y2: int) -> bool:
    p1, p2 = PERIODS[scenario]
    return not (y2 < p1 or y1 > p2)


def _pick_best_range(cands: list[tuple[int, int, int]], scenario: str) -> tuple[int, int] | None:
    valid = [(y1, y2, pos) for (y1, y2, pos) in cands if y1 <= y2 and _overlaps_period(scenario, y1, y2)]
    if not valid:
        return None
    valid.sort(key=lambda t: ((t[1] - t[0]), t[2]), reverse=True)
    y1, y2, _ = valid[0]
    return y1, y2


def extract_time_key(filename: str, scenario: Optional[str] = None):
    """
    CFM rule:
      Use single-year token right after scenario:
      CFM_10samples_ssp370_2017-2017_...
    """
    scenario = scenario or "ssp370"

    # CFM: force per-file year key
    if filename.startswith("CFM_"):
        m = re.search(rf"CFM_\d+samples_{re.escape(scenario)}_(\d{{4}})-(\d{{4}})", filename)
        if m:
            y1, y2 = int(m.group(1)), int(m.group(2))
            return f"{y1}-{y2}", y1, y2

    # non-CFM / fallback
    tagged: list[tuple[int, int, int]] = []
    for m in re.finditer(rf"{re.escape(scenario)}_(\d{{4}})-(\d{{4}})", filename):
        tagged.append((int(m.group(1)), int(m.group(2)), m.start()))

    picked = _pick_best_range(tagged, scenario)
    if picked is not None:
        y1, y2 = picked
        return f"{y1}-{y2}", y1, y2

    mt = re.search(r"_(\d{4})-(\d{4})\.nc$", filename)
    if mt:
        y1, y2 = int(mt.group(1)), int(mt.group(2))
        if _overlaps_period(scenario, y1, y2):
            return f"{y1}-{y2}", y1, y2

    generic: list[tuple[int, int, int]] = []
    for m in re.finditer(r"(\d{4})-(\d{4})", filename):
        generic.append((int(m.group(1)), int(m.group(2)), m.start()))

    picked = _pick_best_range(generic, scenario)
    if picked is not None:
        y1, y2 = picked
        return f"{y1}-{y2}", y1, y2

    return "all", None, None


def _promote_and_standardize_coords(ds: xr.Dataset) -> xr.Dataset:
    for canonical, aliases in COORD_ALIASES.items():
        found = None
        for nm in aliases:
            if nm in ds.coords or nm in ds.data_vars or nm in ds.dims:
                found = nm
                break
        if found is None:
            continue

        if found != canonical:
            ds = ds.rename({found: canonical})
        if canonical in ds.data_vars and canonical not in ds.coords:
            ds = ds.set_coords(canonical)

    return ds


def _available_canonical_vars(ds: xr.Dataset) -> set[str]:
    names = set(ds.data_vars)
    out = set()
    for v, aliases in VAR_ALIASES.items():
        if any(a in names for a in aliases):
            out.add(v)
    return out


def _resolve_var_name(ds: xr.Dataset, canonical_var: str) -> Optional[str]:
    for nm in VAR_ALIASES[canonical_var]:
        if nm in ds.data_vars:
            return nm
    return None


def collect_groups(folder: Path):
    groups = defaultdict(list)  # (scenario, var, version, time_key) -> list[file]
    for f in folder.rglob("*.nc"):
        if not f.is_file():
            continue

        rel = f.relative_to(folder)
        scenario = extract_scenario(rel.parts)
        if not scenario:
            continue

        version = extract_version(rel.parts)
        time_key, y1, y2 = extract_time_key(f.name, scenario=scenario)

        if y1 is not None and y2 is not None and not _overlaps_period(scenario, y1, y2):
            continue

        try:
            with xr.open_dataset(f, decode_times=False) as ds:
                vars_found = _available_canonical_vars(ds)
        except Exception:
            continue

        gcm = _extract_gcm_from_path(f)
        for var in vars_found:
            groups[(scenario, var, version, time_key)].append({"file": f, "gcm": gcm, "is_cfm": f.name.startswith("CFM_")})

    return groups


def normalize_to_canonical_var(src: Path, var: str, out_file: Path, gcm: str = "unknown_gcm") -> Path:
    with xr.open_dataset(src, decode_times=False) as ds0:
        ds = _promote_and_standardize_coords(ds0)
        src_var = _resolve_var_name(ds, var)
        if src_var is None:
            raise RuntimeError(f"Variable {var} not found in {src.name}")

        da = ds[src_var].rename(var)
        keep_coords = {}
        for c in ("lat", "lon", "time"):
            if c in ds.coords:
                keep_coords[c] = ds.coords[c]
        ds_out = da.to_dataset()
        if keep_coords:
            ds_out = ds_out.assign_coords(keep_coords)

        ds_out = ds_out.assign_coords(gcm=str(gcm))
        ds_out.to_netcdf(out_file)

    return out_file


def split_sample_members_if_needed(norm_file: Path, var: str, tag: str, work_dir: Path, gcm: str = "unknown_gcm"):
    with xr.open_dataset(norm_file, decode_times=False) as ds:
        if var not in ds.data_vars:
            return [norm_file]

        da = ds[var]
        sample_dim = next((d for d in da.dims if d.lower() in SAMPLE_DIMS), None)
        if sample_dim is None:
            return [norm_file]

        n = int(ds.sizes[sample_dim])
        out_files = []
        for i in range(n):
            out = work_dir / f"{tag}_sample_{i:04d}.nc"
            ds_i = ds.isel({sample_dim: i}, drop=True)
            ds_i = ds_i.assign_coords(
                gcm=str(gcm),
                member_idx=i,
            )
            ds_i.to_netcdf(out)
            out_files.append(out)
        return out_files


def _assign_missing_spatial_from_reference(ds: xr.Dataset, ref_coords: dict[str, xr.DataArray]) -> xr.Dataset:
    for c in ("lat", "lon"):
        if c in ds.coords or c not in ref_coords:
            continue
        ref = ref_coords[c]
        if all(d in ds.dims for d in ref.dims) and all(ds.sizes[d] == ref.sizes[d] for d in ref.dims):
            ds = ds.assign_coords({c: ref})
    return ds


def _align_to_common_time(datasets: list[xr.Dataset]) -> list[xr.Dataset]:
    if not datasets:
        return datasets

    aligned = []
    common_time = None

    for ds in datasets:
        ds2 = ds
        if "time" in ds2.coords:
            ds2 = ds2.sortby("time")
            idx = ds2["time"].to_index()
            common_time = idx if common_time is None else common_time.intersection(idx)
        aligned.append(ds2)

    if common_time is None:
        return aligned

    if len(common_time) == 0:
        raise RuntimeError("No overlapping time values across member files")

    return [ds.reindex(time=common_time) if "time" in ds.coords else ds for ds in aligned]


def pool_member_files(member_files: list[Path], output_file: Path):
    if not member_files:
        raise RuntimeError("No member files to pool.")

    prepared = []
    ref_coords: dict[str, xr.DataArray] = {}

    for p in member_files:
        with xr.open_dataset(p, decode_times=False) as ds0:
            ds = _promote_and_standardize_coords(ds0).load()

        if "gcm" not in ds.coords:
            ds = ds.assign_coords(gcm="unknown_gcm")
        if "member_idx" not in ds.coords:
            ds = ds.assign_coords(member_idx=0)

        for c in ("lat", "lon"):
            if c in ds.coords and c not in ref_coords:
                ref_coords[c] = ds.coords[c]

        ds = _assign_missing_spatial_from_reference(ds, ref_coords)
        prepared.append(ds)

    # Order by GCM, then by member index within that GCM
    prepared = sorted(
        prepared,
        key=lambda ds: (
            GCM_PRIORITY.get(str(ds.coords["gcm"].item()), 99),
            int(ds.coords["member_idx"].item()),
        ),
    )

    loaded = []
    for i, ds in enumerate(prepared):
        ds = ds.expand_dims(member=[i])
        ds = ds.assign_coords(
            gcm=("member", [str(ds.coords["gcm"].item())]),
            member_idx=("member", [int(ds.coords["member_idx"].item())]),
        )
        loaded.append(ds)

    pooled = xr.concat(
        loaded,
        dim="member",
        coords="minimal",
        compat="override",
        join="outer",
        combine_attrs="override",
    )
    pooled.to_netcdf(output_file)


def main():
    parser = argparse.ArgumentParser(description="Independent ensemble pooling script for CFM outputs.")
    parser.add_argument("folder", nargs="?", help="Case folder under BC_SR/Bilinear_UNet_CFM, e.g. BC_SR/Bilinear_UNet_CFM/EQM_C")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--min_files", type=int, default=2)
    args, unknown = parser.parse_known_args()

    folder_arg = parse_folder_arg(args, unknown)
    if not folder_arg:
        print("[error] missing folder. Use: enspooling_cfm.py <folder>")
        print("  e.g.  enspooling_cfm.py BC_SR/Bilinear_UNet_CFM/EQM_C")
        return

    in_folder = resolve_input_folder(folder_arg)
    if not in_folder.exists():
        print(f"[error] folder not found: {in_folder}")
        return

    groups = collect_groups(in_folder)
    if not groups:
        print(f"[info] no matching files in: {in_folder}")
        return

    out_root = resolve_output_root()
    out_root.mkdir(parents=True, exist_ok=True)

    alp_root = Path(config.BASE_DIR) / "ALP-FINEv1.0/RCM_pipeline"
    try:
        case_rel = in_folder.relative_to(alp_root)
    except ValueError:
        case_rel = Path(in_folder.name)

    with tempfile.TemporaryDirectory(prefix="enspool_cfm_tmp_", dir=str(out_root)) as tmpdir:
        temp_dir = Path(tmpdir)

        for scenario in sorted(SCENARIOS):
            for var in sorted(VARIABLES):
                keys = [k for k in groups if k[0] == scenario and k[1] == var]
                for (_, _, version, time_key) in sorted(keys, key=lambda x: (x[2], x[3])):
                    entries = groups[(scenario, var, version, time_key)]

                    out_dir = out_root / case_rel / scenario / "day" / var / version
                    out_file = out_dir / f"MME_pooled_{case_rel.name}_{scenario}_{var}_{time_key}.nc"

                    if out_file.exists() and not args.overwrite:
                        print(f"[skip] exists: {out_file}")
                        continue

                    print(f"[run] {case_rel} {scenario}/{var}/{version}/{time_key}: {len(entries)} source file(s)")
                    if args.dry_run:
                        continue

                    member_files: list[Path] = []
                    try:
                        for i, e in enumerate(sorted(entries, key=lambda x: (
                            GCM_PRIORITY.get(str(x.get("gcm", "unknown_gcm")), 99),
                            str(x["file"]),
                        ))):
                            src = e["file"]
                            gcm = str(e.get("gcm", "unknown_gcm"))
                            norm = normalize_to_canonical_var(
                                src,
                                var,
                                temp_dir / f"norm_{var}_{i:05d}.nc",
                                gcm=gcm,
                            )
                            member_files.extend(
                                split_sample_members_if_needed(
                                    norm,
                                    var,
                                    f"m_{i:05d}",
                                    temp_dir,
                                    gcm=gcm,
                                )
                            )
                    except Exception as ex:
                        print(f"[error] {case_rel} {scenario}/{var}/{version}/{time_key}: {ex}")
                        continue

                    if len(member_files) < args.min_files:
                        print(
                            f"[skip] {case_rel} {scenario}/{var}/{version}/{time_key}: "
                            f"only {len(member_files)} pooled member(s)"
                        )
                        continue

                    out_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        pool_member_files(member_files, out_file)
                        print(f"[ok] {out_file}")
                    except Exception as ex:
                        print(f"[error] {case_rel} {scenario}/{var}/{version}/{time_key}: {ex}")


if __name__ == "__main__":
    main()
