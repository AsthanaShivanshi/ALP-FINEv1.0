from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional

import xarray as xr

import config

SCENARIOS = {"historical", "ssp370"}
VARIABLES = {"pr", "tas"}
VAR_ALIASES = {"pr": ("pr", "precip"), "tas": ("tas", "temp")}
PERIODS = {"historical": (1981, 2014), "ssp370": (2015, 2099)}
SAMPLE_DIMS = {"sample", "samples"}


def resolve_input_folder(folder_arg: str) -> Path:
    p = Path(folder_arg)
    if p.exists():
        return p
    return Path(config.BASE_DIR) / "ALP-FINEv1.0/RCM_pipeline" / folder_arg


def resolve_output_root() -> Path:
    return Path(config.BASE_DIR) / "ALP-FINEv1.0/RCM_pipeline/Ensmeans_CFM"


def parse_folder_arg(args, unknown) -> Optional[str]:
    if args.folder:
        return args.folder
    if len(unknown) == 1 and unknown[0].startswith("--"):
        return unknown[0][2:]
    return None


def get_cdo_bin() -> str:
    env_bin = os.environ.get("CDO_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    found = shutil.which("cdo")
    if found:
        return found
    raise RuntimeError("CDO executable not found. Load cdo module or set CDO_BIN=/full/path/to/cdo.")


def extract_scenario(rel_parts) -> Optional[str]:
    return next((p for p in rel_parts if p in SCENARIOS), None)


def extract_version(rel_parts) -> str:
    try:
        i = rel_parts.index("day")
        return rel_parts[i + 2]
    except (ValueError, IndexError):
        return "unknown_version"


def _overlaps_period(scenario: str, y1: int, y2: int) -> bool:
    p1, p2 = PERIODS[scenario]
    return not (y2 < p1 or y1 > p2)


def _pick_best_range(cands: list[tuple[int, int, int]], scenario: str) -> tuple[int, int] | None:
    valid = [(a, b, pos) for (a, b, pos) in cands if a <= b and _overlaps_period(scenario, a, b)]
    if not valid:
        return None
    valid.sort(key=lambda t: ((t[1] - t[0]), t[2]), reverse=True)
    a, b, _ = valid[0]
    return a, b


def extract_time_key(filename: str, scenario: Optional[str] = None):
    """
    CFM rule: use the single-year token after the scenario in the filename.
    CFM_10samples_ssp370_2017-2017_UNet_...
    """
    scenario = scenario or "ssp370"

    # CFM: force per-file year key from the CFM prefix
    if filename.startswith("CFM_"):
        m = re.search(rf"CFM_\d+samples_{re.escape(scenario)}_(\d{{4}})-(\d{{4}})", filename)
        if m:
            y1, y2 = int(m.group(1)), int(m.group(2))
            return f"{y1}-{y2}", y1, y2

    tagged = [(int(m.group(1)), int(m.group(2)), m.start())
              for m in re.finditer(rf"{re.escape(scenario)}_(\d{{4}})-(\d{{4}})", filename)]
    picked = _pick_best_range(tagged, scenario)
    if picked is not None:
        y1, y2 = picked
        return f"{y1}-{y2}", y1, y2

    mt = re.search(r"_(\d{4})-(\d{4})\.nc$", filename)
    if mt:
        y1, y2 = int(mt.group(1)), int(mt.group(2))
        if _overlaps_period(scenario, y1, y2):
            return f"{y1}-{y2}", y1, y2

    generic = [(int(m.group(1)), int(m.group(2)), m.start())
               for m in re.finditer(r"(\d{4})-(\d{4})", filename)]
    picked = _pick_best_range(generic, scenario)
    if picked is not None:
        y1, y2 = picked
        return f"{y1}-{y2}", y1, y2

    return "all", None, None


def is_in_period(scenario: str, y1: Optional[int], y2: Optional[int]) -> bool:
    if y1 is None or y2 is None:
        return True
    return _overlaps_period(scenario, y1, y2)


def extract_model_member(rel_parts, scenario):
    try:
        i = rel_parts.index(scenario)
        model = rel_parts[i - 1] if i - 1 >= 0 else "unknown_model"
        member = rel_parts[i + 1] if i + 1 < len(rel_parts) else "unknown_member"
        return model, member
    except ValueError:
        return "unknown_model", "unknown_member"


@lru_cache(maxsize=16384)
def _available_vars_cached(cdo_bin: str, src: str):
    r = subprocess.run([cdo_bin, "-s", "showname", src], capture_output=True, text=True)
    if r.returncode != 0:
        return tuple()
    return tuple(tok.strip() for tok in r.stdout.split() if tok.strip())


def available_vars_in_file(cdo_bin: str, src: Path):
    return set(_available_vars_cached(cdo_bin, str(src)))


def resolve_var_in_file(cdo_bin: str, src: Path, target_var: str) -> Optional[str]:
    available = available_vars_in_file(cdo_bin, src)
    for cand in VAR_ALIASES.get(target_var, (target_var,)):
        if cand in available:
            return cand
    return None


def detect_canonical_vars(cdo_bin: str, src: Path):
    available = available_vars_in_file(cdo_bin, src)
    found = set()
    for canonical in VARIABLES:
        if any(alias in available for alias in VAR_ALIASES.get(canonical, (canonical,))):
            found.add(canonical)
    return found


def collect_groups(folder: Path, cdo_bin: str):
    groups = defaultdict(list)  # key: (scenario, model, var, version, time_key)
    for f in folder.rglob("*.nc"):
        if not f.is_file():
            continue
        rel = f.relative_to(folder)
        scenario = extract_scenario(rel.parts)
        if not scenario:
            continue

        version = extract_version(rel.parts)
        time_key, y1, y2 = extract_time_key(f.name, scenario=scenario)
        if not is_in_period(scenario, y1, y2):
            continue

        canonical_vars = detect_canonical_vars(cdo_bin, f)
        if not canonical_vars:
            continue

        model, member = extract_model_member(rel.parts, scenario)
        for var in canonical_vars:
            groups[(scenario, model, var, version, time_key)].append(
                {"file": f, "model": model, "member": member, "is_cfm": f.name.startswith("CFM_")}
            )
    return groups


def normalize_to_canonical_var(src: Path, var: str, idx: int, work_dir: Path, cdo_bin: str) -> Path:
    out = work_dir / f"norm_{var}_{idx}.nc"
    src_var = resolve_var_in_file(cdo_bin, src, var)
    if src_var is None:
        av = sorted(available_vars_in_file(cdo_bin, src))
        raise RuntimeError(f"Variable '{var}' not found in {src.name}. Available: {', '.join(av) if av else 'none'}")
    ops = [f"-setname,{var}"]
    if var == "pr":
        ops.append(f"-expr,{src_var}=max({src_var},0)")
    ops += [f"-selname,{src_var}"]
    cmd = [cdo_bin, "-O", "-L", *ops, str(src), str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or f"CDO normalization failed for {src}")
    return out


def split_sample_members_if_needed(norm_file: Path, var: str, tag: str, work_dir: Path):
    with xr.open_dataset(norm_file, decode_times=False) as ds:
        if var not in ds:
            return [norm_file]
        da = ds[var]
        sample_dim = next((d for d in da.dims if d.lower() in SAMPLE_DIMS), None)
        if sample_dim is None:
            return [norm_file]

        out_files = []
        for i in range(int(ds.sizes[sample_dim])):
            out = work_dir / f"{tag}_sample_{i:04d}.nc"
            ds.isel({sample_dim: i}, drop=True).to_netcdf(out)
            out_files.append(out)
        return out_files


def build_member_file_list(entries, var: str, work_dir: Path, cdo_bin: str):
    member_files = []
    for i, e in enumerate(sorted(entries, key=lambda x: str(x["file"]))):
        norm = normalize_to_canonical_var(e["file"], var, i, work_dir, cdo_bin)
        member_files.extend(split_sample_members_if_needed(norm, var, f"m_{i}", work_dir))
    return member_files


def run_cdo_mean(member_files, output_file: Path, cdo_bin: str):
    cmd = [cdo_bin, "-O", "-L", "-P", "1", "ensmean", *[str(p) for p in member_files], str(output_file)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "CDO ensmean failed")
    print(f"[ok] {output_file}")


def main():
    ap = argparse.ArgumentParser(description="Compute CFM ensemble means (historical/ssp370, pr/tas).")
    ap.add_argument("folder", nargs="?", help="Case folder under BC_SR/Bilinear_UNet_CFM, e.g. BC_SR/Bilinear_UNet_CFM/EQM_C")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--min_files", type=int, default=1)
    ap.add_argument("--gcms", nargs="*", default=None, metavar="GCM",
                    help="Restrict to specific GCM chains, e.g. --gcms EC-Earth3-Veg NorESM2-MM")
    args, unknown = ap.parse_known_args()

    folder_arg = parse_folder_arg(args, unknown)
    if not folder_arg:
        print("[error] missing folder. Use: ensmeans_cfm.py <folder>")
        print("  e.g.  ensmeans_cfm.py BC_SR/Bilinear_UNet_CFM/EQM_C")
        return

    in_folder = resolve_input_folder(folder_arg)
    if not in_folder.exists():
        print(f"[error] folder not found: {in_folder}")
        return

    try:
        cdo_bin = get_cdo_bin()
    except RuntimeError as e:
        print(f"[error] {e}")
        return

    groups = collect_groups(in_folder, cdo_bin)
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

    gcm_filter = set(args.gcms) if args.gcms else None
    all_models = sorted({k[1] for k in groups})

    with tempfile.TemporaryDirectory(prefix="ensmeans_cfm_tmp_", dir=str(out_root)) as tmp:
        work_dir = Path(tmp)

        for scenario in sorted(SCENARIOS):
            for model in all_models:
                if gcm_filter and model not in gcm_filter:
                    continue
                for var in sorted(VARIABLES):
                    keys = [k for k in groups if k[0] == scenario and k[1] == model and k[2] == var]
                    for (_, _, _, version, time_key) in sorted(keys, key=lambda x: (x[3], x[4])):
                        entries = groups[(scenario, model, var, version, time_key)]
                        out_dir = out_root / case_rel / model / scenario / "day" / var / version
                        out_file = out_dir / f"{model}_ensmean_{case_rel.name}_{scenario}_{var}_{time_key}.nc"

                        if out_file.exists() and not args.overwrite:
                            print(f"[skip] exists: {out_file}")
                            continue

                        print(f"[run] {model} {case_rel} {scenario}/{var}/{version}/{time_key}: {len(entries)} source file(s)")
                        if args.dry_run:
                            continue

                        try:
                            member_files = build_member_file_list(entries, var, work_dir, cdo_bin)
                        except RuntimeError as e:
                            print(f"[error] {model} {case_rel} {scenario}/{var}/{version}/{time_key}: {e}")
                            continue

                        if len(member_files) < args.min_files:
                            print(f"[skip] {model} {case_rel} {scenario}/{var}/{version}/{time_key}: only {len(member_files)} pooled member(s)")
                            continue

                        out_dir.mkdir(parents=True, exist_ok=True)
                        try:
                            run_cdo_mean(member_files, out_file, cdo_bin)
                        except RuntimeError as e:
                            print(f"[error] {model} {case_rel} {scenario}/{var}/{version}/{time_key}: {e}")


if __name__ == "__main__":
    main()
