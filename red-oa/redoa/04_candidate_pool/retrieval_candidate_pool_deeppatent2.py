"""
DeepPatent2 retrieval candidate pool builder
-------------------------------------------
1. Loads DeepPatent2 JSON files (default 2007-2020) while excluding OA-103 target patents.
2. Collects patent IDs for every (Locarno top-level class, year) cell.
3. Randomly samples up to SAMPLE_SIZE patent IDs per cell with a fixed RANDOM_SEED.
4. Saves the aggregated sample list plus per-cell details as CSV files.
5. Copies the sampled patents' Original/Segmentednew assets + metadata JSON into
   $REDOA_OUT/oa-103-pair/candidate_pool_deeppatent2_20/DRW_images_crops.
6. Aggregates each patent's caption info into a JSON file saved under the candidate pool path.
"""

import json
import random
import shutil
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from tqdm import tqdm

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths

DEEPPATENT2_ROOT = paths.WORK_DIR / "deeppatent2"
TARGET_PATENTS_DIR = paths.OUTPUT_DIR / "oa-102-pair" / "target_patents_segmented" / "DRW_images_crops"
OUTPUT_DIR = paths.OUTPUT_DIR
CANDIDATE_POOL_ROOT = paths.OUTPUT_DIR / "oa-102-pair" / "candidate_pool_deeppatent2_20"
CANDIDATE_POOL_ASSETS_DIR = CANDIDATE_POOL_ROOT / "DRW_images_crops"
CANDIDATE_POOL_SUMMARY_JSON = CANDIDATE_POOL_ROOT / "fig_captions_llm_results.json"
LLM_CAPTIONS_JSON = paths.OUTPUT_DIR / "oa-102-pair" / "target_patents_segmented" / "102_target_patents_segmented_fig_captions.json"

YEARS = range(2007, 2021)
SAMPLE_SIZE_PER_CELL = 20
RANDOM_SEED = 42


@dataclass
class PatentAssets:
    entries: List[dict]
    base_dir: Path


def extract_target_patent_ids() -> set:
    """Return OA-103 target patent IDs to be excluded."""
    target_ids: set = set()
    if TARGET_PATENTS_DIR.exists():
        for item in TARGET_PATENTS_DIR.iterdir():
            if item.is_dir():
                target_ids.add(item.name)
    print(f"✓ Target patents loaded: {len(target_ids):,}")
    return target_ids


def extract_locarno_class(top_level_class_locarno: str) -> Optional[str]:
    """Extract 2-digit Locarno top-level class (01-32)."""
    if not top_level_class_locarno:
        return None
    locarno_str = str(top_level_class_locarno).strip()
    if locarno_str.isdigit() and len(locarno_str) == 2:
        value = int(locarno_str)
        if 1 <= value <= 32:
            return locarno_str
    return None


def build_class_year_patents(
    years: Iterable[int],
) -> Tuple[Dict[str, Dict[int, set]], Dict[str, PatentAssets]]:
    """Collect patent IDs for every (class, year) cell and index their assets."""
    target_ids = extract_target_patent_ids()
    class_year_patents: Dict[str, Dict[int, set]] = defaultdict(lambda: defaultdict(set))
    asset_index: Dict[str, PatentAssets] = {}

    for year in years:
        json_path = DEEPPATENT2_ROOT / str(year) / str(year) / f"design{year}.json"
        if not json_path.exists():
            print(f"⚠ JSON missing for {year}: {json_path}")
            continue

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"✗ Failed to load {json_path}: {exc}")
            continue

        processed = 0
        base_dir = json_path.parent
        for entry in data:
            patent_id_full = entry.get("patentID") or ""
            if not patent_id_full:
                continue
            patent_id = patent_id_full.split("-")[0].replace("USD0", "D").replace("USD", "D")
            if patent_id in target_ids:
                continue
            locarno_class = extract_locarno_class(entry.get("top_level_class_locarno", ""))
            if not locarno_class:
                continue
            class_year_patents[locarno_class][year].add(patent_id)
            if patent_id not in asset_index:
                asset_index[patent_id] = PatentAssets(entries=[], base_dir=base_dir)
            asset_index[patent_id].entries.append(entry)
            processed += 1
        print(f"✓ {year}: {processed:,} patents added")

    print(f"Total classes: {len(class_year_patents)}")
    return class_year_patents, asset_index


def sample_patent_ids(
    class_year_patents: Dict[str, Dict[int, set]],
    sample_size: int,
    seed: int,
) -> Tuple[List[str], List[dict]]:
    """Randomly sample up to sample_size IDs per cell using a fixed seed."""
    rng = random.Random(seed)
    aggregated_ids: List[str] = []
    per_cell_details: List[dict] = []

    for design_class in sorted(class_year_patents.keys()):
        for year in sorted(class_year_patents[design_class].keys()):
            ids = sorted(class_year_patents[design_class][year])
            if not ids:
                continue
            if len(ids) <= sample_size:
                selected = ids
            else:
                selected = sorted(rng.sample(ids, sample_size))
            aggregated_ids.extend(selected)
            per_cell_details.append(
                {
                    "Class": design_class,
                    "Year": year,
                    "Available": len(ids),
                    "SelectedCount": len(selected),
                    "PatentIDs": selected,
                }
            )
    return aggregated_ids, per_cell_details


def save_csv_outputs(aggregated_ids: Sequence[str], per_cell_details: Sequence[dict]) -> None:
    """Persist CSV files for downstream use."""
    aggregated_path = OUTPUT_DIR / "deeppatent2_sample20_patent_ids.csv"
    pd.DataFrame({"PatentID": aggregated_ids}).to_csv(aggregated_path, index=False)
    print(f"✓ Aggregated IDs saved to {aggregated_path.name} ({len(aggregated_ids):,} rows)")

    per_cell_path = OUTPUT_DIR / "deeppatent2_sample20_patent_ids_per_cell.csv"
    per_cell_df = pd.DataFrame(per_cell_details)
    if not per_cell_df.empty:
        per_cell_df["PatentIDs"] = per_cell_df["PatentIDs"].apply(lambda ids: " ".join(ids))
    per_cell_df.to_csv(per_cell_path, index=False)
    print(f"✓ Per-cell details saved to {per_cell_path.name} ({len(per_cell_df):,} rows)")


def candidate_paths(base_dir: Path, folder_name: str, filename: str) -> List[Path]:
    """Return likely locations for an asset file."""
    return [
        base_dir / folder_name / filename,
        base_dir / base_dir.name / folder_name / filename,
        base_dir / filename,
    ]


def copy_files(
    filenames: Iterable[str],
    folder_name: str,
    base_dir: Path,
    dest_dir: Path,
) -> Tuple[int, List[str]]:
    copied = 0
    missing: List[str] = []
    for filename in set(filter(None, filenames)):
        found = None
        for candidate in candidate_paths(base_dir, folder_name, filename):
            if candidate.exists():
                found = candidate
                break
        if found is None:
            missing.append(filename)
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found, dest_dir / filename)
        copied += 1
    return copied, missing


def write_metadata(entries: Sequence[dict], dest_root: Path, patent_id: str) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    metadata_path = dest_root / f"{patent_id}.json"
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(entries, fh, ensure_ascii=False, indent=2)


def copy_sample_assets(sample_ids: Sequence[str], asset_index: Dict[str, PatentAssets]) -> List[str]:
    if not sample_ids:
        print("No sample IDs to copy.")
        return []

    CANDIDATE_POOL_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    missing_map: Dict[str, List[str]] = {}
    copied_figures = 0
    copied_segments = 0
    processed_ids: List[str] = []

    for patent_id in tqdm(sorted(set(sample_ids)), desc="Copying sampled assets"):
        asset = asset_index.get(patent_id)
        if asset is None:
            print(f"✗ Asset data missing for {patent_id}")
            continue
        dest_root = CANDIDATE_POOL_ASSETS_DIR / patent_id
        dest_root.mkdir(parents=True, exist_ok=True)

        figure_names = {entry.get("figure_file") for entry in asset.entries}
        segment_names = {entry.get("subfigure_file") for entry in asset.entries}

        figs, missing_figs = copy_files(figure_names, "Original", asset.base_dir, dest_root / "Original")
        segs, missing_segs = copy_files(
            segment_names,
            "Segmentednew",
            asset.base_dir,
            dest_root / "Segmentednew",
        )
        copied_figures += figs
        copied_segments += segs
        if missing_figs or missing_segs:
            missing_map[patent_id] = missing_figs + missing_segs

        write_metadata(asset.entries, dest_root, patent_id)
        processed_ids.append(patent_id)

    print(
        f"\n✓ Candidate pool saved to {CANDIDATE_POOL_ASSETS_DIR}. "
        f"Copied {copied_figures} Original + {copied_segments} Segmentednew files."
    )
    if missing_map:
        print(f"⚠ Missing files for {len(missing_map)} patents.")
        for patent_id, files in missing_map.items():
            print(f"  - {patent_id}: {', '.join(files)}")
    return processed_ids


def copy_existing_target_assets() -> List[str]:
    if not TARGET_PATENTS_DIR.exists():
        print(f"⚠ Target segmented directory not found: {TARGET_PATENTS_DIR}")
        return []

    target_dirs = sorted([d for d in TARGET_PATENTS_DIR.iterdir() if d.is_dir()])
    if not target_dirs:
        print("⚠ No target directories to copy.")
        return []

    copied_ids: List[str] = []
    CANDIDATE_POOL_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for src_dir in tqdm(target_dirs, desc="Copying existing target assets"):
        dest_dir = CANDIDATE_POOL_ASSETS_DIR / src_dir.name
        shutil.copytree(src_dir, dest_dir, dirs_exist_ok=True)
        copied_ids.append(src_dir.name)
    print(f"✓ Copied existing target patents: {len(copied_ids)}")
    return copied_ids


def summarize_candidate_pool_metadata(processed_ids: Sequence[str]) -> None:
    if not processed_ids:
        print("No processed patents to summarize.")
        return

    all_results: Dict[str, dict] = {}
    for patent_id in tqdm(sorted(set(processed_ids)), desc="Summarizing metadata"):
        patent_dir = CANDIDATE_POOL_ASSETS_DIR / patent_id
        json_file = patent_dir / f"{patent_id}.json"
        if not json_file.exists():
            continue
        try:
            with json_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            print(f"✗ Failed to read metadata for {patent_id}: {exc}")
            continue
        if not data:
            continue
        invention_title = data[0].get("object_title")
        national_class = data[0].get("classification_national")
        captions = {}
        for entry in data:
            figid = entry.get("figid")
            if not figid:
                continue
            captions[figid] = entry.get("caption", "")
        all_results[patent_id] = {
            "invention_title": invention_title,
            "national_class": national_class,
            "captions": captions,
        }

    CANDIDATE_POOL_ROOT.mkdir(parents=True, exist_ok=True)
    if LLM_CAPTIONS_JSON.exists():
        try:
            with LLM_CAPTIONS_JSON.open("r", encoding="utf-8") as fh:
                llm_data = json.load(fh)
            all_results.update(llm_data)
            print(f"✓ Merged existing fig_captions_llm_results: {len(llm_data)}")
        except Exception as exc:
            print(f"✗ Failed to load LLM caption JSON: {exc}")
    else:
        print(f"⚠ LLM caption JSON not found: {LLM_CAPTIONS_JSON}")

    with CANDIDATE_POOL_SUMMARY_JSON.open("w", encoding="utf-8") as fh:
        json.dump(all_results, fh, ensure_ascii=False, indent=2)
    print(f"✓ Saved caption summary JSON: {CANDIDATE_POOL_SUMMARY_JSON}")


def main() -> None:
    print("Retrieval candidate pool construction started\n")
    class_year_patents, asset_index = build_class_year_patents(YEARS)
    aggregated_ids, per_cell_details = sample_patent_ids(
        class_year_patents, sample_size=SAMPLE_SIZE_PER_CELL, seed=RANDOM_SEED
    )
    unique_ids = len(set(aggregated_ids))
    print(f"\nTotal samples: {len(aggregated_ids):,} (unique {unique_ids:,})")
    save_csv_outputs(aggregated_ids, per_cell_details)
    processed_ids = copy_sample_assets(aggregated_ids, asset_index)
    target_ids = copy_existing_target_assets()
    summarize_candidate_pool_metadata(processed_ids + target_ids)
    print("\nDone!")


if __name__ == "__main__":
    main()


#%%
import os

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths
json_path = str(paths.OUTPUT_DIR / "oa-103-pair" / "candidate_pool_deeppatent2_20" / "fig_captions_llm_results.json")
dir_path = str(paths.OUTPUT_DIR / "oa-103-pair" / "candidate_pool_deeppatent2_20" / "DRW_images_crops")
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
    
# Number of directories in dir_path
dir_count = len([name for name in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, name))])
print(f"Directory count: {dir_count}")
# Number of keys in data
data_key_count = len(data.keys())
print(f"JSON key count: {data_key_count}")