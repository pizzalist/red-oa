"""
Summarize per-class/year sampling counts for DeepPatent2 without copying assets.
- Excludes target patents from OA-102 and OA-103 datasets.
- Counts unique patents per (Locarno class, year) cell.
- Computes selected count as min(available, sample_size).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths

DEEPPATENT2_ROOT = paths.WORK_DIR / "deeppatent2"
OUTPUT_DIR = paths.OUTPUT_DIR

DATASETS = {
    "oa-102": paths.OUTPUT_DIR / "oa-102-pair",
    "oa-103": paths.OUTPUT_DIR / "oa-103-pair",
}

YEARS = range(2007, 2021)
SAMPLE_SIZE_PER_CELL = 20
RANDOM_SEED = 42


def extract_target_patent_ids(dataset_root: Path) -> set[str]:
    """Collect target patent IDs to be excluded."""
    target_dir = dataset_root / "target_patents_segmented" / "DRW_images_crops"
    target_ids: set[str] = set()
    if target_dir.exists():
        for item in target_dir.iterdir():
            if item.is_dir():
                target_ids.add(item.name)
    print(f"✓ {dataset_root.name} target patents: {len(target_ids):,}")
    return target_ids


def extract_locarno_class(top_level_class_locarno: str | None) -> str | None:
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
    target_ids: set[str],
) -> Dict[str, Dict[int, set]]:
    """Collect unique patent IDs for every (class, year) cell."""
    class_year_patents: Dict[str, Dict[int, set]] = defaultdict(lambda: defaultdict(set))

    for year in years:
        json_path = DEEPPATENT2_ROOT / str(year) / str(year) / f"design{year}.json"
        if not json_path.exists():
            print(f"⚠ JSON missing for {year}: {json_path}")
            continue

        try:
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"✗ Failed to load {json_path}: {exc}")
            continue

        processed = 0
        for entry in data:
            patent_id_full = entry.get("patentID") or ""
            if not patent_id_full:
                continue
            patent_id = (
                patent_id_full.split("-")[0]
                .replace("USD0", "D")
                .replace("USD", "D")
            )
            if patent_id in target_ids:
                continue
            locarno_class = extract_locarno_class(entry.get("top_level_class_locarno"))
            if not locarno_class:
                continue
            class_year_patents[locarno_class][year].add(patent_id)
            processed += 1
        print(f"✓ {year}: {processed:,} entries scanned")

    print(f"Total classes: {len(class_year_patents)}")
    return class_year_patents


def summarize_counts(
    class_year_patents: Dict[str, Dict[int, set]],
    sample_size: int,
    seed: int,
    dataset_label: str,
) -> List[dict]:
    rows: List[dict] = []
    for design_class in sorted(class_year_patents.keys()):
        for year in sorted(class_year_patents[design_class].keys()):
            available = len(class_year_patents[design_class][year])
            selected = min(available, sample_size)
            rows.append(
                {
                    "Dataset": dataset_label,
                    "Class": design_class,
                    "Year": year,
                    "Available": available,
                    "SelectedCount": selected,
                    "SampleSize": sample_size,
                    "Seed": seed,
                }
            )
    return rows


def save_dataset_csv(dataset_label: str, rows: List[dict]) -> Path:
    output_path = OUTPUT_DIR / f"deeppatent2_sample{SAMPLE_SIZE_PER_CELL}_counts_per_cell_{dataset_label}.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"✓ Saved: {output_path}")
    return output_path


def main() -> None:
    print("DeepPatent2 sampling count summary (no file copy)\n")

    combined_rows: List[dict] = []
    for dataset_label, dataset_root in DATASETS.items():
        print(f"\n--- {dataset_label} ---")
        target_ids = extract_target_patent_ids(dataset_root)
        class_year_patents = build_class_year_patents(YEARS, target_ids)
        rows = summarize_counts(
            class_year_patents,
            sample_size=SAMPLE_SIZE_PER_CELL,
            seed=RANDOM_SEED,
            dataset_label=dataset_label,
        )
        save_dataset_csv(dataset_label, rows)
        combined_rows.extend(rows)

    combined_path = OUTPUT_DIR / f"deeppatent2_sample{SAMPLE_SIZE_PER_CELL}_counts_per_cell_all.csv"
    pd.DataFrame(combined_rows).to_csv(combined_path, index=False)
    print(f"✓ Saved combined: {combined_path}\n")


if __name__ == "__main__":
    main()
