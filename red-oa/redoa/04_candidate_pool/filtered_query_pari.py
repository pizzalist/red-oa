import json
from pathlib import Path
from typing import Dict, List

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths


PAIRS_PATH = Path(
    str(paths.OUTPUT_DIR / "oa-102-pair" / "citation_102_design_pairs.json")
)
OUTPUT_PATH = Path(
    str(paths.OUTPUT_DIR / "filtered_citation_102_design_pairs.json")
)
DRW_DIR = Path(
    str(paths.OUTPUT_DIR / "oa-102-pair" / "target_patents_segmented" / "DRW_images_crops")
)
QUERY_DIR = Path(
    str(paths.OUTPUT_DIR / "oa-102-pair" / "query_patents" / "DRW_images_crops")
)


def load_pairs(path: Path) -> Dict[str, Dict[str, List[str]]]:
    if not path.exists():
        raise FileNotFoundError(f"pairs file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_available_design_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"directory not found: {path}")
    return {p.name for p in path.iterdir() if p.is_dir()}


def filter_refs(refs: List[str], available_ids: set[str]) -> List[str]:
    return [rid for rid in refs if rid in available_ids]


def main() -> None:
    pairs = load_pairs(PAIRS_PATH)
    available_ids = get_available_design_ids(DRW_DIR)
    available_queries = get_available_design_ids(QUERY_DIR)

    kept = 0
    filtered_pairs: Dict[str, Dict[str, List[str]]] = {}
    missing_queries = 0

    for app_num, refs in pairs.items():
        if app_num not in available_queries:
            missing_queries += 1
            continue
        primary = filter_refs(refs.get("primary", []), available_ids)
        secondary = filter_refs(refs.get("secondary", []), available_ids)
        if primary or secondary:
            kept += 1
            filtered_pairs[app_num] = {
                "primary": primary,
                "secondary": secondary,
            }

    print(f"total keys: {len(pairs)}")
    print(f"missing query keys: {missing_queries}")
    print(f"kept keys: {kept}")
    print(f"removed keys: {len(pairs) - kept}")
    OUTPUT_PATH.write_text(
        json.dumps(filtered_pairs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved filtered pairs: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
