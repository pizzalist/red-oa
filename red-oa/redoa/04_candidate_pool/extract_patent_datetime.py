# Reads DRW_images_crops under $REDOA_OUT/oa-{102,103}-pair/{query_patents,target_candidate_pool_deeppatent2_20}

# Goal: collect datetime info for the query and target patents in the above directories into a JSON file


import json
import re
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT_DIR.parent
QUERY_DIRS = {
    "oa-102-pair": DATA_ROOT / "oa-102-pair" / "query_patents" / "DRW_images_crops",
    "oa-103-pair": DATA_ROOT / "oa-103-pair" / "query_patents" / "DRW_images_crops",
}
TARGET_DIRS = {
    "oa-102-pair": DATA_ROOT
    / "oa-102-pair"
    / "target_candidate_pool_deeppatent2_20"
    / "DRW_images_crops",
    "oa-103-pair": DATA_ROOT
    / "oa-103-pair"
    / "target_candidate_pool_deeppatent2_20"
    / "DRW_images_crops",
}
REJ_KEYS = {
    "oa-102-pair": "hasRej102",
    "oa-103-pair": "hasRej103",
}
XML_DATE_RE = re.compile(r"^USD\d{6,8}-(\d{8})\.XML$", re.IGNORECASE)
DATE_YMD_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_query_datetime(query_dir: Path, rej_entries: dict) -> dict:
    result = {}
    for app_dir in query_dir.iterdir():
        if not app_dir.is_dir():
            continue
        app_num = app_dir.name
        entry = rej_entries.get(app_num)
        if not entry:
            continue
        submission_date = entry.get("submissionDate")
        normalized = normalize_date(str(submission_date)) if submission_date else None
        if normalized:
            result[app_num] = normalized
    return result


def normalize_date(date_str: str) -> Optional[str]:
    if not date_str:
        return None
    if len(date_str) == 8 and date_str.isdigit():
        return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    match = DATE_YMD_RE.match(date_str)
    if match:
        return "-".join(match.groups())
    return None


def _date_from_xml_files(app_dir: Path) -> Optional[str]:
    xml_files = list(app_dir.glob("*.XML")) + list(app_dir.glob("*.xml"))
    if not xml_files:
        return None
    dates = set()
    for xml_path in xml_files:
        match = XML_DATE_RE.match(xml_path.name)
        if not match:
            return None
        dates.add(match.group(1))
    if len(dates) != 1:
        return None
    return normalize_date(next(iter(dates)))


def _date_from_json(app_dir: Path) -> Optional[str]:
    preferred = app_dir / f"{app_dir.name}.json"
    json_paths = [preferred] if preferred.exists() else list(app_dir.glob("*.json"))
    if not json_paths:
        return None
    try:
        payload = load_json(json_paths[0])
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and "patentdate" in item:
                return normalize_date(str(item["patentdate"]))
    return None


def build_target_datetime(target_dir: Path) -> dict:
    result = {}
    for app_dir in target_dir.iterdir():
        if not app_dir.is_dir():
            continue
        date_val = _date_from_xml_files(app_dir) or _date_from_json(app_dir)
        if date_val:
            result[app_dir.name] = date_val
    return result


def _count_dirs(root_dir: Path) -> int:
    return sum(1 for d in root_dir.iterdir() if d.is_dir())


def validate_counts(query_output: dict, target_output: dict) -> None:
    for pair_name, query_dir in QUERY_DIRS.items():
        expected = _count_dirs(query_dir)
        actual = len(query_output.get(pair_name, {}))
        if expected != actual:
            print(f"[WARN] query {pair_name}: dir={expected} json={actual}")
        else:
            print(f"[OK] query {pair_name}: dir={expected} json={actual}")
    for pair_name, target_dir in TARGET_DIRS.items():
        expected = _count_dirs(target_dir)
        actual = len(target_output.get(pair_name, {}))
        if expected != actual:
            print(f"[WARN] target {pair_name}: dir={expected} json={actual}")
        else:
            print(f"[OK] target {pair_name}: dir={expected} json={actual}")


def main() -> None:
    filtered_path = ROOT_DIR / "dataset" / "odp" / "filtered_ctnf_by_rejcode.json"
    filtered_ctnf = load_json(filtered_path)

    output = {}
    for pair_name, query_dir in QUERY_DIRS.items():
        rej_key = REJ_KEYS[pair_name]
        rej_entries = filtered_ctnf.get(rej_key, {})
        output[pair_name] = build_query_datetime(query_dir, rej_entries)

    out_path = Path(__file__).with_name("query_patent_datetime.json")
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    target_output = {}
    for pair_name, target_dir in TARGET_DIRS.items():
        target_output[pair_name] = build_target_datetime(target_dir)

    target_path = Path(__file__).with_name("target_patent_datetime.json")
    target_path.write_text(json.dumps(target_output, indent=2) + "\n", encoding="utf-8")
    validate_counts(output, target_output)


if __name__ == "__main__":
    main()
