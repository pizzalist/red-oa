
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths


ROOT_DIR = Path(__file__).resolve().parents[2]
FILTERED_CTNR_PATH = ROOT_DIR / "dataset" / "odp" / "filtered_ctnf_by_rejcode.json"
FILTERED_102_PATH = Path(__file__).with_name("filtered_citation_102_design_pairs.json")
FILTERED_103_PATH = Path(__file__).with_name("filtered_citation_103_design_pairs.json")
OA_TEXT_DIR = paths.OA_TEXT_DIR
OUTPUT_PATH = Path(__file__).with_name("query_classcode.json")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_obsid_map_by_rej(
    filtered_ctnf: dict, allowed_by_rej: Dict[str, Set[str]]
) -> Dict[str, Dict[str, Set[str]]]:
    obs_to_apps_by_rej: Dict[str, Dict[str, Set[str]]] = {}
    for key in ("hasRej102", "hasRej103"):
        allowed_apps = allowed_by_rej.get(key, set())
        entries = filtered_ctnf.get(key, {})
        obs_to_apps: Dict[str, Set[str]] = {}
        for app_num, entry in entries.items():
            if app_num not in allowed_apps:
                continue
            obs_id = entry.get("obsoleteDocumentIdentifier")
            if not obs_id:
                continue
            obs_to_apps.setdefault(obs_id, set()).add(app_num)
        obs_to_apps_by_rej[key] = obs_to_apps
    return obs_to_apps_by_rej


def _norm_class(value: Optional[object]) -> str:
    if value is None:
        return "UNKNOWN"
    if isinstance(value, list):
        if not value:
            return "UNKNOWN"
        value = value[0]
    value_str = str(value).strip()
    if not value_str:
        return "UNKNOWN"
    if value_str.isdigit():
        return f"D{value_str}"
    return value_str


def _iter_json_files(directory: Path) -> Iterable[Path]:
    return (p for p in directory.iterdir() if p.is_file() and p.suffix == ".json")


def extract_classcodes_by_rej(
    oa_text_dir: Path, obs_to_apps_by_rej: Dict[str, Dict[str, Set[str]]]
) -> Tuple[Dict[str, Dict[str, dict]], Dict[str, Counter]]:
    results_by_rej: Dict[str, Dict[str, dict]] = {
        key: {} for key in obs_to_apps_by_rej
    }
    class_counts_by_rej: Dict[str, Counter] = {
        key: Counter() for key in obs_to_apps_by_rej
    }
    pending_by_rej: Dict[str, Set[str]] = {}
    for key, obs_to_apps in obs_to_apps_by_rej.items():
        pending_apps: Set[str] = set()
        for apps in obs_to_apps.values():
            pending_apps.update(apps)
        pending_by_rej[key] = pending_apps

    for json_path in _iter_json_files(oa_text_dir):
        if all(not pending for pending in pending_by_rej.values()):
            break
        try:
            data = load_json(json_path)
        except (OSError, json.JSONDecodeError):
            continue

        docs = data.get("response", {}).get("docs", [])
        for doc in docs:
            obs_raw = doc.get("obsoleteDocumentIdentifier")
            if isinstance(obs_raw, list):
                obs_ids = [str(val) for val in obs_raw if val]
            elif obs_raw:
                obs_ids = [str(obs_raw)]
            else:
                obs_ids = []

            if not obs_ids:
                continue

            national_class = _norm_class(doc.get("nationalClass"))
            national_subclass = _norm_class(doc.get("nationalSubclass"))

            for rej_key, obs_to_apps in obs_to_apps_by_rej.items():
                if not pending_by_rej[rej_key]:
                    continue
                for obs_id in obs_ids:
                    if obs_id not in obs_to_apps:
                        continue
                    for app_num in obs_to_apps[obs_id]:
                        if app_num in results_by_rej[rej_key]:
                            continue
                        results_by_rej[rej_key][app_num] = {
                            "nationalClass": national_class,
                            "nationalSubclass": national_subclass,
                        }
                        class_counts_by_rej[rej_key][
                            (national_class, national_subclass)
                        ] += 1
                        pending_by_rej[rej_key].discard(app_num)
            if all(not pending for pending in pending_by_rej.values()):
                break

    return results_by_rej, class_counts_by_rej


def print_distribution(class_counts: Counter, title: str) -> None:
    class_totals = Counter()
    for (cls, _sub), count in class_counts.items():
        class_totals[cls] += count

    rows = sorted(class_totals.items(), key=lambda x: (-x[1], x[0]))
    header = f"{'nationalClass':>13} {'count':>8}"
    print(title)
    print(header)
    print("-" * len(header))
    for cls, count in rows:
        print(f"{cls:>13} {count:>8}")


def main() -> None:
    filtered_ctnf = load_json(FILTERED_CTNR_PATH)
    filtered_102 = load_json(FILTERED_102_PATH)
    filtered_103 = load_json(FILTERED_103_PATH)
    allowed_by_rej = {
        "hasRej102": set(filtered_102.keys()),
        "hasRej103": set(filtered_103.keys()),
    }
    obs_to_apps_by_rej = build_obsid_map_by_rej(filtered_ctnf, allowed_by_rej)

    results_by_rej, counts_by_rej = extract_classcodes_by_rej(
        OA_TEXT_DIR, obs_to_apps_by_rej
    )
    OUTPUT_PATH.write_text(
        json.dumps(results_by_rej, indent=2) + "\n", encoding="utf-8"
    )

    for rej_key in ("hasRej102", "hasRej103"):
        results = results_by_rej.get(rej_key, {})
        print(f"{rej_key} matched app nums: {len(results)}")
        print_distribution(counts_by_rej.get(rej_key, Counter()), f"[{rej_key}]")


if __name__ == "__main__":
    main()
