# %%
# goal : iterate over rejection records and extract 102/103 rejection info
# how : hasRej102 or hasRej103 == 1, legacyDocumentCodeIdentifier == 'CTNF'
# - obsoleteDocumentIdentifier is required to match the CTNF against oa_text
# - if multiple CTNFs exist for the same rejection code, pick the oldest one

from collections import defaultdict
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import tqdm

# %%
ROOT_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent


def update_ctnf(ctnf_dict: Dict[str, Dict[str, str]], doc: Dict[str, any]):
    existing = ctnf_dict.get(doc["patentApplicationNumber"])

    # If an entry exists with a different CTNF, keep the older one
    if existing:
        if (
            existing["obsoleteDocumentIdentifier"] != doc["obsoleteDocumentIdentifier"]
        ) and (existing["submissionDate"] > doc["submissionDate"]):
            ctnf_dict[doc["patentApplicationNumber"]] = {
                "obsoleteDocumentIdentifier": doc["obsoleteDocumentIdentifier"],
                "submissionDate": doc["submissionDate"],
            }
    # No existing entry: add it
    else:
        ctnf_dict[doc["patentApplicationNumber"]] = {
            "obsoleteDocumentIdentifier": doc["obsoleteDocumentIdentifier"],
            "submissionDate": doc["submissionDate"],
        }
    return ctnf_dict


def filter_ctnf(json_paths: Iterable[Path]) -> Dict[str, List[str]]:
    rej102 = defaultdict()
    rej103 = defaultdict()

    for json_path in tqdm.tqdm(json_paths, desc="Processing rejection JSON files"):
        try:
            with json_path.open("r", encoding="utf-8") as fp:
                data = json.load(fp)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[WARN] Failed to load {json_path}: {exc}", file=sys.stderr)
            continue

        rej_docs = data.get("response", {}).get("docs", [])

        for doc in tqdm.tqdm(rej_docs, desc="Processing documents", leave=False):
            if (
                doc.get("hasRej102", 0)
                and doc.get("legacyDocumentCodeIdentifier") == "CTNF"
            ):
                rej102 = update_ctnf(rej102, doc)

            if (
                doc.get("hasRej103", 0)
                and doc.get("legacyDocumentCodeIdentifier") == "CTNF"
            ):
                rej103 = update_ctnf(rej103, doc)

    return {
        "hasRej102": rej102,
        "hasRej103": rej103,
    }


def _iter_json_files(directory: Path) -> Iterable[Path]:
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".json"
    )


def main(rej_dir_path: str, output_path: str):
    json_files = _iter_json_files(rej_dir_path)

    result = filter_ctnf(json_files)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=4)


# %%
if __name__ == "__main__":
    rej_dir_path = Path(f"{ROOT_DIR}/dataset/odp/rejection")
    output_path = Path(f"{ROOT_DIR}/dataset/odp/filtered_ctnf_by_rejcode.json")
    main(rej_dir_path, output_path)

# %%
