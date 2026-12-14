"""Build a design-patent→date JSON map using PatentsView PatentSearch API.

This simplified version has no CLI. Run `python build_patent_date_map.py` and it
will read `citation_103_design_pairs.json`, fetch every primary/secondary patent
date using the existing `get_patent_date_by_id` helper, and continuously write
results to `design_patent_dates.json` after each lookup while showing a tqdm
progress bar.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Set

from tqdm import tqdm

from requests import HTTPError

from get_datetime_by_patentid import get_patent_date_by_id

DEFAULT_INPUT = Path(__file__).with_name("citation_103_design_pairs.json")
DEFAULT_OUTPUT = Path(__file__).with_name("design_patent_dates.json")
API_KEY = ""
RATE_LIMIT_DELAY = 1.5  # seconds between calls (≈40 requests/min)
MAX_ATTEMPTS = 5
BACKOFF_BASE = 2.0  # seconds


def _collect_ids(payload: Dict[str, dict]) -> Set[str]:
    ids: Set[str] = set()
    for entry in payload.values():
        if not isinstance(entry, dict):
            continue
        for bucket in ("primary", "secondary"):
            values = entry.get(bucket) or []
            if not isinstance(values, Sequence):
                continue
            for raw in values:
                if not raw:
                    continue
                pid = str(raw).strip()
                if pid:
                    ids.add(pid)
    return ids


def _load_data(path: Path) -> Dict[str, dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_output(path: Path, data: Dict[str, Optional[str]]) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def _fetch_with_backoff(pid: str, progress: tqdm) -> Optional[str]:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return get_patent_date_by_id(pid, api_key=API_KEY)
        except HTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status == 429 and attempt < MAX_ATTEMPTS:
                wait = BACKOFF_BASE * attempt
                progress.write(f"429 Too Many Requests for {pid}; retrying in {wait:.1f}s (attempt {attempt})")
                time.sleep(wait)
                continue
            raise


def main() -> int:
    payload = _load_data(DEFAULT_INPUT)
    ids = sorted(_collect_ids(payload))
    if not ids:
        print("No patent IDs found in citation file.")
        return 0

    results: Dict[str, Optional[str]] = {}
    errors: Dict[str, str] = {}

    progress = tqdm(ids, desc="Fetching patent dates", unit="patent")
    for pid in progress:
        try:
            date_val = _fetch_with_backoff(pid, progress)
        except Exception as exc:  # pylint: disable=broad-except
            errors[pid] = str(exc)
            date_val = None
            progress.write(f"Failed {pid}: {exc}")
        results[pid] = date_val
        _write_output(DEFAULT_OUTPUT, results)
        time.sleep(RATE_LIMIT_DELAY)

    progress.close()
    print(f"Processed {len(results)} patent ids — output saved to {DEFAULT_OUTPUT}")
    if errors:
        print(f"Encountered {len(errors)} errors; IDs remain with null date.", file=sys.stderr)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
