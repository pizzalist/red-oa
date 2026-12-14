#!/usr/bin/env python3
# %%
"""Download and extract design patents defined in design_patent_dates.json."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional, TextIO

from tqdm import tqdm

from get_bulk_data import (
    DOWNLOAD_DIR,
    EXTRACT_DIR,
    cleanup_temp_files,
    download_file,
    extract_archive_file,
    find_and_extract_design_patents,
    get_file_list_by_date,
)

DATES_JSON = Path(__file__).with_name("design_patent_dates.json")
DEFAULT_DELAY = 1.0  # seconds between downloads
LOG_DIR = Path(__file__).with_name("logs")
LOG_FILE = LOG_DIR / "download_single_design.log"
_LOG_HANDLE: Optional[TextIO] = None


def _get_log_handle() -> TextIO:
    global _LOG_HANDLE
    if _LOG_HANDLE is None or _LOG_HANDLE.closed:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _LOG_HANDLE = LOG_FILE.open("a", encoding="utf-8")
        _LOG_HANDLE.write(f"\n=== Session started {datetime.now():%Y-%m-%d %H:%M:%S} ===\n")
        _LOG_HANDLE.flush()
    return _LOG_HANDLE


def _append_log_line(message: str) -> None:
    handle = _get_log_handle()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    handle.write(f"[{timestamp}] {message}\n")
    handle.flush()


def _make_logger(writer: Optional[Callable[[str], None]] = None) -> Callable[[str], None]:
    output = writer or print

    def _log(message: str) -> None:
        output(message)
        _append_log_line(message)

    return _log


def _existing_extracted_path(patent_id: str) -> Optional[Path]:
    target_dir = EXTRACT_DIR / patent_id
    if not target_dir.exists():
        return None
    try:
        has_files = any(target_dir.iterdir())
    except OSError:
        has_files = True
    return target_dir if has_files else None


def _select_data_archives(file_infos: Iterable[dict]) -> list[dict]:
    selected: list[dict] = []
    for info in file_infos:
        name = (info.get("fileName") or "").strip()
        file_type = (info.get("fileTypeText") or "").lower()
        if not name:
            continue
        if file_type and "data" not in file_type:
            # skip DTD/metadata files
            continue
        upper = name.upper()
        if upper.endswith((".ZIP", ".TAR", ".TGZ", ".TAR.GZ", ".GZ")):
            selected.append(info)
    return selected


def download_design_patent(
    patent_id: str,
    *,
    issue_date: str,
    list_only: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> list[Path]:
    patent_id = patent_id.strip().upper()
    log = _make_logger(log_fn)

    existing_path = _existing_extracted_path(patent_id)
    if existing_path:
        log(f"Patent {patent_id} already extracted at {existing_path}. Skipping download.")
        return [existing_path]

    log(f"Patent {patent_id} -> issue date {issue_date}")
    files = get_file_list_by_date(issue_date, issue_date)
    archives = _select_data_archives(files)

    if not archives:
        raise RuntimeError(f"No downloadable files for date {issue_date}.")

    extracted_paths: list[Path] = []
    for info in archives:
        name = info.get("fileName")
        url = info.get("fileDownloadURI")
        log(f"Planning to download {name} ({url})")
        if list_only:
            continue

        archive_path = download_file(info, DOWNLOAD_DIR)
        if not archive_path:
            continue

        temp_extract_dir = DOWNLOAD_DIR / f"temp_{archive_path.stem}"
        extract_path = extract_archive_file(archive_path, temp_extract_dir)
        if not extract_path:
            continue

        found = find_and_extract_design_patents(extract_path, [patent_id], EXTRACT_DIR)
        if found:
            extracted_paths.append(EXTRACT_DIR / patent_id)

        cleanup_temp_files(temp_extract_dir, archive_path)

    if list_only:
        log("--list-only option: no actual download/extraction was performed.")
    return extracted_paths


def _load_design_dates(path: Path) -> list[tuple[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    items: list[tuple[str, str]] = []
    for pid, date_str in payload.items():
        if not date_str:
            continue
        pid_clean = (pid or "").strip().upper()
        if not pid_clean:
            continue
        items.append((pid_clean, date_str))
    items.sort(key=lambda x: x[1])
    return items


def download_all_design_patents(
    *,
    json_path: Path = DATES_JSON,
    list_only: bool = False,
    limit: Optional[int] = None,
    delay: float = DEFAULT_DELAY,
) -> None:
    gen_log = _make_logger(print)
    items = _load_design_dates(json_path)
    if limit is not None:
        items = items[:limit]
    if not items:
        gen_log("No patents to download (date data is empty).")
        return

    progress = tqdm(items, desc="Downloading design patents", unit="patent")
    progress_log = _make_logger(progress.write)
    errors: dict[str, str] = {}
    success = 0
    for pid, issue_date in progress:
        try:
            extracted = download_design_patent(
                pid,
                issue_date=issue_date,
                list_only=list_only,
                log_fn=progress.write,
            )
        except Exception as exc:  # pylint: disable=broad-except
            errors[pid] = str(exc)
            progress_log(f"Failed: {pid} ({exc})")
            progress.set_postfix(last_id=pid, status="fail", success=success, fail=len(errors))
        else:
            if extracted:
                progress_log(f"Done: {pid} ({issue_date}) -> {len(extracted)} extracted")
            success += 1
            progress.set_postfix(last_id=pid, status="ok", success=success, fail=len(errors))
        if delay:
            time.sleep(delay)

    progress.close()
    if errors:
        gen_log(f"{len(errors)} failures in total. Last 5:")
        for pid, msg in list(errors.items())[-5:]:
            gen_log(f"  - {pid}: {msg}")
    else:
        gen_log("All design patents downloaded")

TARGET_PATENT_ID = "D543018"
TARGET_ISSUE_DATE = "2007-05-22"
LIST_ONLY = False  # False performs the actual download/extraction
RUN_ALL = True
LIMIT = None  # e.g. 10 downloads only the first 10


if __name__ == "__main__":
    if RUN_ALL:
        download_all_design_patents(
            json_path=DATES_JSON,
            list_only=LIST_ONLY,
            limit=LIMIT,
        )
    else:
        paths = download_design_patent(
            TARGET_PATENT_ID,
            issue_date=TARGET_ISSUE_DATE,
            list_only=LIST_ONLY,
        )
        if paths:
            print(f"Extraction complete: {paths}")
