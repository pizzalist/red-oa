#!/usr/bin/env python3
"""Enrich fig_captions_llm_results.json with invention_title and national_class.

This script mirrors the logic in get_appnum_title.py but writes the metadata
back into the per-app entry in fig_captions_llm_results.json instead of
creating a CSV.

Resulting JSON structure for each app_num:
{
  "29235740": {
    "source": "OCR",
    "captions": { ... },
    "invention_title": "...",      # added
    "national_class": "D14"        # added
  },
  ...
}
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

OA_TEXT_DIR = paths.OA_TEXT_DIR
FIG_CAPTIONS_JSON = paths.FIG_CAPTIONS_JSON
BACKUP_JSON = FIG_CAPTIONS_JSON.with_suffix(".with_titles_backup.json")


def safe_first(value):
	"""Return the first non-empty item from a list or the value itself."""
	if value is None:
		return None
	if isinstance(value, list):
		for item in value:
			if item:
				return item
		return None
	return value or None


def extract_metadata(doc: Dict) -> Tuple[Optional[str], Optional[str]]:
	"""Extract invention title and national class from a doc entry."""
	title = safe_first(
		doc.get("inventionTitle")
		or doc.get("sections.inventionTitleText")
		or doc.get("sections.specificationTitleText")
	)

	national_class = safe_first(
		doc.get("sections.nationalClass") or doc.get("nationalClass")
	)

	return title, national_class


def load_oa_text_metadata(app_num: str) -> Tuple[Optional[str], Optional[str]]:
	"""Load OA text JSON for a given app_num and extract metadata.

	Returns (title, national_class), both possibly None.
	"""
	json_path = OA_TEXT_DIR / f"{app_num}_oa_text.json"
	if not json_path.exists():
		return None, None

	try:
		with open(json_path, "r", encoding="utf-8") as f:
			payload = json.load(f)
	except json.JSONDecodeError:
		return None, None

	docs = payload.get("response", {}).get("docs", [])
	if not docs:
		return None, None

	return extract_metadata(docs[0])


def enrich_fig_captions_json() -> None:
	"""Enrich fig_captions_llm_results.json in-place with title/class per app_num."""
	if not FIG_CAPTIONS_JSON.exists():
		raise FileNotFoundError(f"Caption JSON not found: {FIG_CAPTIONS_JSON}")

	with open(FIG_CAPTIONS_JSON, "r", encoding="utf-8") as f:
		fig_data: Dict[str, Dict] = json.load(f)

	# Backup original file for safety
	if not BACKUP_JSON.exists():
		with open(BACKUP_JSON, "w", encoding="utf-8") as f_back:
			json.dump(fig_data, f_back, ensure_ascii=False, indent=2)
		print(f"Created backup JSON at {BACKUP_JSON}")

	metadata_cache: Dict[str, Tuple[Optional[str], Optional[str]]] = {}

	app_nums = list(fig_data.keys())
	for app_num in app_nums:
		# Try cache first
		if app_num in metadata_cache:
			title, national_class = metadata_cache[app_num]
		else:
			title, national_class = load_oa_text_metadata(app_num)
			metadata_cache[app_num] = (title, national_class)

		entry = fig_data.get(app_num, {})
		# Only set if found, otherwise leave as empty string for consistency
		entry["invention_title"] = title or ""
		entry["national_class"] = national_class or ""
		fig_data[app_num] = entry

	with open(FIG_CAPTIONS_JSON, "w", encoding="utf-8") as f:
		json.dump(fig_data, f, ensure_ascii=False, indent=2)

	enriched = sum(1 for v in fig_data.values() if v.get("invention_title"))
	print(f"Enriched entries with invention_title: {enriched}/{len(fig_data)}")
	print(f"Updated JSON saved to {FIG_CAPTIONS_JSON}")


if __name__ == "__main__":
	enrich_fig_captions_json()
