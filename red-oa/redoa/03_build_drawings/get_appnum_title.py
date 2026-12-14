# %%
"""Merge invention titles and national classes into mapped_fig_captions.csv."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd


OA_TEXT_DIR = paths.OA_TEXT_DIR
INPUT_CSV = paths.MAPPED_CAPTIONS_CSV
OUTPUT_CSV = paths.MAPPED_CAPTIONS_WITH_TITLES_CSV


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


def enrich_csv():
	if not INPUT_CSV.exists():
		raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

	df = pd.read_csv(INPUT_CSV)
	unique_app_nums = df["app_num"].astype(str).unique()

	metadata_cache: Dict[str, Tuple[Optional[str], Optional[str]]] = {}

	for app_num in unique_app_nums:
		title, national_class = load_oa_text_metadata(app_num)
		metadata_cache[app_num] = (title, national_class)

	df["invention_title"] = df["app_num"].map(
		lambda x: metadata_cache.get(str(x), (None, None))[0] or ""
	)
	df["national_class"] = df["app_num"].map(
		lambda x: metadata_cache.get(str(x), (None, None))[1] or ""
	)

	df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

	enriched = (df["invention_title"] != "").sum()
	print(f"Enriched rows with invention_title: {enriched}/{len(df)}")
	print(f"Saved enriched CSV to {OUTPUT_CSV}")


if __name__ == "__main__":
	enrich_csv()
 
 # %%
df = pd.read_csv(paths.MAPPED_CAPTIONS_WITH_TITLES_CSV)
