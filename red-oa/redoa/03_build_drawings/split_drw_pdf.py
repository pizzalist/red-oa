"""Split DRW PDFs into per-page images for single-version applications."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

import json
import logging
from pathlib import Path
from typing import Iterable, Optional

try:
    import fitz  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyMuPDF is required for PDF rasterisation. Install it via 'pip install pymupdf'."
    ) from exc


BASE_DIR = paths.WORK_DIR
SUMMARY_PATH = BASE_DIR / "single_version_folders_summary.json"
PDF_ROOT = BASE_DIR / "DRW"
OUTPUT_ROOT = BASE_DIR / "DRW_images"
TARGET_FILENAMES = {"DRW_v1.pdf", "DRW_NONBW_v1.pdf"}


def load_summary(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_pdf_path(application: str, date_str: Optional[str], pdf_name: str) -> Optional[Path]:
    app_dir = PDF_ROOT / application
    if not app_dir.exists():
        logging.warning("Application directory missing: %s", application)
        return None

    if date_str:
        date_dir = app_dir / date_str
        candidate = date_dir / pdf_name
        if candidate.exists():
            return candidate

    for candidate_dir in sorted(app_dir.iterdir()):
        candidate = candidate_dir / pdf_name
        if candidate.exists():
            return candidate

    logging.warning("PDF not found for application %s: %s", application, pdf_name)
    return None


def iter_target_entries(entries: Iterable[dict]) -> Iterable[tuple[str, Optional[str], str]]:
    for entry in entries:
        application = entry.get("application")
        files = entry.get("files", [])
        date_str = entry.get("date")

        if not application or not isinstance(files, list):
            continue

        for pdf_name in TARGET_FILENAMES.intersection(files):
            yield application, date_str, pdf_name


def convert_pdf_to_images(pdf_path: Path, application: str) -> None:
    output_dir = OUTPUT_ROOT 
    ensure_directory(output_dir)

    with fitz.open(pdf_path) as document:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            pixmap = page.get_pixmap()
            image_name = f"{application}_{page_index + 1:02d}.png"
            image_path = output_dir / image_name

            if image_path.exists():
                logging.info("Skipping existing image for %s: %s", application, image_name)
                continue

            pixmap.save(image_path)
            logging.info(
                "Saved page %s (%d) to %s",
                application,
                page_index + 1,
                image_path,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    entries = load_summary(SUMMARY_PATH)
    for application, date_str, pdf_name in iter_target_entries(entries):
        pdf_path = resolve_pdf_path(application, date_str, pdf_name)
        if not pdf_path:
            continue

        logging.info("Processing PDF for %s: %s", application, pdf_path)
        convert_pdf_to_images(pdf_path, application)


if __name__ == "__main__":
    main()