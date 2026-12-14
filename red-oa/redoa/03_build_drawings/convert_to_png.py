#!/usr/bin/env python3
"""Convert extracted USPTO design patent assets to target structure.

- Input root:   $REDOA_WORK/uspto_bulk_data/extracted_patents
- Output root:  $REDOA_OUT/oa-103-pair/target_patents

For each patent directory (e.g., D452691/...), this script:
  * finds nested TIF/TIFF images and converts them to PNG
  * copies XML files as-is
  * preserves a simple structure: <target_root>/<patent_id>/...
  * prints any other file types encountered
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths

INPUT_ROOT = paths.WORK_DIR / "uspto_bulk_data" / "extracted_patents"
OUTPUT_ROOT = paths.OUTPUT_DIR / "oa-103-pair" / "target_patents"


def _iter_patent_dirs(root: Path) -> Iterable[Path]:
    for child in sorted(root.iterdir()):
        if child.is_dir():
            yield child


def _convert_tif_to_png(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img.convert("RGB").save(dst, format="PNG")


def _copy_xml(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def process_patent_dir(patent_dir: Path) -> None:
    patent_id = patent_dir.name
    for path in patent_dir.rglob("*"):
        if not path.is_file():
            continue

        rel = path.relative_to(patent_dir)
        out_dir = OUTPUT_ROOT / patent_id / rel.parent

        suffix = path.suffix.lower()
        if suffix in {".tif", ".tiff"}:
            out_path = out_dir / (path.stem + ".png")
            print(f"[TIF->PNG] {path} -> {out_path}")
            _convert_tif_to_png(path, out_path)
        elif suffix == ".xml":
            out_path = out_dir / path.name
            print(f"[COPY XML] {path} -> {out_path}")
            _copy_xml(path, out_path)
        else:
            print(f"[UNKNOWN] {path} (suffix={suffix})")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for patent_dir in _iter_patent_dirs(INPUT_ROOT):
        print(f"\n=== Processing {patent_dir.name} ===")
        process_patent_dir(patent_dir)


if __name__ == "__main__":
    main()
