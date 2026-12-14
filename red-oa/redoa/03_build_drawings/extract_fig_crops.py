# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2

# Paths -----------------------------------------------------------------------

IMAGES_DIR = paths.DRW_IMAGES_DIR   
ANNOTATION_PATH = paths.SEGMENTATION_XML
OUTPUT_DIR = paths.DRW_CROPS_DIR

# App numbers that should be excluded from processing.
SKIP_APP_NUMS = {
    "29443838",
    "29505762",
    "29509271",
    "29659388",
    "29689730",
    "29705001",
    "29783755",
    "35516642",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not IMAGES_DIR.exists():
    raise FileNotFoundError(f"Image directory not found: {IMAGES_DIR}")
if not ANNOTATION_PATH.exists():
    raise FileNotFoundError(f"Annotation file not found: {ANNOTATION_PATH}")

def _clip_coord(value: float, limit: int, *, ceil: bool = False) -> int:
    """Clamp coordinate to image boundaries (exclusive when ceil=True)."""

    if ceil:
        return max(0, min(int(round(value)), limit))
    return max(0, min(int(round(value)), limit - 1))


def _parse_box(box_node: ET.Element, width: int, height: int) -> tuple[int, int, int, int]:
    xtl = float(box_node.attrib["xtl"])
    ytl = float(box_node.attrib["ytl"])
    xbr = float(box_node.attrib["xbr"])
    ybr = float(box_node.attrib["ybr"])

    x1 = _clip_coord(xtl, width)
    y1 = _clip_coord(ytl, height)
    x2 = _clip_coord(xbr, width, ceil=True)
    y2 = _clip_coord(ybr, height, ceil=True)

    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)

    return x1, y1, x2, y2


def extract_crops() -> None:
    tree = ET.parse(ANNOTATION_PATH)
    root = tree.getroot()

    total_images = 0
    total_figs = 0

    for image_node in root.findall("image"):
        file_name = image_node.attrib.get("name")
        if not file_name:
            continue

        stem = Path(file_name).stem
        app_num = stem.split("_", 1)[0]
        if app_num in SKIP_APP_NUMS:
            continue

        image_path = IMAGES_DIR / file_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"⚠️  Failed to read image: {image_path}")
            continue

        total_images += 1
        height, width = image.shape[:2]
        canvas = image.copy()
        fig_boxes: list[tuple[str, tuple[int, int, int, int]]] = []

        for idx, box_node in enumerate(image_node.findall("box"), start=1):
            label = box_node.attrib.get("label", "").lower()
            x1, y1, x2, y2 = _parse_box(box_node, width, height)

            if label == "text":
                canvas[y1:y2, x1:x2] = 255
            elif label == "fig":
                attr = box_node.find("attribute[@name='fig_id']")
                fig_id = (attr.text or "").strip() if attr is not None and attr.text else ""
                fig_id = fig_id.replace(" ", "_")
                if not fig_id:
                    fig_id = f"fig_{idx:02d}"
                fig_boxes.append((fig_id, (x1, y1, x2, y2)))

        if not fig_boxes:
            continue

        app_output_dir = OUTPUT_DIR / app_num
        app_output_dir.mkdir(parents=True, exist_ok=True)

        for fig_id, (x1, y1, x2, y2) in fig_boxes:
            crop = canvas[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            output_path = app_output_dir / f"{fig_id}.png"
            cv2.imwrite(str(output_path), crop)
            total_figs += 1

    print(f"Processed {total_images} images → saved {total_figs} figure crops")


def main() -> None:
    extract_crops()


if __name__ == "__main__":
    main()
