# %%
import json
import re
from pathlib import Path
from typing import Any, Dict, List
import glob


# TODO: set the LLM result path and save path
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = Path(f"{ROOT_DIR}/llm/results/citation_103")
DEFAULT_OUTPUT_PATH = Path(
    f"{ROOT_DIR}/llm/results/citation_103/citation_103_design_pairs.json"
)

# %%
DESIGN_PATTERN = re.compile(r"D[-,\s]*\d[\d,\s]*", re.IGNORECASE)
SIX_DIGIT_PATTERN = re.compile(r"\b\d{6}\b")


def load_llm_result(json_path: Path) -> Dict[str, Any]:
    if not json_path.exists():
        raise FileNotFoundError(f"input file not found: {json_path}")
    with open(json_path, "r") as f:
        return json.load(f)


def filter_design_ref(raw_refs: list[dict]) -> List[str]:
    filtered_ref = []
    for ref in raw_refs:
        if ref.get("type") == "US_DESIGN":
            design_id = extract_design_number(ref.get("id"))
            if design_id:
                filtered_ref.append(design_id)
    filtered_ref = list(set(filtered_ref))
    return filtered_ref


def extract_design_number(raw_value: Any) -> str | None:
    if not raw_value:
        return None

    text = str(raw_value)
    text = text.replace("’", "'")

    direct_match = DESIGN_PATTERN.search(text)
    if direct_match:
        token = direct_match.group(0).upper()
        token = token.replace(" ", "").replace(",", "")
        digits = re.sub(r"[^0-9]", "", token[1:])
        return f"D{digits}" if digits else None

    digits_match = SIX_DIGIT_PATTERN.search(text)
    if digits_match:
        return f"D{digits_match.group(0)}"

    digits_only = re.sub(r"[^0-9]", "", text)
    if len(digits_only) == 6:
        return f"D{digits_only}"

    return None


def save_filtered_design_refs(data: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as output_file:
        json.dump(data, output_file, ensure_ascii=False, indent=2)


# %%
def main(model_name: str = "qwen") -> None:
    result_files = glob.glob(f"{DEFAULT_INPUT_DIR}/*_103_by_{model_name}.json")
    design_pairs = {}

    skip = []
    for result_file in result_files:
        app_num = result_file.split("/")[-1].split("_", 1)[0]
        result_dict = load_llm_result(Path(result_file))
        if not isinstance(result_dict, dict):
            skip.append((app_num, result_dict))
            continue
        primary_refs = result_dict.get("reference_id", {}).get("primary", [])
        secondary_refs = result_dict.get("reference_id", {}).get("secondary", [])

        primary_design_refs = filter_design_ref(primary_refs)
        secondary_design_refs = filter_design_ref(secondary_refs)
        if primary_design_refs or secondary_design_refs:
            design_pairs[app_num] = {
                "primary": primary_design_refs,
                "secondary": secondary_design_refs,
            }

    save_filtered_design_refs(design_pairs, DEFAULT_OUTPUT_PATH)
    return skip

    # design_refs_by_app = collect_design_references(results)


if __name__ == "__main__":
    skip = main()

# %%
