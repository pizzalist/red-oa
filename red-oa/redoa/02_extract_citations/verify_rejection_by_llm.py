import json
import os
from typing import List


def _read_json(json_path: str) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def _extract_bodytext(json_path: str) -> List[str]:
    json_data = _read_json(json_path)
    body_texts = []
    # Extract response.docs
    for docs in json_data.get("response", {}).get("docs", []):
        body_text_list = docs.get("bodyText") or []
        if body_text_list:
            body_text = body_text_list[0]
            if body_text:
                body_texts.append(body_text)
    return body_texts

def main():
    # Iterate over all JSON files in "./odp/oa_text" and extract rejection body text
    oa_text_dir_path = "./odp/oa_text"
    filtered_appnum_path = "./odp/filtered_appnum.json"
    filtered_appnum_data = _read_json(filtered_appnum_path)
    has_rej103_appnums = set(filtered_appnum_data.get("hasRej103", []))
    
    for filename in os.listdir(oa_text_dir_path):
        if filename.endswith(".json"):
            file_path = os.path.join(oa_text_dir_path, filename)
            application_number = filename.split("_", 1)[0]
            
            # Keep only applications with a 103 rejection
            if application_number not in has_rej103_appnums:
                continue
            
            # Notice: one oa_text may contain multiple rejection body texts (multiple documents), so a list is returned
            _extract_bodytext(file_path)

            # TODO: LLM verification
    return None

if __name__ == "__main__":
    main()