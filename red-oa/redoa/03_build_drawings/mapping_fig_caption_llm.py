#!/usr/bin/env python3
"""Extract figure captions using LLM from XML or OCR results."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from typing import Dict, Optional, Tuple
from tqdm import tqdm
import tiktoken
from dotenv import load_dotenv
import tarfile

import os

from langchain_openai import ChatOpenAI

# Load environment variables from .env file
load_dotenv()

# GPT-4.1 pricing (per 1M tokens)
# Input: $2.00, Output: $8.00
PRICING = {
    "gpt-4.1": {
        "input": 2.00 / 1_000_000,   # per token
        "output": 8.00 / 1_000_000,  # per token
    }
}

CROPS_DIR = paths.DRW_CROPS_DIR
DRW_DIR = paths.DRW_DIR
OCR_DIR = paths.OCR_DIR
OUTPUT_JSON = paths.FIG_CAPTIONS_JSON


PROMPT_TEMPLATE = """Below is the specification content from a design patent application. 
Please extract all figure descriptions and their corresponding figure numbers.

- Format your response as a JSON object where keys are figure numbers (e.g., "1", "2", "1A", "1.1") and values are the full description text.
- If there is only one figure and no figure number is specified, use "1" as the key.


Specification content:
{spec_content}

Return only the JSON object, no other text."""


def get_llm(model_name: str, **kwargs):
    return ChatOpenAI(
        openai_api_key=os.environ.get("OPENAI_API_KEY", None),
        model=model_name,
        **kwargs,
    )


def find_spec_xml(app_num: str) -> Optional[Path]:
    app_dir = DRW_DIR / app_num
    
    if not app_dir.exists():
        return None
    
    for datetime_dir in app_dir.iterdir():
        if datetime_dir.is_dir():
            spec_xml = datetime_dir / "SPEC_v1.xml"
            if spec_xml.exists():
                return spec_xml
    
    return None


def read_xml_content(xml_path: Path) -> Optional[str]:
    try:
        # Try to open as tar file first
        try:
            with tarfile.open(xml_path, 'r') as tar:
                members = tar.getmembers()
                if members:
                    xml_file = tar.extractfile(members[0])
                    if xml_file:
                        xml_content = xml_file.read()
                        xml_string = xml_content.decode("utf-8", errors="replace")
                    else:
                        return None
                else:
                    return None
        except (tarfile.TarError, OSError):
            # Not a tar file, read as normal file
            with open(xml_path, "rb") as f:
                xml_content = f.read()
            xml_string = xml_content.decode("utf-8", errors="replace")
        
        # Parse XML from string
        root = ET.fromstring(xml_string)
        
        # Extract all text from the XML
        text_content = []
        for elem in root.iter():
            if elem.text and elem.text.strip():
                text_content.append(elem.text.strip())
            if elem.tail and elem.tail.strip():
                text_content.append(elem.tail.strip())
        
        return '\n'.join(text_content)
    except Exception as e:
        print(f"  Error reading XML {xml_path}: {e}")
        return None


def read_ocr_content(app_num: str) -> Optional[str]:
    ocr_file = OCR_DIR / f"{app_num}_ocr.txt"
    
    if not ocr_file.exists():
        return None
    
    try:
        with open(ocr_file, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"  Error reading OCR file {ocr_file}: {e}")
        return None


def count_tokens(text: str, model: str = "gpt-4.1") -> int:
    """Count the number of tokens in a text string."""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except Exception:
        # Fallback: rough estimate (1 token ≈ 4 chars)
        return len(text) // 4


def extract_captions_with_llm(spec_content: str, llm, model_name: str = "gpt-4.1") -> Tuple[Dict[str, str], int, int]:
    """Use LLM to extract figure captions and return tokens used."""
    try:
        prompt = PROMPT_TEMPLATE.format(spec_content=spec_content)
        
        # Count input tokens
        input_tokens = count_tokens(prompt, model_name)
        
        response = llm.invoke(prompt)
        result_text = response.content.strip()
        
        # Count output tokens
        output_tokens = count_tokens(result_text, model_name)
        
        if result_text.startswith('```'):
            lines = result_text.split('\n')
            result_text = '\n'.join(lines[1:-1]) if len(lines) > 2 else result_text
        
        # Parse JSON response
        captions = json.loads(result_text)
        return captions, input_tokens, output_tokens
    
    except json.JSONDecodeError as e:
        print(f"  Error parsing LLM response as JSON: {e}")
        print(f"  Response: {result_text[:200]}")
        return {}, 0, 0
    except Exception as e:
        print(f"  Error in LLM processing: {e}")
        return {}, 0, 0


def process_all_crops() -> Dict[str, Dict[str, str]]:
    model_name = "gpt-4.1"
    llm = get_llm(model_name, temperature=0)
    
    # Load existing results if available (cache)
    if OUTPUT_JSON.exists():
        with open(OUTPUT_JSON, 'r', encoding='utf-8') as f:
            all_results = json.load(f)
        print(f"📂 Loaded {len(all_results)} cached results from {OUTPUT_JSON}")
    else:
        all_results = {}
    
    processed = 0
    skipped = 0
    cached = 0
    
    # Token usage tracking
    total_input_tokens = 0
    total_output_tokens = 0
    
    # Get all application numbers from CROPS_DIR
    app_dirs = sorted([d for d in CROPS_DIR.iterdir() if d.is_dir()])
    
    print(f"Processing {len(app_dirs)} application numbers...")
    print("="*60)
    
    for app_dir in tqdm(app_dirs, desc="Processing applications"):
        app_num = app_dir.name
        
        # Check if already processed (cache hit)
        if app_num in all_results:
            cached += 1
            continue
        
        spec_content = None
        source_type = None
        
        xml_path = find_spec_xml(app_num)
        if xml_path:
            spec_content = read_xml_content(xml_path)
            if spec_content:
                source_type = "XML"
        
        if not spec_content:
            spec_content = read_ocr_content(app_num)
            if spec_content:
                source_type = "OCR"
        
        if not spec_content:
            skipped += 1
            continue
        
        captions, input_tokens, output_tokens = extract_captions_with_llm(spec_content, llm, model_name)
        
        # Accumulate token usage
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        
        if captions:
            all_results[app_num] = {
                "source": source_type,
                "captions": captions
            }
            processed += 1
            
            # Save incrementally after each successful processing
            with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
        else:
            skipped += 1
    
    # Calculate costs
    input_cost = total_input_tokens * PRICING[model_name]["input"]
    output_cost = total_output_tokens * PRICING[model_name]["output"]
    total_cost = input_cost + output_cost
    
    print("\n" + "="*60)
    print(f"✓ Processed: {processed} applications (new)")
    print(f"Cached: {cached} applications (skipped)")
    print(f"Skipped: {skipped} applications (no content)")
    print("\nCost Summary (current run only):")
    print(f"   Input tokens:  {total_input_tokens:,} (${input_cost:.4f})")
    print(f"   Output tokens: {total_output_tokens:,} (${output_cost:.4f})")
    print(f"   Total cost:    ${total_cost:.4f}")
    
    return all_results


def main():
    results = process_all_crops()
    
    # Save to JSON
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"📄 Output saved to: {OUTPUT_JSON}")
    print("="*60)


if __name__ == "__main__":
    main()

