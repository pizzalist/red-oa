#!/usr/bin/env python3
"""
USPTO Design Patent Bulk Data Downloader
- Extract unique application numbers from the CSV
- Extract primary/secondary design patent numbers from the JSON
- Download bulk data by patent grant date
- Extract only the required design patents after untarring
"""

import os
import json
import pandas as pd
import requests
import tarfile
import shutil
import re
import zipfile
from pathlib import Path
from dotenv import load_dotenv
from collections import defaultdict

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths

# Load environment variables
load_dotenv()
API_KEY = os.getenv('odp_api_key')

if not API_KEY:
    raise ValueError("API key not found. Please set 'odp_api_key' in .env file")

# Paths
BASE_DIR = paths.WORK_DIR / "bulk_data"
CSV_PATH = BASE_DIR / "mapped_fig_captions.csv"
JSON_PATH = BASE_DIR / "citation_103_design_pairs.json"
DOWNLOAD_DIR = BASE_DIR / "downloads"
EXTRACT_DIR = BASE_DIR / "extracted_patents"

# Create directories
DOWNLOAD_DIR.mkdir(exist_ok=True)
EXTRACT_DIR.mkdir(exist_ok=True)

# API endpoints
BASE_URL = "https://api.uspto.gov/api/v1/datasets/products"
PRODUCT_ID = "ptgrdt"  # Patent Grant Full Text Data with Embedded TIFF Images (XML)
ODP_APPLICATION_BASE = "https://api.uspto.gov/api/v1/patent/applications"

# Simple in-memory caches to avoid duplicate API calls
ISSUE_DATE_CACHE: dict[tuple[str | None, str], str | None] = {}
APPLICATION_CACHE: dict[str, dict | None] = {}


def normalize_patent_number(patent_number: str | None) -> str:
    """Normalize to D + digits format (e.g. USD1102089S1 -> D1102089)"""
    if not patent_number:
        return ""

    digits_match = re.search(r"(\d+)", patent_number.upper())
    if not digits_match:
        return ""

    digits = digits_match.group(1).lstrip('0')
    if not digits:
        return ""
    return f"D{digits}"


def fetch_application_wrapper(application_number: str) -> dict | None:
    if application_number in APPLICATION_CACHE:
        return APPLICATION_CACHE[application_number]

    url = f"{ODP_APPLICATION_BASE}/{application_number}"
    headers = {'X-API-KEY': API_KEY}

    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
    except Exception as err:
        print(f"  Error fetching wrapper for app {application_number}: {err}")
        APPLICATION_CACHE[application_number] = None
        return None

    data = response.json()
    wrapper_bag = data.get("patentFileWrapperDataBag", [])
    wrapper = wrapper_bag[0] if wrapper_bag else None
    APPLICATION_CACHE[application_number] = wrapper
    return wrapper


def load_unique_app_numbers():
    """Extract unique application numbers from the CSV"""
    print("Loading unique application numbers from CSV...")
    df = pd.read_csv(CSV_PATH)
    unique_apps = df['app_num'].unique()
    print(f"Found {len(unique_apps)} unique application numbers")
    return unique_apps


def load_citation_pairs():
    """Load the JSON file"""
    print("Loading citation pairs from JSON...")
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} citation records")
    return data


def extract_design_patents(app_numbers, citation_data):
    """Extract and map all design patent numbers cited for the given application numbers"""
    print("\nExtracting design patent numbers...")
    design_patents = set()
    patent_to_application: dict[str, str] = {}
    
    for app_num in app_numbers:
        app_num_str = str(app_num)
        if app_num_str in citation_data:
            record = citation_data[app_num_str]
            
            # Add primary patents
            if 'primary' in record and record['primary']:
                for patent in record['primary']:
                    if patent and patent.startswith('D'):
                        design_patents.add(patent)
                        patent_to_application.setdefault(patent, app_num_str)
            
            # Add secondary patents
            if 'secondary' in record and record['secondary']:
                for patent in record['secondary']:
                    if patent and patent.startswith('D'):
                        design_patents.add(patent)
                        patent_to_application.setdefault(patent, app_num_str)
    
    print(f"Found {len(design_patents)} unique design patents")
    return sorted(list(design_patents)), patent_to_application


def extract_issue_date_from_wrapper(wrapper: dict, target_patent: str) -> tuple[str | None, str | None]:
    metadata = wrapper.get("applicationMetaData", {}) or {}
    grant_date = metadata.get("grantDate")
    resolved_patent = normalize_patent_number(metadata.get("patentNumber"))

    if not grant_date:
        for event in wrapper.get("eventDataBag", []):
            if event.get("eventCode") == "PGM/" and event.get("eventDate"):
                grant_date = event["eventDate"]
                break

    if grant_date:
        if not resolved_patent or resolved_patent == target_patent:
            return grant_date, resolved_patent or target_patent

    return None, resolved_patent


def get_patent_issue_date(
    patent_number: str,
    application_number: str | None,
    _visited: set[str] | None = None
) -> str | None:
    """
    Look up the grant date via the USPTO Patent File Wrapper Application Data API
    - application_number is required (ODP is application-based)
    - if grantDate is missing, use the PGM/ event date from eventDataBag
    - follow child applications in childContinuityBag (e.g. divisions)
    """
    normalized_patent = normalize_patent_number(patent_number)
    cache_key = (application_number, normalized_patent)

    if cache_key in ISSUE_DATE_CACHE:
        return ISSUE_DATE_CACHE[cache_key]

    if not application_number:
        print(f"  No application number for {patent_number}")
        ISSUE_DATE_CACHE[cache_key] = None
        return None

    if _visited is None:
        _visited = set()
    if application_number in _visited:
        ISSUE_DATE_CACHE[cache_key] = None
        return None
    _visited.add(application_number)

    wrapper = fetch_application_wrapper(application_number)
    if not wrapper:
        ISSUE_DATE_CACHE[cache_key] = None
        return None

    grant_date, resolved_patent = extract_issue_date_from_wrapper(wrapper, normalized_patent)
    if grant_date:
        ISSUE_DATE_CACHE[cache_key] = grant_date
        print(f"  {patent_number} ({application_number}) -> patent {resolved_patent}, date={grant_date}")
        return grant_date

    for child in wrapper.get("childContinuityBag", []) or []:
        child_patent = normalize_patent_number(child.get("childPatentNumber"))
        child_app = child.get("childApplicationNumberText")
        if child_patent == normalized_patent and child_app:
            print(f"  {patent_number} mapped to child application {child_app}")
            grant_date = get_patent_issue_date(patent_number, child_app, _visited)
            ISSUE_DATE_CACHE[cache_key] = grant_date
            return grant_date

    ISSUE_DATE_CACHE[cache_key] = None
    print(f"  No issue date found for {patent_number} (app {application_number})")
    return None


def group_patents_by_date(target_patents, patent_to_application):
    """
    Group patents by grant date
    """
    print("\nFetching patent issue dates...")
    date_to_patents = defaultdict(list)
    missing_dates = []
    
    for i, patent in enumerate(target_patents, 1):
        app_number = patent_to_application.get(patent)
        print(f"[{i}/{len(target_patents)}] Checking {patent} (app={app_number})...")
        issue_date = get_patent_issue_date(patent, app_number)
        
        if issue_date:
            date_to_patents[issue_date].append(patent)
        else:
            missing_dates.append(patent)
        
        # Avoid API rate limiting
        if i % 10 == 0:
            import time
            time.sleep(1)
    
    print(f"\nGrouped {len(target_patents) - len(missing_dates)} patents by {len(date_to_patents)} dates")
    if missing_dates:
        print(f"Could not find issue dates for {len(missing_dates)} patents")
    
    return dict(date_to_patents), missing_dates


def get_file_list_by_date(from_date, to_date):
    """Fetch the file list for a given date range"""
    url = f"{BASE_URL}/{PRODUCT_ID}"
    params = {
        'fileDataFromDate': from_date,
        'fileDataToDate': to_date,
        'includeFiles': 'true'
    }
    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'x-api-key': API_KEY
    }
    
    try:
        response = requests.get(url, params=params, headers=headers)
        response.raise_for_status()
        
        data = response.json()
        if data.get('bulkDataProductBag'):
            file_bag = data['bulkDataProductBag'][0].get('productFileBag', {})
            return file_bag.get('fileDataBag', [])
    except Exception as e:
        print(f"Error fetching file list for {from_date} to {to_date}: {e}")
    
    return []


def download_file(file_info, output_dir):
    """Download a file"""
    filename = file_info['fileName']
    download_url = file_info['fileDownloadURI']
    file_size = file_info.get('fileSize', 0)
    
    output_path = output_dir / filename
    
    if output_path.exists():
        print(f"File already exists: {filename}")
        return output_path
    
    print(f"Downloading: {filename} ({file_size / (1024**3):.2f} GB)")
    
    headers = {'x-api-key': API_KEY}
    
    try:
        response = requests.get(download_url, headers=headers, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        downloaded = 0
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rProgress: {progress:.1f}%", end='', flush=True)
        
        print(f"\nCompleted: {filename}")
        return output_path
    except Exception as e:
        print(f"\nError downloading {filename}: {e}")
        if output_path.exists():
            output_path.unlink()
        return None


def extract_archive_file(archive_path: Path, extract_to: Path) -> Path | None:
    """Extract a ZIP- or TAR-based archive"""
    print(f"\nExtracting {archive_path.name}...")
    extract_to.mkdir(parents=True, exist_ok=True)
    suffix_chain = ''.join(archive_path.suffixes).lower()

    try:
        if archive_path.suffix.lower() == '.zip' or suffix_chain.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as zf:
                zf.extractall(extract_to)
        else:
            with tarfile.open(archive_path, 'r:*') as tar:
                tar.extractall(path=extract_to)
        print(f"Extracted to {extract_to}")
        return extract_to
    except (tarfile.TarError, zipfile.BadZipFile, OSError) as e:
        print(f"Error extracting {archive_path}: {e}")
        return None


def find_and_extract_design_patents(extract_dir, target_patents, final_dir):
    """
    Extract only the design patents in target_patents from the extracted directory;
    everything else is discarded
    """
    print(f"\nSearching for target patents in {extract_dir}...")
    
    # Find the DESIGN directory
    design_dir = None
    for root, dirs, files in os.walk(extract_dir):
        if 'DESIGN' in dirs:
            design_dir = Path(root) / 'DESIGN'
            break
    
    if not design_dir or not design_dir.exists():
        print("DESIGN directory not found")
        return []
    
    print(f"Found DESIGN directory: {design_dir}")
    
    # Convert target_patents to a set for fast lookup
    target_set = {
        normalize_patent_number(patent)
        for patent in target_patents
        if normalize_patent_number(patent)
    }
    found_patents = []
    
    # Check all ZIP files inside the DESIGN directory
    zip_files = list(design_dir.glob("*.ZIP"))
    print(f"Found {len(zip_files)} ZIP files in DESIGN directory")
    
    for zip_file in zip_files:
        # Extract the patent number from the filename (e.g. USD1102089-20251118.ZIP -> D1102089)
        raw_patent_id = zip_file.stem.split('-')[0]
        patent_num = normalize_patent_number(raw_patent_id)
        if not patent_num:
            continue

        if patent_num in target_set:
            print(f"Found target patent: {patent_num}")
            
            # Extract the ZIP file
            patent_extract_dir = design_dir / zip_file.stem
            if not patent_extract_dir.exists():
                import zipfile
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(patent_extract_dir)
            
            # Copy to the final directory
            final_patent_dir = final_dir / patent_num
            if final_patent_dir.exists():
                shutil.rmtree(final_patent_dir)
            shutil.copytree(patent_extract_dir, final_patent_dir)
            
            found_patents.append(patent_num)
            print(f"Extracted {patent_num} to {final_patent_dir}")
    
    print(f"\nExtracted {len(found_patents)} target patents")
    return found_patents


def cleanup_temp_files(extract_dir, tar_file):
    """Clean up temporary files (continue even on failure)"""
    print("\nCleaning up temporary files...")

    def _safe_remove_dir(path: Path | None) -> None:
        if not path:
            return
        try:
            if path.exists():
                shutil.rmtree(path)
                print(f"Removed {path}")
        except Exception as exc:  # pragma: no cover - best effort cleanup
            print(f"Warning: could not remove {path}: {exc}")

    def _safe_remove_file(path: Path | None) -> None:
        if not path:
            return
        try:
            if path.exists():
                path.unlink()
                print(f"Removed {path}")
        except Exception as exc:  # pragma: no cover - best effort cleanup
            print(f"Warning: could not remove {path}: {exc}")

    _safe_remove_dir(extract_dir)
    _safe_remove_file(tar_file)


def main():
    print("=" * 80)
    print("USPTO Design Patent Bulk Data Downloader")
    print("=" * 80)
    
    # 1. Extract unique application numbers from the CSV
    app_numbers = load_unique_app_numbers()
    
    # 2. Load citation pairs from the JSON
    citation_data = load_citation_pairs()
    
    # 3. Extract design patent numbers
    target_patents, patent_to_application = extract_design_patents(app_numbers, citation_data)
    
    print(f"\nTarget patents to download: {len(target_patents)}")
    print(f"First 10: {target_patents[:10]}")
    
    # Test: first 5 only (remove this line for a full run)
    # target_patents = target_patents[:5]
    
    # 4. Group patents by grant date
    date_to_patents, missing_dates = group_patents_by_date(target_patents, patent_to_application)
    
    # 5. Download and extract data per date
    all_found_patents = []
    
    for issue_date, patents_on_date in sorted(date_to_patents.items()):
        print(f"\n{'=' * 80}")
        print(f"Processing Issue Date: {issue_date}")
        print(f"Target Patents ({len(patents_on_date)}): {patents_on_date[:5]}{'...' if len(patents_on_date) > 5 else ''}")
        print(f"{'=' * 80}")
        
        # Fetch the file list for this date
        files = get_file_list_by_date(issue_date, issue_date)
        
        if not files:
            print(f"No files found for {issue_date}")
            continue
        
        print(f"Found {len(files)} file(s) for {issue_date}")
        
        # Download all files
        for file_info in files:
            # Download
            tar_path = download_file(file_info, DOWNLOAD_DIR)
            
            if not tar_path:
                continue
            
            # Extract the archive
            temp_extract_dir = DOWNLOAD_DIR / f"temp_{tar_path.stem}"
            extract_path = extract_archive_file(tar_path, temp_extract_dir)
            
            if not extract_path:
                continue
            
            # Extract target patents (only those granted on this date)
            found = find_and_extract_design_patents(
                extract_path, 
                patents_on_date,  # look only for patents granted on this date
                EXTRACT_DIR
            )
            all_found_patents.extend(found)
            
            # Clean up temporary files
            cleanup_temp_files(temp_extract_dir, tar_path)
    
    print(f"\n{'=' * 80}")
    print("Download Complete!")
    print(f"{'=' * 80}")
    print(f"Total target patents: {len(target_patents)}")
    print(f"Found and extracted: {len(set(all_found_patents))}")
    print(f"Output directory: {EXTRACT_DIR}")
    
    # Patents that were not found
    missing = set(target_patents) - set(all_found_patents)
    if missing:
        print(f"\nMissing patents ({len(missing)}):")
        for patent in sorted(list(missing))[:20]:
            print(f"  - {patent}")
    
    # Patents whose grant date could not be found
    if missing_dates:
        print(f"\nPatents with unknown issue dates ({len(missing_dates)}):")
        for patent in missing_dates[:20]:
            print(f"  - {patent}")


if __name__ == "__main__":
    main()