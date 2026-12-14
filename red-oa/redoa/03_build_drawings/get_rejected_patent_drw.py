# Extract figure images and application info for patents
# key: rejected patent application number -> when fetching, use the submissionDate of the references
# reference: patent ids of similar patents
# %% 
import os
import subprocess
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import json
from datetime import datetime

load_dotenv()
API_KEY = os.getenv("odp_api_key")

def fetch_document(application_number: str) -> Dict[str, Any]:
    command = f'curl -X GET "https://api.uspto.gov/api/v1/patent/applications/{application_number}/documents" -H "accept: application/json" -H "X-API-KEY: {API_KEY}"'
    result = os.popen(command).read()
    return result

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DRW_ROOT = os.path.join(SCRIPT_DIR, "DRW")

# Load citation_103_design_pairs.json (list of applications to process)
with open(
    os.path.join(
        PROJECT_ROOT,
        "llm",
        "results",
        "citation_103",
        "citation_103_design_pairs.json",
    ),
    "r",
    encoding="utf-8",
) as f:
    citation_pairs = json.load(f)

# Map the createDateTime of hasRej103 entries to submissionDate
with open(
    os.path.join(PROJECT_ROOT, "dataset", "odp", "filtered_ctnf_by_rejcode.json"),
    "r",
    encoding="utf-8",
) as f:
    filtered_ctnf = json.load(f)

rej103_entries = filtered_ctnf.get("hasRej103", {})

# Build a list keeping only submissionDate so it works with the existing logic
filtered_refs: Dict[str, List[Dict[str, str]]] = {}

for app_num in citation_pairs.keys():
    entry = rej103_entries.get(app_num)
    if not entry:
        print(f"Warning: {app_num} not found in hasRej103. Skipping.")
        continue

    submission_date = entry.get("submissionDate")
    if not submission_date:
        print(f"Warning: {app_num} has no submissionDate. Skipping.")
        continue

    filtered_refs[app_num] = [{"submissionDate": submission_date}]

FMT_WITH_MICRO = "%Y-%m-%dT%H:%M:%S.%f%z"
FMT_NO_MICRO = "%Y-%m-%dT%H:%M:%S%z"


def parse_official_date(date_str: str) -> Optional[datetime]:
    """Parse USPTO officialDate strings with or without fractional seconds."""
    for fmt in (FMT_WITH_MICRO, FMT_NO_MICRO):
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None


def download_with_api_key(download_url: str, destination: str) -> bool:
    """Download a file via curl using the configured API key."""
    try:
        subprocess.run(
            [
                "curl",
                "-s",
                "-H",
                f"X-API-KEY:{API_KEY}",
                "-L",
                "-o",
                destination,
                download_url,
            ],
            check=True,
        )
        return True
    except subprocess.CalledProcessError as exc:
        print(f"    ✗ Failed to download from {download_url}: {exc}")
        if os.path.exists(destination):
            try:
                os.remove(destination)
            except OSError:
                pass
        return False

def process_application(app_num: str, citations: List[Dict]) -> Dict[str, Any]:
    """Download DRW documents for a single application"""
    app_dir = os.path.join(DRW_ROOT, app_num)
    if os.path.isdir(app_dir):
        print(f"\n{'='*60}")
        print(f"Processing Application: {app_num}")
        print(f"{'='*60}")
        print("  Existing DRW directory detected. Skipping download.")
        return None

    print(f"\n{'='*60}")
    print(f"Processing Application: {app_num}")
    print(f"{'='*60}")
    
    # Skip if there are no citations
    if not citations:
        print("  No citations found. Skipping.")
        return None
    
    # Fetch document info
    result = fetch_document(app_num)
    json_result = json.loads(result)
    document_bag = json_result.get("documentBag", [])

    def collect_drw_docs(target_date: datetime, code: str) -> List:
        collected = []
        for doc in document_bag:
            if doc.get("documentCode") != code:
                continue
            date_str = doc.get("officialDate")
            if not date_str:
                continue
            doc_date = parse_official_date(date_str)
            if not doc_date:
                continue
            doc_date = doc_date.replace(tzinfo=None)
            if doc_date > target_date:
                continue

            page_count = 0
            for option in doc.get("downloadOptionBag", []):
                if option.get("mimeTypeIdentifier") == "PDF":
                    page_count = option.get("pageTotalQuantity", 0)
                    break

            collected.append((doc_date, page_count, doc))
        return collected
    
    # Process based on each citation's submissionDate
    all_results = []
    
    for citation_idx, citation in enumerate(citations):
        submission_date_str = citation.get("submissionDate")
        if not submission_date_str:
            print(f"  Citation {citation_idx+1}: No submissionDate. Skipping.")
            continue
        
        try:
            target = datetime.strptime(submission_date_str, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            print(f"  Citation {citation_idx+1}: Invalid date format. Skipping.")
            continue
        
        print(f"\n  Citation {citation_idx+1}: Target date = {submission_date_str}")
        
        # Sort DRW documents by date and page count
        drw_docs = collect_drw_docs(target, "DRW")
        drw_code_used = "DRW"

        if not drw_docs:
            drw_docs = collect_drw_docs(target, "DRW.NONBW")
            drw_code_used = "DRW.NONBW"
        
        # Sort by date; within the same date, sort by page count descending
        drw_docs.sort(key=lambda x: (x[0], -x[1]))
        
        if not drw_docs:
            available_codes = sorted({doc.get("documentCode", "") for doc in document_bag})
            print("    No DRW or DRW.NONBW documents found before target date.")
            print(f"    Available document codes: {available_codes}")
            continue
        
        # Select all DRW versions (pick the one with the most pages per date)
        # Group by date
        drw_by_date = {}
        for doc_date, page_count, doc in drw_docs:
            if doc_date not in drw_by_date:
                drw_by_date[doc_date] = []
            drw_by_date[doc_date].append((page_count, doc))
        
        # For each date, pick the DRW with the most pages (oldest to newest)
        sorted_dates = sorted(drw_by_date.keys())
        selected_drws = []  # list of (date, doc) tuples
        
        for doc_date in sorted_dates:
            docs_at_date = drw_by_date[doc_date]
            # Pick the document with the most pages
            best_doc = max(docs_at_date, key=lambda x: x[0])[1]
            selected_drws.append((doc_date, best_doc))
        
        print(f"    Found {len(selected_drws)} {drw_code_used} versions")
        
        # Collect A..., REM, SPEC documents for each DRW date
        drw_related_docs = {}  # {date: {"amendments": [], "rem_xmls": [], "specs": []}}
        selected_dates = [d for d, _ in selected_drws]
        
        for doc in document_bag:
            doc_code = doc.get("documentCode", "")
            date_str = doc.get("officialDate")
            if not date_str:
                continue
            doc_date = parse_official_date(date_str)
            if not doc_date:
                continue
            doc_date = doc_date.replace(tzinfo=None)
            
            # Collect only documents matching a DRW date
            if doc_date in selected_dates:
                if doc_date not in drw_related_docs:
                    drw_related_docs[doc_date] = {"amendments": [], "rem_xmls": [], "specs": []}
                
                # Check for A... documents
                if doc_code == "A...":
                    drw_related_docs[doc_date]["amendments"].append(doc)
                
                # Check for REM documents (prefer XML, fall back to PDF)
                if doc_code == "REM":
                    has_xml = False
                    for option in doc.get("downloadOptionBag", []):
                        if option.get("mimeTypeIdentifier") == "XML":
                            drw_related_docs[doc_date]["rem_xmls"].append(doc)
                            has_xml = True
                            break
                    # If no XML, check for PDF
                    if not has_xml:
                        for option in doc.get("downloadOptionBag", []):
                            if option.get("mimeTypeIdentifier") == "PDF":
                                drw_related_docs[doc_date]["rem_xmls"].append(doc)
                                break
                
                # Check for SPEC documents (prefer XML, fall back to PDF)
                if doc_code == "SPEC":
                    has_xml = False
                    for option in doc.get("downloadOptionBag", []):
                        if option.get("mimeTypeIdentifier") == "XML":
                            drw_related_docs[doc_date]["specs"].append(doc)
                            has_xml = True
                            break
                    # If no XML, check for PDF
                    if not has_xml:
                        for option in doc.get("downloadOptionBag", []):
                            if option.get("mimeTypeIdentifier") == "PDF":
                                drw_related_docs[doc_date]["specs"].append(doc)
                                break
        
        # Save results
        download_results = {
            "application_number": app_num,
            "citation_index": citation_idx + 1,
            "target_date": submission_date_str,
            "document_code": drw_code_used,
            "drw_versions": []  # each DRW version and its related documents
        }
        
        drw_filename_prefix = "DRW" if drw_code_used == "DRW" else "DRW_NONBW"

        # Use the latest date as the base directory
        latest_date = selected_drws[-1][0]
        base_official_date = latest_date.strftime("%Y-%m-%dT%H:%M:%S")
        base_dir_rel = os.path.join("DRW", app_num, base_official_date)
        base_dir_abs = os.path.join(SCRIPT_DIR, base_dir_rel)
        os.makedirs(base_dir_abs, exist_ok=True)
        
        # Iterate over DRW versions and download them (oldest to newest)
        for version_idx, (drw_date, drw_doc) in enumerate(selected_drws):
            version_num = version_idx + 1  # starts at 1
            version_info = {
                "version": version_num,
                "date": drw_date.isoformat(),
                "drw_file": None,
                "amendments": [],
                "rem_xmls": [],
                "specs": [],
                "document_code": drw_doc.get("documentCode")
            }
            
            # Download the DRW file
            for option in drw_doc.get("downloadOptionBag", []):
                if option.get("mimeTypeIdentifier") == "PDF":
                    download_url = option.get("downloadUrl")
                    # Include the version number in the filename (v1, v2, v3, ...)
                    save_filename_rel = os.path.join(base_dir_rel, f"{drw_filename_prefix}_v{version_num}.pdf")
                    save_filename_abs = os.path.join(base_dir_abs, f"{drw_filename_prefix}_v{version_num}.pdf")
                    if download_with_api_key(download_url, save_filename_abs):
                        version_info["drw_file"] = {
                            "url": download_url,
                            "filename": save_filename_rel,
                            "document_code": drw_doc.get("documentCode")
                        }
                        print(f"    ✓ Downloaded {drw_filename_prefix} v{version_num}: {save_filename_rel}")
                    else:
                        print(f"    ✗ Failed to download {drw_filename_prefix} v{version_num}")
                    break
            
            # Download the A... documents for this date
            if drw_date in drw_related_docs:
                amendments = drw_related_docs[drw_date]["amendments"]
                for amend_idx, amend_doc in enumerate(amendments):
                    for option in amend_doc.get("downloadOptionBag", []):
                        if option.get("mimeTypeIdentifier") == "PDF":
                            download_url = option.get("downloadUrl")
                            doc_code = amend_doc.get("documentCode")
                            # Include the version number and index in the filename
                            suffix = f"_{amend_idx+1}" if len(amendments) > 1 else ""
                            save_filename_rel = os.path.join(
                                base_dir_rel,
                                f"{doc_code}_v{version_num}{suffix}.pdf",
                            )
                            save_filename_abs = os.path.join(
                                base_dir_abs,
                                f"{doc_code}_v{version_num}{suffix}.pdf",
                            )
                            if download_with_api_key(download_url, save_filename_abs):
                                version_info["amendments"].append({
                                    "url": download_url,
                                    "document_code": doc_code,
                                    "filename": save_filename_rel
                                })
                                print(f"    ✓ Downloaded amendment v{version_num}: {save_filename_rel}")
                            else:
                                print(f"    ✗ Failed to download amendment v{version_num}: {download_url}")
                            break
                
                # Download the REM documents for this date (prefer XML, fall back to PDF)
                rem_xmls = drw_related_docs[drw_date]["rem_xmls"]
                for rem_idx, rem_doc in enumerate(rem_xmls):
                    downloaded = False
                    # Check XML first
                    for option in rem_doc.get("downloadOptionBag", []):
                        if option.get("mimeTypeIdentifier") == "XML":
                            download_url = option.get("downloadUrl")
                            doc_code = rem_doc.get("documentCode")
                            # Include the version number and index in the filename
                            suffix = f"_{rem_idx+1}" if len(rem_xmls) > 1 else ""
                            save_filename_rel = os.path.join(
                                base_dir_rel,
                                f"{doc_code}_v{version_num}{suffix}.xml",
                            )
                            save_filename_abs = os.path.join(
                                base_dir_abs,
                                f"{doc_code}_v{version_num}{suffix}.xml",
                            )
                            if download_with_api_key(download_url, save_filename_abs):
                                version_info["rem_xmls"].append({
                                    "url": download_url,
                                    "document_code": doc_code,
                                    "filename": save_filename_rel,
                                    "format": "XML"
                                })
                                print(f"    ✓ Downloaded REM XML v{version_num}: {save_filename_rel}")
                            else:
                                print(f"    ✗ Failed to download REM XML v{version_num}: {download_url}")
                            downloaded = True
                            break
                    
                    # If no XML, download the PDF
                    if not downloaded:
                        for option in rem_doc.get("downloadOptionBag", []):
                            if option.get("mimeTypeIdentifier") == "PDF":
                                download_url = option.get("downloadUrl")
                                doc_code = rem_doc.get("documentCode")
                                # Include the version number and index in the filename
                                suffix = f"_{rem_idx+1}" if len(rem_xmls) > 1 else ""
                                save_filename_rel = os.path.join(
                                    base_dir_rel,
                                    f"{doc_code}_v{version_num}{suffix}.pdf",
                                )
                                save_filename_abs = os.path.join(
                                    base_dir_abs,
                                    f"{doc_code}_v{version_num}{suffix}.pdf",
                                )
                                if download_with_api_key(download_url, save_filename_abs):
                                    version_info["rem_xmls"].append({
                                        "url": download_url,
                                        "document_code": doc_code,
                                        "filename": save_filename_rel,
                                        "format": "PDF"
                                    })
                                    print(f"    ✓ Downloaded REM PDF v{version_num}: {save_filename_rel}")
                                    downloaded = True
                                else:
                                    print(f"    ✗ Failed to download REM PDF v{version_num}: {download_url}")
                                break
                
                # Download the SPEC documents for this date (prefer XML, fall back to PDF)
                specs = drw_related_docs[drw_date]["specs"]
                for spec_idx, spec_doc in enumerate(specs):
                    downloaded = False
                    # Check XML first
                    for option in spec_doc.get("downloadOptionBag", []):
                        if option.get("mimeTypeIdentifier") == "XML":
                            download_url = option.get("downloadUrl")
                            doc_code = spec_doc.get("documentCode")
                            # Include the version number and index in the filename
                            suffix = f"_{spec_idx+1}" if len(specs) > 1 else ""
                            save_filename_rel = os.path.join(
                                base_dir_rel,
                                f"{doc_code}_v{version_num}{suffix}.xml",
                            )
                            save_filename_abs = os.path.join(
                                base_dir_abs,
                                f"{doc_code}_v{version_num}{suffix}.xml",
                            )
                            if download_with_api_key(download_url, save_filename_abs):
                                version_info["specs"].append({
                                    "url": download_url,
                                    "document_code": doc_code,
                                    "filename": save_filename_rel,
                                    "format": "XML"
                                })
                                print(f"    ✓ Downloaded SPEC XML v{version_num}: {save_filename_rel}")
                            else:
                                print(f"    ✗ Failed to download SPEC XML v{version_num}: {download_url}")
                            downloaded = True
                            break
                    
                    # If no XML, download the PDF
                    if not downloaded:
                        for option in spec_doc.get("downloadOptionBag", []):
                            if option.get("mimeTypeIdentifier") == "PDF":
                                download_url = option.get("downloadUrl")
                                doc_code = spec_doc.get("documentCode")
                                # Include the version number and index in the filename
                                suffix = f"_{spec_idx+1}" if len(specs) > 1 else ""
                                save_filename_rel = os.path.join(
                                    base_dir_rel,
                                    f"{doc_code}_v{version_num}{suffix}.pdf",
                                )
                                save_filename_abs = os.path.join(
                                    base_dir_abs,
                                    f"{doc_code}_v{version_num}{suffix}.pdf",
                                )
                                if download_with_api_key(download_url, save_filename_abs):
                                    version_info["specs"].append({
                                        "url": download_url,
                                        "document_code": doc_code,
                                        "filename": save_filename_rel,
                                        "format": "PDF"
                                    })
                                    print(f"    ✓ Downloaded SPEC PDF v{version_num}: {save_filename_rel}")
                                    downloaded = True
                                else:
                                    print(f"    ✗ Failed to download SPEC PDF v{version_num}: {download_url}")
                                break
            
            download_results["drw_versions"].append(version_info)
        
        all_results.append(download_results)
    
    return all_results

# Process all applications
all_download_results = {}
total_apps = len(filtered_refs)
processed = 0

for app_num, citations in filtered_refs.items():
    processed += 1
    print(f"\n[{processed}/{total_apps}] Processing {app_num}...")
    
    try:
        results = process_application(app_num, citations)
        if results:
            all_download_results[app_num] = results
    except Exception as e:
        print(f"  ✗ Error processing {app_num}: {str(e)}")
        continue

# Save all results
print(f"\n{'='*60}")
print("Saving results...")
with open("download_results.json", "w", encoding="utf-8") as f:
    json.dump(all_download_results, f, ensure_ascii=False, indent=2)

print("✓ All downloads complete! Results saved to download_results.json")
print(f"  Total applications processed: {len(all_download_results)}")

# %%
# Code for individual testing (use if needed)
# with open("sample_doc_2.json", "w", encoding="utf-8") as fp:
#     json.dump(json_result, fp, ensure_ascii=False, indent=2)
