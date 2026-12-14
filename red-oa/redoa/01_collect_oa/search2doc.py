# %%
import os
import json
from glob import glob
import time
from typing import List, Dict, Any
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("odp_api_key")


# %%
def fetch_document(application_number: str) -> Dict[str, Any]:
    command = f'curl -X GET "https://api.uspto.gov/api/v1/patent/applications/{application_number}/documents" -H "accept: application/json" -H "X-API-KEY: {API_KEY}"'
    result = os.popen(command).read()
    return result


def fetch_document_with_retry(
    application_number: str, retries: int, delay: int = 5
) -> Dict[str, Any]:
    for attempt in range(retries):
        result = fetch_document(application_number)
        if "documentBag" in json.loads(result).keys():
            return result
        else:
            print(
                f"Attempt {attempt + 1} failed for {application_number}. Retrying in {delay} seconds..."
            )
            time.sleep(delay)
    print(f"All {retries} attempts failed for {application_number}.")
    return {}


def patent_search_to_documents(
    directory: str, pattern: str = "patent_search*.json", retry: int = 3
) -> List[Dict[str, Any]]:
    if not os.path.exists(f"{directory}/document"):
        os.makedirs(f"{directory}/document")
    doc_list = os.listdir(f"{directory}/document")

    file_paths = glob(os.path.join(directory, pattern))
    failed_list = []
    n_total_items = 0
    skipped_list = []

    for file_path in tqdm(file_paths, desc="Loading JSON files"):
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                n_total_items += len(data["patentFileWrapperDataBag"])
                for item in tqdm(
                    data["patentFileWrapperDataBag"], desc=f"Processing {file_path}"
                ):
                    try:
                        output_filename = (
                            f"{item['applicationNumberText']}_documents.json"
                        )
                        if output_filename in doc_list:
                            print(
                                f"Skipping {item['applicationNumberText']}, already exists."
                            )
                            skipped_list.append(item["applicationNumberText"])
                            continue

                        else:
                            document_result = fetch_document_with_retry(
                                item["applicationNumberText"], retries=retry
                            )
                            if document_result == {}:
                                failed_list.append(
                                    (file_path, item["applicationNumberText"])
                                )
                            else:
                                with open(
                                    f"./document/{item['applicationNumberText']}_documents.json",
                                    "w",
                                ) as f:
                                    f.write(document_result)

                    except Exception as e:
                        print(
                            f"Error processing application number {item['applicationNumberText']}: {e}"
                        )

        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    return {
        "success": n_total_items - len(failed_list),
        "total": n_total_items,
        "failed": failed_list,
        "skipped": skipped_list,
    }


# %%
if __name__ == "__main__":
    result_dict = patent_search_to_documents("./", pattern="merged_patent_search.json")
    # Save result_dict to a log file
    with open("search2doc_log.json", "w") as log_file:
        json.dump(result_dict, log_file, indent=4)

# %%
# with open("./patent_search_appeal.json", "r", encoding="utf-8") as file:
#     data = json.load(file)

# data["patentFileWrapperDataBag"][0]["applicationMetaData"]

# [data["applicationNumberText"] for data in data["patentFileWrapperDataBag"]]

# %%
