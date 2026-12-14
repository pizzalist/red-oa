# NOTE : requests are rejected if too many are sent within a short time window

# %%
from glob import glob
import json
import os
from tqdm import tqdm

import aiohttp
import asyncio
SEM = asyncio.Semaphore(20)

from dotenv import load_dotenv
load_dotenv()


TYPE2URL = {
    "rejection": "https://developer.uspto.gov/ds-api/oa_rejections/v2/records",
    "oa_text": "https://developer.uspto.gov/ds-api/oa_actions/v1/records",
}
PAYLOAD = "criteria=patentApplicationNumber%3A{application_number}&start=0&rows=100"
HEADERS = {
    "Content-Type": "application/x-www-form-urlencoded",
    "Accept": "application/json",
    "X-Api-Key": f"{os.getenv('odp_api_key')}",
}


def fetch_beta_api(application_number: str, data_type: str) -> str:
    import requests

    if data_type not in TYPE2URL:
        raise ValueError(
            f"Invalid data_type: {data_type}. Must be one of {list(TYPE2URL.keys())}"
        )

    url = TYPE2URL[data_type]
    payload = PAYLOAD.format(application_number=application_number)
    headers = HEADERS

    response = requests.post(url, data=payload, headers=headers)
    response = response.json()
    return response


# %%
def patent_search_to_beta(
    directory: str, pattern: str = "patent_search*.json", data_type: str = "rejection"
) -> None:

    save_directory = f"{directory}/{data_type}"
    if not os.path.exists(save_directory):
        os.makedirs(save_directory)

    search_file_paths = glob(os.path.join(directory, pattern))
    exist_list = os.listdir(save_directory)
    failed_list = []
    not_found_list = []
    n_total_items = 0

    for file_path in tqdm(search_file_paths, desc="Loading JSON files"):
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                n_total_items += len(data["patentFileWrapperDataBag"])
                for item in tqdm(
                    data["patentFileWrapperDataBag"], desc=f"Processing {file_path}"
                ):
                    try:
                        output_filename = (
                            f"{item['applicationNumberText']}_{data_type}.json"
                        )
                        if output_filename in exist_list:
                            print(
                                f"Skipping {item['applicationNumberText']}, already exists."
                            )
                            continue

                        else:
                            beta_result = fetch_beta_api(
                                item["applicationNumberText"], data_type
                            )

                            if "response" not in beta_result.keys():
                                failed_list.append(
                                    (file_path, item["applicationNumberText"])
                                )
                            elif beta_result["response"]["numFound"] > 0:
                                with open(
                                    os.path.join(save_directory, output_filename),
                                    "w",
                                    encoding="utf-8",
                                ) as out_file:
                                    json.dump(beta_result, out_file)
                            else:
                                not_found_list.append(item["applicationNumberText"])
                                print(
                                    f"No records found for {item['applicationNumberText']}"
                                )

                    except Exception as e:
                        print(f"Error processing item {item}: {e}")
                        failed_list.append((file_path, item["applicationNumberText"]))

        except Exception as e:
            print(f"Error loading file {file_path}: {e}")

    return {
        "success": n_total_items - len(failed_list) - len(not_found_list),
        "total": n_total_items,
        "failed": failed_list,
        "not_found": not_found_list,
    }

async def fetch_beta_api_async(application_number: str, data_type: str) -> str:
    if data_type not in TYPE2URL:
        raise ValueError(
            f"Invalid data_type: {data_type}. Must be one of {list(TYPE2URL.keys())}"
        )

    url = TYPE2URL[data_type]
    payload = PAYLOAD.format(application_number=application_number)
    headers = HEADERS

    async with SEM:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, data=payload, headers=headers) as response:
                content_type = response.headers.get("Content-Type", "")
                
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(
                        f"[{response.status}] Bad response from {url}\n"
                        f"Content-Type: {content_type}\n"
                        f"Body (first 300 chars): {text[:300]}"
                    )

                if "application/json" not in content_type:
                    text = await response.text()
                    raise ValueError(
                        f"Expected JSON but got {content_type}\n"
                        f"Response preview:\n{text[:300]}"
                    )

                return await response.json()
        
async def patent_search_to_beta_async(
    directory: str, pattern: str = "patent_search*.json", data_type: str = "rejection"
) -> None:
    save_directory = f"{directory}/{data_type}"
    if not os.path.exists(save_directory):
        os.makedirs(save_directory)

    search_file_paths = glob(os.path.join(directory, pattern))
    exist_list = os.listdir(save_directory)
    failed_list = []
    not_found_list = []
    n_total_items = 0

    tasks = []
    for file_path in tqdm(search_file_paths, desc="Loading JSON files"):
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                n_total_items += len(data["patentFileWrapperDataBag"])
                for item in data["patentFileWrapperDataBag"]:
                    output_filename = (
                        f"{item['applicationNumberText']}_{data_type}.json"
                    )
                    if output_filename in exist_list:
                        print(
                            f"Skipping {item['applicationNumberText']}, already exists."
                        )
                        continue

                    tasks.append(
                        process_item_async(
                            item["applicationNumberText"],
                            data_type,
                            save_directory,
                            output_filename,
                        )
                    )
        except Exception as e:
            print(f"Error loading file {file_path}: {e}")

    results = await asyncio.gather(*tasks)
    for status, app_number in results:
        if status == "failed":
            failed_list.append(app_number)
        elif status == "not_found":
            not_found_list.append(app_number)

    return {
        "success": n_total_items - len(failed_list) - len(not_found_list),
        "total": n_total_items,
        "failed": failed_list,
        "not_found": not_found_list,
    }
    
async def process_item_async(
    application_number: str,
    data_type: str,
    save_directory: str,
    output_filename: str,
):
    try:
        beta_result = await fetch_beta_api_async(application_number, data_type)
        if "response" not in beta_result.keys():
            return "failed", application_number
        elif beta_result["response"]["numFound"] > 0:
            with open(
                os.path.join(save_directory, output_filename),
                "w",
                encoding="utf-8",
            ) as out_file:
                json.dump(beta_result, out_file)
            return "success", application_number
        else:
            print(f"No records found for {application_number}")
            return "not_found", application_number
    except Exception as e:
        print(f"Error processing item {application_number}: {e}")
        return "failed", application_number

# %%
if __name__ == "__main__":
    # result_dict = patent_search_to_beta(
    #     "./", pattern="merged_patent_search.json", data_type="oa_text"
    # )
    # print(result_dict)
    result_dict = asyncio.run(
        patent_search_to_beta_async(
            "./", pattern="merged_patent_search.json", data_type="oa_text"
        )
    )
    print(len(result_dict['failed']))
    print(len(result_dict['not_found']))

# %%
