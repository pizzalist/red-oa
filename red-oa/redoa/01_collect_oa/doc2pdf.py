# %%
import os
import json
from glob import glob
from dotenv import load_dotenv
from tqdm import tqdm

# %%
load_dotenv()
odp_api_key = os.getenv("odp_api_key")


def load_documents(directory: str, pattern: str = "*_documents.json") -> list:
    file_paths = glob(os.path.join(directory, pattern))
    documents = []

    for file_path in file_paths:
        try:
            with open(file_path, "r") as file:
                data = json.load(file)
                documents.append(data)

        except json.JSONDecodeError as e:
            print(f"JSON decode error in {file_path}: {e}")

        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    return documents


# %%
def save_pdf_by_documentCode(documents: list, code: str = "CTNF"):
    if not os.path.exists("pdf"):
        os.makedirs("pdf")
    if not os.path.exists(f"pdf/{code}"):
        os.makedirs(f"pdf/{code}")

    for document in tqdm(documents, desc="Processing documents"):
        for doc in document["documentBag"]:
            if doc["documentCode"] == code:
                pdf_path = doc["downloadOptionBag"][0]["downloadUrl"]
                save_filename = f"pdf/{code}/{doc['applicationNumberText']}_{doc['officialDate'].split('.')[0]}.pdf"

                if os.path.exists(save_filename):
                    print(f"Skipping {save_filename}, already exists.")
                    continue

                command = f"""curl -H "X-API-KEY:{odp_api_key}" -L -o {save_filename} {pdf_path}"""
                os.system(command)


# %%
if __name__ == "__main__":
    documents = load_documents("./document")
    save_pdf_by_documentCode(documents, code="CTNF")
