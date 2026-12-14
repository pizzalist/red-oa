# %%
import os
from typing import Dict, Any
from dotenv import load_dotenv
import json

load_dotenv()
API_KEY = os.getenv("odp_api_key")

def fetch_document() -> Dict[str, Any]:
    command = f'curl -X GET "https://api.uspto.gov/api/v1/datasets/products/search?latest=true" -H "accept: application/json" -H "X-API-KEY: {API_KEY}"'
    result = os.popen(command).read()
    return result

patentid = "D451675"
result = fetch_document()

data = json.loads(result)