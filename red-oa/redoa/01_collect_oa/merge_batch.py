# %%
import pandas as pd
import json
from collections import Counter

# %%
with open("./text_retrieval.json", "r") as f:
    text_retrieval = json.load(f)
    text_retrieval_df = pd.DataFrame(text_retrieval)

Counter(text_retrieval_df["patentApplicationNumber"].apply(lambda x: len(x)))

# %%
text_retrieval_df["patentApplicationNumber"] = text_retrieval_df[
    "patentApplicationNumber"
].apply(lambda x: x[0])

# %%
import os
import glob
from tqdm import tqdm

pattern = os.path.join(os.curdir, "text_retrieval*.json")
text_retrieval_list = glob.glob(pattern)


def merge_json_files(file_paths, out_path=None):
    dfs = []
    for p in tqdm(file_paths):
        with open(p, "r") as f:
            json_data = json.load(f)
            dfs.extend(json_data["response"]["docs"])
    return dfs


dfs = merge_json_files(text_retrieval_list, out_path="./text_retrieval.json")

with open("./text_retrieval.json", "w") as f:
    json.dump(dfs, f)
