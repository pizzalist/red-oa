# %%
import os
import json
import sys
from tqdm import tqdm
from transformers import pipeline
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import paths
from output_format import AnswerFormat
from prompt_citation_extraction import CITATION_EXTRACTION_PROMPT

# %%
MODEL2NAME = {"llama": "meta-llama/Llama-3.1-8B-Instruct", "qwen": "Qwen/Qwen3-8B"}


# %%
def load_json(file_path):
    with open(file_path, "r") as file:
        return json.load(file)


def get_ctnfs_by_id(docs, ctnf_id):
    ctnfs = []
    for doc in docs:
        if doc["obsoleteDocumentIdentifier"][0] == ctnf_id:
            ctnfs.append(doc["bodyText"])
    return ctnfs


def get_llm_response(pipe, llm_prompt, ctnf_text, prefix_function):
    messages = [
        {"role": "user", "content": llm_prompt.format(bodyTexts=ctnf_text)},
    ]
    output = pipe(messages, prefix_allowed_tokens_fn=prefix_function)
    output = parse_output(output)
    return output


def parse_output(output):
    try:
        response = json.loads(output[0]["generated_text"][1]["content"])
    except Exception as e:
        print(f"Error parsing JSON: {e}")
        response = output
    return response


# %%
def main(llm_model: str = "llama", save_dir: str | None = None):
    save_dir = save_dir or str(paths.WORK_DIR / "citation_103")
    print(f"Using LLM model: {MODEL2NAME[llm_model]}")
    pipe = pipeline("text-generation", model=MODEL2NAME[llm_model])
    parser = JsonSchemaParser(AnswerFormat.model_json_schema())
    prefix_func = build_transformers_prefix_allowed_tokens_fn(pipe.tokenizer, parser)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print("load rej103 dict")
    rej103_dict = load_json(str(paths.WORK_DIR / "filtered_ctnf_by_rejcode.json"))[
        "hasRej103"
    ]
    rej103_app_nums = list(rej103_dict.keys())
    ctnf_ids = [val["obsoleteDocumentIdentifier"] for val in rej103_dict.values()]

    failed_appnum = []
    for app_num, ctnf_id in tqdm(
        zip(rej103_app_nums, ctnf_ids),
        desc="Processing Applications for 103 Extraction",
    ):
        output_path = f"{save_dir}/{app_num}_103_by_{llm_model}.json"
        if os.path.exists(output_path):
            continue
        try:
            with open(
                str(paths.OA_TEXT_DIR / f"{app_num}_oa_text.json"), "r"
            ) as file:
                data = json.load(file)
            ctnfs = get_ctnfs_by_id(data["response"]["docs"], ctnf_id)
            if len(ctnfs) == 1:
                llm_response = get_llm_response(
                    pipe,
                    CITATION_EXTRACTION_PROMPT,
                    ctnfs[0],
                    prefix_func,
                )
                with open(output_path, "w") as out_file:
                    json.dump(llm_response, out_file, indent=2)
                print(f"Processed {app_num} successfully.")
            else:
                print(f"Skipping {app_num}: expected 1 ctnf, found {len(ctnfs)}")
                failed_appnum.append(app_num)
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"Error processing {app_num}: {e}")
    
    return failed_appnum


# %%
if __name__ == "__main__":
    failed_appnum = main(llm_model="qwen")
    print(len(failed_appnum))

# %%
