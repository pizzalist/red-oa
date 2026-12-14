#!/usr/bin/env python3
"""LLM Ablation — Gemini 2.5 Pro attribute extraction via Gemini Batch API.

Uses the Gemini File API + Batch API directly via REST:
1. Build GenerateContentRequest JSONL shards from the existing dataset.
2. Upload each shard with the File API.
3. Create batch jobs against `gemini-2.5-pro`.
4. Poll status and merge JSONL result files into the downstream cache format.

Output caches follow the existing downstream format:
  {attribute_texts, attribute_embedding, api_cost, appnums, model, ...}
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
ROOT_DIR = paths.DALI_HOME

from dataset import OfficeActionDataset
from llm_prompt import ATTRIBUTE_EXTRACTION_PROMPT

API_BASE = "https://generativelanguage.googleapis.com"
API_VERSION = "v1beta"
MODEL_ID = "gemini-2.5-pro"
DATA_DIR = paths.BENCHMARK_DIR

CACHE_DIR = paths.PRELOAD_DIR / "gemini_2_5_pro_batch"
STATE_DIR = CACHE_DIR / "state"
REQUEST_DIR = STATE_DIR / "requests"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)
REQUEST_DIR.mkdir(parents=True, exist_ok=True)

MAX_N_DRW = 10
MAX_OUTPUT_TOKENS = 4096
BATCH_INPUT_PRICE_LE_200K = 0.625 / 1_000_000
BATCH_INPUT_PRICE_GT_200K = 1.25 / 1_000_000
BATCH_OUTPUT_PRICE_LE_200K = 5.0 / 1_000_000
BATCH_OUTPUT_PRICE_GT_200K = 7.5 / 1_000_000
MAX_REQUESTS_PER_BATCH = 100_000
DEFAULT_MAX_BATCH_BYTES = 1536 * 1024 * 1024

FAILURE_KEYS = {"unparsed", "empty", "extraction failed"}
CUSTOM_ID_SEP = "__"

def load_dotenv_if_present() -> None:
    env_path = paths.ENV_FILE
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


@dataclass
class PatentRequest:
    index: int
    appnum: str
    request_line: dict[str, Any] | None
    request_bytes: int
    failure_entry: dict[str, Any] | None


def cache_path(rejection: str, mode: str) -> Path:
    return CACHE_DIR / f"{mode}_{rejection}_gemini-2.5-pro_attributes.pkl"


def state_path(rejection: str, mode: str) -> Path:
    return STATE_DIR / f"{mode}_{rejection}_gemini-2.5-pro_batch_state.json"


def make_custom_id(rejection: str, mode: str, index: int, appnum: str) -> str:
    return CUSTOM_ID_SEP.join([rejection, mode, str(index), appnum])


def parse_custom_id(custom_id: str) -> tuple[str, str, int, str]:
    parts = custom_id.split(CUSTOM_ID_SEP, 3)
    if len(parts) != 4:
        raise ValueError(f"Malformed custom_id: {custom_id}")
    rejection, mode, index_s, appnum = parts
    return rejection, mode, int(index_s), appnum


def is_failure_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return True
    attrs = entry.get("attributes", {})
    if not isinstance(attrs, dict) or len(attrs) == 0:
        return True
    if len(attrs) <= 1 and any(k in attrs for k in FAILURE_KEYS):
        return True
    return False


def parse_response_json(text: str) -> dict[str, Any] | None:
    match = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    start_arr = text.find("[")
    end_arr = text.rfind("]")
    candidates = []
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        candidates.append(text[start_obj : end_obj + 1])
    if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
        candidates.append(text[start_arr : end_arr + 1])
    if not candidates:
        return None
    for candidate in candidates:
        candidate = candidate.replace("\u201c", '"').replace("\u201d", '"')
        candidate = candidate.replace("\u2018", "'").replace("\u2019", "'")
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and parsed:
            first = parsed[0]
            if isinstance(first, dict):
                return first
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_response(parsed: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    attrs = parsed.get("attributes")
    if not isinstance(attrs, dict) or not attrs:
        attrs = parsed.get("components")
    if not isinstance(attrs, dict) or not attrs:
        return None
    cleaned = {}
    for key, value in attrs.items():
        if isinstance(value, str):
            cleaned[key] = value
        elif isinstance(value, dict):
            cleaned[key] = "; ".join(str(x) for x in value.values())
        else:
            cleaned[key] = str(value)
    return {"category": parsed.get("category", ""), "attributes": cleaned}


def encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def load_patents(rejection: str, mode: str) -> list[tuple[str, list[str], list[str]]]:
    dataset = OfficeActionDataset(
        mode if mode == "query" else "target_candidate_pool",
        rejection_type=rejection,
        dataset_dir=str(DATA_DIR),
    )
    patents = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        patents.append((item["appnum"], item["drawings"][:MAX_N_DRW], item["captions"][:MAX_N_DRW]))
    return patents


def prompt_text_for(mode: str, descriptions: list[str]) -> tuple[str, str]:
    prompt_text = ATTRIBUTE_EXTRACTION_PROMPT.format(max_n_drw=MAX_N_DRW)
    if mode == "query":
        desc_text = f"Description Text (each description corresponds to the image at the same index) : {descriptions}"
    else:
        desc_text = f"Description: {descriptions}"
    return prompt_text, desc_text


def build_patent_request(
    index: int,
    appnum: str,
    drawings: list[str],
    descriptions: list[str],
    rejection: str,
    mode: str,
) -> PatentRequest:
    valid_b64 = []
    for path in drawings[:MAX_N_DRW]:
        try:
            valid_b64.append(encode_image_b64(path))
        except Exception:
            continue
    if not valid_b64:
        return PatentRequest(
            index=index,
            appnum=appnum,
            request_line=None,
            request_bytes=0,
            failure_entry={"category": "", "attributes": {"empty": "no drawings"}},
        )

    prompt_text, desc_text = prompt_text_for(mode, descriptions)
    parts: list[dict[str, Any]] = [{"text": prompt_text}]
    for b64 in valid_b64:
        parts.append(
            {
                "inlineData": {
                    "mimeType": "image/png",
                    "data": b64,
                }
            }
        )
    parts.append({"text": desc_text})

    request = {
        "key": make_custom_id(rejection, mode, index, appnum),
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
                "responseMimeType": "application/json",
            },
        },
    }
    request_bytes = len((json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return PatentRequest(index=index, appnum=appnum, request_line=request, request_bytes=request_bytes, failure_entry=None)


def default_cache_payload(appnums: list[str]) -> dict[str, Any]:
    n = len(appnums)
    return {
        "attribute_texts": [None] * n,
        "attribute_embedding": [],
        "api_cost": [{} for _ in range(n)],
        "appnums": appnums,
        "model": MODEL_ID,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "batch_ids": [],
    }


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def save_pickle(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def load_or_init_cache(out_path: Path, appnums: list[str]) -> dict[str, Any]:
    if out_path.exists():
        cache = load_pickle(out_path)
        if len(cache.get("attribute_texts", [])) == len(appnums):
            return cache
    cache = default_cache_payload(appnums)
    save_pickle(out_path, cache)
    return cache


def indices_to_submit(cache: dict[str, Any], retry_fails: bool) -> list[int]:
    attribute_texts = cache.get("attribute_texts", [])
    todo = []
    for idx, entry in enumerate(attribute_texts):
        if entry is None:
            todo.append(idx)
        elif retry_fails and is_failure_entry(entry):
            todo.append(idx)
    return todo


def load_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, path)


def headers(api_key: str) -> dict[str, str]:
    return {
        "x-goog-api-key": api_key,
    }


async def post_json(session: httpx.AsyncClient, url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = await session.post(url, headers={**headers(api_key), "Content-Type": "application/json"}, json=payload)
    text = resp.text
    if resp.status_code >= 400:
        raise RuntimeError(f"POST {url} failed {resp.status_code}: {text[:500]}")
    return json.loads(text)


async def get_json(session: httpx.AsyncClient, url: str, api_key: str) -> dict[str, Any]:
    resp = await session.get(url, headers=headers(api_key))
    text = resp.text
    if resp.status_code >= 400:
        raise RuntimeError(f"GET {url} failed {resp.status_code}: {text[:500]}")
    return json.loads(text)


async def download_media(session: httpx.AsyncClient, url: str, api_key: str) -> bytes:
    resp = await session.get(url, headers=headers(api_key))
    if resp.status_code >= 400:
        raise RuntimeError(f"GET {url} failed {resp.status_code}: {resp.text[:500]}")
    return resp.content


def init_state(rejection: str, mode: str, appnums: list[str], out_path: Path) -> dict[str, Any]:
    return {
        "rejection": rejection,
        "mode": mode,
        "model": MODEL_ID,
        "created_at": time.time(),
        "output_cache_path": str(out_path),
        "appnums": appnums,
        "max_n_drw": MAX_N_DRW,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "submitted_batches": [],
        "skipped_failures": {},
    }


def pending_undownloaded_batches(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [b for b in state.get("submitted_batches", []) if not b.get("downloaded", False)]


def extract_batch_resource(payload: dict[str, Any]) -> dict[str, Any]:
    if "state" in payload and "name" in payload:
        return payload
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and ("state" in metadata or "batchStats" in metadata):
        resource = dict(metadata)
        if "name" not in resource and payload.get("name"):
            resource["name"] = payload["name"]
        if "response" in payload and "response" not in resource:
            resource["response"] = payload["response"]
        if "dest" in payload and "dest" not in resource:
            resource["dest"] = payload["dest"]
        if "done" in payload and "done" not in resource:
            resource["done"] = payload["done"]
        return resource
    response = payload.get("response")
    if isinstance(response, dict):
        if "state" in response and "name" in response:
            return response
        nested = response.get("batch")
        if isinstance(nested, dict) and "name" in nested:
            return nested
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        nested = metadata.get("batch")
        if isinstance(nested, dict) and "name" in nested:
            return nested
    if payload.get("name", "").startswith("batches/"):
        return {"name": payload["name"]}
    raise RuntimeError(f"Could not extract Gemini batch resource from payload keys={list(payload.keys())}")


def is_terminal_state(state: str) -> bool:
    return state in {
        "BATCH_STATE_SUCCEEDED",
        "BATCH_STATE_FAILED",
        "BATCH_STATE_CANCELLED",
        "BATCH_STATE_EXPIRED",
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }


async def upload_jsonl_file(session: httpx.AsyncClient, api_key: str, jsonl_path: Path, display_name: str) -> dict[str, Any]:
    num_bytes = jsonl_path.stat().st_size
    start_headers = {
        **headers(api_key),
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(num_bytes),
        "X-Goog-Upload-Header-Content-Type": "application/jsonl",
        "Content-Type": "application/json",
    }
    start_resp = await session.post(
        f"{API_BASE}/upload/{API_VERSION}/files",
        headers=start_headers,
        json={"file": {"display_name": display_name}},
    )
    if start_resp.status_code >= 400:
        raise RuntimeError(f"Gemini file upload start failed {start_resp.status_code}: {start_resp.text[:500]}")
    upload_url = start_resp.headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("Gemini file upload start did not return x-goog-upload-url")

    data = jsonl_path.read_bytes()
    finalize_headers = {
        "Content-Length": str(num_bytes),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize",
    }
    finalize_resp = await session.post(upload_url, headers=finalize_headers, content=data)
    if finalize_resp.status_code >= 400:
        raise RuntimeError(f"Gemini file upload finalize failed {finalize_resp.status_code}: {finalize_resp.text[:500]}")
    payload = json.loads(finalize_resp.text)
    file_info = payload.get("file") or payload
    if "name" not in file_info:
        raise RuntimeError(f"Gemini file upload finalize returned no file name: keys={list(payload.keys())}")
    return file_info


def request_jsonl_path(rejection: str, mode: str, shard_idx: int) -> Path:
    return REQUEST_DIR / f"{mode}_{rejection}_gemini-2.5-pro_shard{shard_idx:04d}.jsonl"


async def submit_split(
    session: httpx.AsyncClient,
    api_key: str,
    rejection: str,
    mode: str,
    max_batch_bytes: int,
    retry_fails: bool,
    prep_workers: int,
    limit: int | None,
) -> None:
    out_path = cache_path(rejection, mode)
    manifest_path = state_path(rejection, mode)
    patents = load_patents(rejection, mode)
    appnums = [appnum for appnum, _, _ in patents]
    cache = load_or_init_cache(out_path, appnums)
    todo_indices = indices_to_submit(cache, retry_fails)
    if limit is not None:
        todo_indices = todo_indices[:limit]
    if not todo_indices:
        print(f"[{rejection}/{mode}] nothing to submit")
        return

    state = load_state(manifest_path)
    if state is None:
        state = init_state(rejection, mode, appnums, out_path)
    elif pending_undownloaded_batches(state):
        raise RuntimeError(
            f"[{rejection}/{mode}] state has undownloaded batches; run status/download first: {manifest_path}"
        )

    print(f"[{rejection}/{mode}] preparing {len(todo_indices)} requests", flush=True)

    current_lines: list[dict[str, Any]] = []
    current_bytes = 0
    current_indices: list[int] = []
    submitted = 0
    shard_idx = len(state.get("submitted_batches", []))

    def flushable(extra_bytes: int) -> bool:
        return (
            current_lines
            and (
                len(current_lines) >= MAX_REQUESTS_PER_BATCH
                or current_bytes + extra_bytes > max_batch_bytes
            )
        )

    async def flush_current() -> None:
        nonlocal current_lines, current_bytes, current_indices, submitted, shard_idx
        if not current_lines:
            return
        jsonl_path = request_jsonl_path(rejection, mode, shard_idx)
        with jsonl_path.open("w", encoding="utf-8") as f:
            for line in current_lines:
                f.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")

        display_name = f"{rejection}-{mode}-gemini25pro-shard-{shard_idx:04d}"
        file_info = await upload_jsonl_file(session, api_key, jsonl_path, display_name)
        batch_payload = {
            "batch": {
                "display_name": display_name,
                "input_config": {
                    "file_name": file_info["name"],
                },
            }
        }
        response = await post_json(
            session,
            f"{API_BASE}/{API_VERSION}/models/{MODEL_ID}:batchGenerateContent",
            api_key,
            batch_payload,
        )
        batch_resource = extract_batch_resource(response)
        state["submitted_batches"].append(
            {
                "batch_name": batch_resource["name"],
                "input_file_name": file_info["name"],
                "request_count": len(current_lines),
                "approx_bytes": current_bytes,
                "index_start": min(current_indices),
                "index_end": max(current_indices),
                "submitted_at": time.time(),
                "downloaded": False,
                "last_status": batch_resource,
                "create_response": response,
            }
        )
        submitted += len(current_lines)
        try:
            jsonl_path.unlink()
        except FileNotFoundError:
            pass
        print(
            f"[{rejection}/{mode}] submitted batch {batch_resource['name']} "
            f"({len(current_lines)} req, ~{current_bytes/1024/1024:.1f} MB, submitted={submitted})",
            flush=True,
        )
        save_state(manifest_path, state)
        current_lines = []
        current_bytes = 0
        current_indices = []
        shard_idx += 1

    with ThreadPoolExecutor(max_workers=prep_workers) as pool:
        for patent_req in pool.map(
            lambda idx: build_patent_request(idx, patents[idx][0], patents[idx][1], patents[idx][2], rejection, mode),
            todo_indices,
        ):
            if patent_req.failure_entry is not None:
                state["skipped_failures"][str(patent_req.index)] = {
                    "appnum": patent_req.appnum,
                    "entry": patent_req.failure_entry,
                }
                continue

            if patent_req.request_bytes > max_batch_bytes:
                raise RuntimeError(
                    f"[{rejection}/{mode}] single request too large: index={patent_req.index} bytes={patent_req.request_bytes:,}"
                )

            if flushable(patent_req.request_bytes):
                await flush_current()

            current_lines.append(patent_req.request_line)
            current_indices.append(patent_req.index)
            current_bytes += patent_req.request_bytes

    await flush_current()


async def refresh_split_status(session: httpx.AsyncClient, api_key: str, rejection: str, mode: str) -> dict[str, Any] | None:
    manifest_path = state_path(rejection, mode)
    state = load_state(manifest_path)
    if state is None:
        print(f"[{rejection}/{mode}] no state file")
        return None

    total = {"requestCount": 0, "successfulRequestCount": 0, "failedRequestCount": 0, "pendingRequestCount": 0}
    ended = 0
    for batch in state.get("submitted_batches", []):
        status_payload = await get_json(session, f"{API_BASE}/{API_VERSION}/{batch['batch_name']}", api_key)
        batch_resource = extract_batch_resource(status_payload)
        batch["last_status"] = batch_resource
        stats = batch_resource.get("batchStats", {})
        for key in total:
            total[key] += int(stats.get(key, 0) or 0)
        if is_terminal_state(str(batch_resource.get("state", ""))):
            ended += 1
    save_state(manifest_path, state)
    print(
        f"[{rejection}/{mode}] batches={len(state.get('submitted_batches', []))} "
        f"ended={ended} pending={total['pendingRequestCount']} succeeded={total['successfulRequestCount']} "
        f"failed={total['failedRequestCount']}",
        flush=True,
    )
    return state


def extract_text_from_generate_content_response(response: dict[str, Any]) -> str:
    texts: list[str] = []
    for cand in response.get("candidates", []):
        content = cand.get("content", {})
        for part in content.get("parts", []):
            if isinstance(part, dict) and part.get("text"):
                texts.append(part["text"])
    return "\n".join(texts).strip()


def usage_from_generate_content_response(response: dict[str, Any]) -> tuple[int, int]:
    usage = response.get("usageMetadata", {}) or response.get("usage_metadata", {})
    prompt = int(usage.get("promptTokenCount", usage.get("prompt_token_count", 0)) or 0)
    output = int(
        usage.get("candidatesTokenCount", usage.get("candidates_token_count", 0))
        or usage.get("outputTokenCount", usage.get("output_token_count", 0))
        or 0
    )
    if output == 0:
        total = int(usage.get("totalTokenCount", usage.get("total_token_count", 0)) or 0)
        if total and total >= prompt:
            output = total - prompt
    return prompt, output


def item_cost_usd(input_tokens: int, output_tokens: int) -> float:
    if input_tokens <= 200_000:
        return input_tokens * BATCH_INPUT_PRICE_LE_200K + output_tokens * BATCH_OUTPUT_PRICE_LE_200K
    return input_tokens * BATCH_INPUT_PRICE_GT_200K + output_tokens * BATCH_OUTPUT_PRICE_GT_200K


def failure_placeholder(result_type: str, detail: str = "") -> dict[str, Any]:
    suffix = f": {detail}" if detail else ""
    return {"category": "", "attributes": {"unparsed": f"{result_type}{suffix}"}}


async def download_split_results(session: httpx.AsyncClient, api_key: str, rejection: str, mode: str) -> None:
    manifest_path = state_path(rejection, mode)
    state = load_state(manifest_path)
    if state is None:
        print(f"[{rejection}/{mode}] no state file")
        return

    out_path = Path(state["output_cache_path"])
    cache = load_or_init_cache(out_path, list(state["appnums"]))

    for idx_str, skipped in state.get("skipped_failures", {}).items():
        idx = int(idx_str)
        cache["attribute_texts"][idx] = skipped["entry"]
        cache["appnums"][idx] = skipped["appnum"]
        cache["api_cost"][idx] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "result_type": "skipped_empty",
        }

    for batch in state.get("submitted_batches", []):
        if batch.get("downloaded"):
            continue
        status = batch.get("last_status") or {}
        if status.get("state") not in {"BATCH_STATE_SUCCEEDED", "JOB_STATE_SUCCEEDED"}:
            if is_terminal_state(str(status.get("state", ""))):
                batch["downloaded"] = True
                save_state(manifest_path, state)
            continue
        response = status.get("response", {})
        output = status.get("output", {})
        dest = status.get("dest", {})
        responses_file = (
            response.get("responsesFile")
            or response.get("responses_file")
            or output.get("responsesFile")
            or output.get("responses_file")
            or dest.get("fileName")
            or dest.get("file_name")
        )
        if not responses_file:
            raise RuntimeError(f"[{rejection}/{mode}] succeeded batch has no responsesFile: {batch['batch_name']}")
        file_bytes = await download_media(
            session,
            f"{API_BASE}/download/{API_VERSION}/{responses_file}:download?alt=media",
            api_key,
        )
        rows = [json.loads(raw) for raw in file_bytes.decode("utf-8").splitlines() if raw.strip()]
        print(f"[{rejection}/{mode}] downloading {batch['batch_name']} rows={len(rows)}", flush=True)
        for row in rows:
            custom_id = row.get("key") or row.get("metadata", {}).get("key")
            if not custom_id:
                continue
            _, _, idx, appnum = parse_custom_id(custom_id)
            if row.get("response"):
                response = row["response"]
                text = extract_text_from_generate_content_response(response)
                normalized = normalize_response(parse_response_json(text))
                if normalized is None:
                    normalized = failure_placeholder("parse_failed")
                in_tok, out_tok = usage_from_generate_content_response(response)
                cache["attribute_texts"][idx] = normalized
                cache["appnums"][idx] = appnum
                cache["api_cost"][idx] = {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "result_type": "succeeded",
                    "batch_id": batch["batch_name"],
                    "custom_id": custom_id,
                    "cost_usd": item_cost_usd(in_tok, out_tok),
                }
            else:
                error = row.get("error", {})
                detail = error.get("message", "") if isinstance(error, dict) else str(error)
                cache["attribute_texts"][idx] = failure_placeholder("errored", detail)
                cache["appnums"][idx] = appnum
                cache["api_cost"][idx] = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "result_type": "errored",
                    "batch_id": batch["batch_name"],
                    "custom_id": custom_id,
                    "error": detail,
                }

        batch["downloaded"] = True
        batch["responses_file"] = responses_file
        save_state(manifest_path, state)
        save_pickle(out_path, cache)

    total_in = 0
    total_out = 0
    total_cost = 0.0
    batch_ids = []
    for entry in cache.get("api_cost", []):
        if isinstance(entry, dict):
            in_tok = int(entry.get("input_tokens", 0) or 0)
            out_tok = int(entry.get("output_tokens", 0) or 0)
            total_in += in_tok
            total_out += out_tok
            total_cost += float(entry.get("cost_usd", item_cost_usd(in_tok, out_tok)))
            if entry.get("batch_id"):
                batch_ids.append(entry["batch_id"])
    cache["model"] = MODEL_ID
    cache["total_input_tokens"] = total_in
    cache["total_output_tokens"] = total_out
    cache["total_cost_usd"] = total_cost
    cache["batch_ids"] = sorted(set(batch_ids))
    save_pickle(out_path, cache)

    n_done = sum(1 for x in cache["attribute_texts"] if x is not None)
    n_fail = sum(1 for x in cache["attribute_texts"] if x is not None and is_failure_entry(x))
    print(
        f"[{rejection}/{mode}] merged cache done={n_done}/{len(cache['attribute_texts'])} "
        f"fails={n_fail} tokens(in/out)={total_in:,}/{total_out:,} cost=${cache['total_cost_usd']:.2f}",
        flush=True,
    )


async def watch_splits(session: httpx.AsyncClient, api_key: str, splits: list[tuple[str, str]], poll_sec: int) -> None:
    while True:
        all_ended = True
        for rejection, mode in splits:
            state = await refresh_split_status(session, api_key, rejection, mode)
            if state is None:
                continue
            for batch in state.get("submitted_batches", []):
                status = batch.get("last_status", {})
                if not is_terminal_state(str(status.get("state", ""))):
                    all_ended = False
        if all_ended:
            return
        await asyncio.sleep(poll_sec)


def parse_splits(values: list[str] | None) -> list[tuple[str, str]]:
    all_splits = [
        ("103", "query"),
        ("102", "query"),
        ("103", "target_candidate_pool"),
        ("102", "target_candidate_pool"),
    ]
    if not values:
        return all_splits
    wanted = {tuple(v.split("/", 1)) for v in values}
    return [split for split in all_splits if split in wanted]


async def main() -> None:
    load_dotenv_if_present()

    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["submit", "status", "download", "run"], default="run")
    parser.add_argument("--splits", nargs="*", default=None, help="e.g. 103/query 102/query 103/target_candidate_pool")
    parser.add_argument("--poll-sec", type=int, default=300)
    parser.add_argument("--retry-fails", action="store_true")
    parser.add_argument("--max-batch-bytes-mb", type=int, default=1536)
    parser.add_argument("--prep-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Submit at most N unresolved items per split")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY not set")

    splits = parse_splits(args.splits)
    max_batch_bytes = args.max_batch_bytes_mb * 1024 * 1024

    timeout = httpx.Timeout(connect=120.0, read=1200.0, write=1200.0, pool=1200.0)
    async with httpx.AsyncClient(timeout=timeout) as session:
        if args.action in {"submit", "run"}:
            for rejection, mode in splits:
                await submit_split(
                    session,
                    api_key,
                    rejection,
                    mode,
                    max_batch_bytes=max_batch_bytes,
                    retry_fails=args.retry_fails,
                    prep_workers=args.prep_workers,
                    limit=args.limit,
                )

        if args.action in {"status", "run"}:
            if args.action == "run":
                await watch_splits(session, api_key, splits, args.poll_sec)
            else:
                for rejection, mode in splits:
                    await refresh_split_status(session, api_key, rejection, mode)

        if args.action in {"download", "run"}:
            if args.action == "download":
                for rejection, mode in splits:
                    await refresh_split_status(session, api_key, rejection, mode)
            for rejection, mode in splits:
                await download_split_results(session, api_key, rejection, mode)


if __name__ == "__main__":
    asyncio.run(main())
