#!/usr/bin/env python3
"""LLM Ablation — Claude Sonnet 4.6 attribute extraction via Message Batches.

Uses Anthropic's Message Batches REST API directly so the script can run without
the anthropic Python SDK. The API itself is asynchronous server-side; locally we:
1. Build multimodal requests from the existing dataset.
2. Shard them to satisfy Anthropic batch limits.
3. Submit batches, poll status, and merge ended results into pickle caches.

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

API_BASE = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"
MODEL_ID = "claude-sonnet-4-6"
DATA_DIR = paths.BENCHMARK_DIR

CACHE_DIR = paths.PRELOAD_DIR / "claude_sonnet_4_6_batch"
STATE_DIR = CACHE_DIR / "state"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

MAX_N_DRW = 10
MAX_TOKENS = 2048
BATCH_INPUT_PRICE = 1.5 / 1_000_000
BATCH_OUTPUT_PRICE = 7.5 / 1_000_000
MAX_REQUESTS_PER_BATCH = 100_000
DEFAULT_MAX_BATCH_BYTES = 128 * 1024 * 1024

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
    request: dict[str, Any] | None
    request_bytes: int
    failure_entry: dict[str, Any] | None


def cache_path(rejection: str, mode: str) -> Path:
    return CACHE_DIR / f"{mode}_{rejection}_claude-sonnet-4-6_attributes.pkl"


def state_path(rejection: str, mode: str) -> Path:
    return STATE_DIR / f"{mode}_{rejection}_claude-sonnet-4-6_batch_state.json"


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
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start : end + 1]
    candidate = candidate.replace("\u201c", '"').replace("\u201d", '"')
    candidate = candidate.replace("\u2018", "'").replace("\u2019", "'")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def normalize_response(parsed: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    attrs = parsed.get("attributes")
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


def prompt_text_for(mode: str, descriptions: list[str]) -> str:
    prompt_text = ATTRIBUTE_EXTRACTION_PROMPT.format(max_n_drw=MAX_N_DRW)
    if mode == "query":
        desc_text = f"Description Text (each description corresponds to the image at the same index) : {descriptions}"
    else:
        desc_text = f"Description: {descriptions}"
    return prompt_text, desc_text


def build_patent_request(index: int, appnum: str, drawings: list[str], descriptions: list[str], rejection: str, mode: str) -> PatentRequest:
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
            request=None,
            request_bytes=0,
            failure_entry={"category": "", "attributes": {"empty": "no drawings"}},
        )

    prompt_text, desc_text = prompt_text_for(mode, descriptions)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for b64 in valid_b64:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                },
            }
        )
    content.append({"type": "text", "text": desc_text})

    request = {
        "custom_id": make_custom_id(rejection, mode, index, appnum),
        "params": {
            "model": MODEL_ID,
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content}],
        },
    }
    request_bytes = len(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return PatentRequest(index=index, appnum=appnum, request=request, request_bytes=request_bytes, failure_entry=None)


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
        "x-api-key": api_key,
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
    }


async def post_json(session: httpx.AsyncClient, url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = await session.post(url, headers=headers(api_key), json=payload)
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


async def get_jsonl_lines(session: httpx.AsyncClient, url: str, api_key: str) -> list[dict[str, Any]]:
    resp = await session.get(url, headers=headers(api_key))
    text = resp.text
    if resp.status_code >= 400:
        raise RuntimeError(f"GET {url} failed {resp.status_code}: {text[:500]}")
    lines = []
    for raw in text.splitlines():
        raw = raw.strip()
        if raw:
            lines.append(json.loads(raw))
    return lines


def init_state(rejection: str, mode: str, appnums: list[str], out_path: Path) -> dict[str, Any]:
    return {
        "rejection": rejection,
        "mode": mode,
        "model": MODEL_ID,
        "created_at": time.time(),
        "output_cache_path": str(out_path),
        "appnums": appnums,
        "max_n_drw": MAX_N_DRW,
        "max_tokens": MAX_TOKENS,
        "submitted_batches": [],
        "skipped_failures": {},
    }


def pending_undownloaded_batches(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [b for b in state.get("submitted_batches", []) if not b.get("downloaded", False)]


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

    current_requests: list[dict[str, Any]] = []
    current_bytes = len(b'{"requests":[]}')
    current_indices: list[int] = []
    submitted = 0

    def flushable(extra_bytes: int) -> bool:
        return (
            current_requests
            and (
                len(current_requests) >= MAX_REQUESTS_PER_BATCH
                or current_bytes + extra_bytes > max_batch_bytes
            )
        )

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
                response = await post_json(
                    session,
                    f"{API_BASE}/messages/batches",
                    api_key,
                    {"requests": current_requests},
                )
                state["submitted_batches"].append(
                    {
                        "batch_id": response["id"],
                        "request_count": len(current_requests),
                        "approx_bytes": current_bytes,
                        "index_start": min(current_indices),
                        "index_end": max(current_indices),
                        "submitted_at": time.time(),
                        "downloaded": False,
                        "last_status": response,
                    }
                )
                submitted += len(current_requests)
                print(
                    f"[{rejection}/{mode}] submitted batch {response['id']} "
                    f"({len(current_requests)} req, ~{current_bytes/1024/1024:.1f} MB, submitted={submitted})",
                    flush=True,
                )
                save_state(manifest_path, state)
                current_requests = []
                current_bytes = len(b'{"requests":[]}')
                current_indices = []

            current_requests.append(patent_req.request)
            current_indices.append(patent_req.index)
            current_bytes += patent_req.request_bytes

    if current_requests:
        response = await post_json(
            session,
            f"{API_BASE}/messages/batches",
            api_key,
            {"requests": current_requests},
        )
        state["submitted_batches"].append(
            {
                "batch_id": response["id"],
                "request_count": len(current_requests),
                "approx_bytes": current_bytes,
                "index_start": min(current_indices),
                "index_end": max(current_indices),
                "submitted_at": time.time(),
                "downloaded": False,
                "last_status": response,
            }
        )
        submitted += len(current_requests)
        print(
            f"[{rejection}/{mode}] submitted batch {response['id']} "
            f"({len(current_requests)} req, ~{current_bytes/1024/1024:.1f} MB, submitted={submitted})",
            flush=True,
        )
        save_state(manifest_path, state)


async def refresh_split_status(session: httpx.AsyncClient, api_key: str, rejection: str, mode: str) -> dict[str, Any] | None:
    manifest_path = state_path(rejection, mode)
    state = load_state(manifest_path)
    if state is None:
        print(f"[{rejection}/{mode}] no state file")
        return None

    total = {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}
    ended = 0
    for batch in state.get("submitted_batches", []):
        status = await get_json(session, f"{API_BASE}/messages/batches/{batch['batch_id']}", api_key)
        batch["last_status"] = status
        counts = status.get("request_counts", {})
        for key in total:
            total[key] += int(counts.get(key, 0))
        if status.get("processing_status") == "ended":
            ended += 1
    save_state(manifest_path, state)
    print(
        f"[{rejection}/{mode}] batches={len(state.get('submitted_batches', []))} "
        f"ended={ended} processing={total['processing']} succeeded={total['succeeded']} "
        f"errored={total['errored']} canceled={total['canceled']} expired={total['expired']}",
        flush=True,
    )
    return state


def extract_text_from_message(message: dict[str, Any]) -> str:
    texts = []
    for block in message.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(block.get("text", ""))
    return "\n".join(texts).strip()


def usage_from_message(message: dict[str, Any]) -> tuple[int, int]:
    usage = message.get("usage", {})
    return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)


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
        status = batch.get("last_status")
        if not status or status.get("processing_status") != "ended":
            continue
        results_url = status.get("results_url") or f"{API_BASE}/messages/batches/{batch['batch_id']}/results"
        rows = await get_jsonl_lines(session, results_url, api_key)
        print(f"[{rejection}/{mode}] downloading {batch['batch_id']} rows={len(rows)}", flush=True)
        for row in rows:
            custom_id = row.get("custom_id") or row.get("id")
            if not custom_id:
                continue
            _, _, idx, appnum = parse_custom_id(custom_id)
            result = row.get("result", {})
            result_type = result.get("type", "unknown")
            if result_type == "succeeded":
                message = result.get("message", {})
                text = extract_text_from_message(message)
                normalized = normalize_response(parse_response_json(text))
                if normalized is None:
                    normalized = failure_placeholder("parse_failed")
                in_tok, out_tok = usage_from_message(message)
                cache["attribute_texts"][idx] = normalized
                cache["appnums"][idx] = appnum
                cache["api_cost"][idx] = {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "result_type": result_type,
                    "batch_id": batch["batch_id"],
                    "custom_id": custom_id,
                }
            else:
                error = result.get("error", {})
                detail = error.get("message", "") if isinstance(error, dict) else str(error)
                cache["attribute_texts"][idx] = failure_placeholder(result_type, detail)
                cache["appnums"][idx] = appnum
                cache["api_cost"][idx] = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "result_type": result_type,
                    "batch_id": batch["batch_id"],
                    "custom_id": custom_id,
                    "error": detail,
                }

        batch["downloaded"] = True
        save_state(manifest_path, state)
        save_pickle(out_path, cache)

    total_in = 0
    total_out = 0
    batch_ids = []
    for entry in cache.get("api_cost", []):
        if isinstance(entry, dict):
            total_in += int(entry.get("input_tokens", 0) or 0)
            total_out += int(entry.get("output_tokens", 0) or 0)
            if entry.get("batch_id"):
                batch_ids.append(entry["batch_id"])
    cache["model"] = MODEL_ID
    cache["total_input_tokens"] = total_in
    cache["total_output_tokens"] = total_out
    cache["total_cost_usd"] = total_in * BATCH_INPUT_PRICE + total_out * BATCH_OUTPUT_PRICE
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
                if status.get("processing_status") != "ended":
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
    parser.add_argument("--max-batch-bytes-mb", type=int, default=128)
    parser.add_argument("--prep-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Submit at most N unresolved items per split")
    args = parser.parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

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
