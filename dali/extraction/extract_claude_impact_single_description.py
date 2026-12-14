#!/usr/bin/env python3
"""Claude Sonnet 4.6 Batch extraction for IMPACT-style single descriptions.

The API prompt intentionally follows the IMPACT caption generation script:

    This is the image of {patent_title}. What is the shape of the image?What is the functionality of {patent_title}?

No JSON instruction is sent to the model. The raw response text is stored as the
single description. For downstream compatibility, the same text is also exposed
as a one-field `attribute_texts` record: {"attributes": {"description": raw}}.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import pickle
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

from dataset import OfficeActionDataset  # noqa: E402

API_BASE = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"
MODEL_ID = "claude-sonnet-4-6"
DATA_DIR = paths.BENCHMARK_DIR

CACHE_DIR = paths.PRELOAD_DIR / "claude_sonnet_4_6_impact_single_description_batch"
STATE_DIR = CACHE_DIR / "state"

MAX_N_DRW = 10
MAX_TOKENS = 1024
BATCH_INPUT_PRICE = 1.5 / 1_000_000
BATCH_OUTPUT_PRICE = 7.5 / 1_000_000
MAX_REQUESTS_PER_BATCH = 100_000
DEFAULT_MAX_BATCH_BYTES = 128 * 1024 * 1024
CUSTOM_ID_SEP = "__"

IMPACT_PROMPT_TEMPLATE = (
    "This is the image of {patent_title}. "
    "What is the shape of the image?What is the functionality of {patent_title}?"
)

CACHE_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class PatentRequest:
    index: int
    appnum: str
    request: dict[str, Any] | None
    request_bytes: int
    failure_description: str | None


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


def cache_path(rejection: str, mode: str) -> Path:
    return CACHE_DIR / f"{mode}_{rejection}_claude-sonnet-4-6_impact_single_description.pkl"


def state_path(rejection: str, mode: str) -> Path:
    return STATE_DIR / f"{mode}_{rejection}_claude-sonnet-4-6_impact_single_description_state.json"


def make_custom_id(rejection: str, mode: str, index: int, appnum: str) -> str:
    return CUSTOM_ID_SEP.join([rejection, mode, str(index), appnum])


def parse_custom_id(custom_id: str) -> tuple[str, str, int, str]:
    parts = custom_id.split(CUSTOM_ID_SEP, 3)
    if len(parts) != 4:
        raise ValueError(f"Malformed custom_id: {custom_id}")
    rejection, mode, index_s, appnum = parts
    return rejection, mode, int(index_s), appnum


def encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def dataset_caption_json_path(rejection: str, mode: str) -> Path:
    root = DATA_DIR / f"oa-{rejection}-pair"
    if mode == "query":
        return root / "query_patents" / "fig_captions_llm_results.json"
    return root / "target_candidate_pool_deeppatent2_20" / "fig_captions_llm_results.json"


def curated_title_map_path(mode: str) -> Path:
    if mode == "query":
        return paths.RESULTS_DIR / "query_title_maps.json"
    return paths.RESULTS_DIR / "candidate_title_maps.json"


def load_curated_titles(rejection: str, mode: str) -> dict[str, str]:
    path = curated_title_map_path(mode)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    records = data.get(rejection, {})
    titles: dict[str, str] = {}
    if not isinstance(records, dict):
        return titles
    for appnum, record in records.items():
        title = ""
        if isinstance(record, dict):
            title = str(record.get("title") or "").strip()
        elif isinstance(record, str):
            title = record.strip()
        if title:
            titles[str(appnum)] = title
    return titles


def load_titles(rejection: str, mode: str) -> dict[str, str]:
    curated_titles = load_curated_titles(rejection, mode)
    if curated_titles:
        return curated_titles

    path = dataset_caption_json_path(rejection, mode)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    titles: dict[str, str] = {}
    for appnum, record in data.items():
        if isinstance(record, dict):
            title = str(record.get("invention_title") or "").strip()
            if title:
                titles[str(appnum)] = title
    return titles


def patent_title_for(appnum: str, titles: dict[str, str]) -> tuple[str, bool]:
    title = titles.get(str(appnum), "").strip()
    if title:
        return title, False
    return "the design", True


def impact_prompt(patent_title: str) -> str:
    return IMPACT_PROMPT_TEMPLATE.format(patent_title=patent_title)


def load_patents(rejection: str, mode: str) -> list[tuple[str, list[str]]]:
    dataset = OfficeActionDataset(
        mode if mode == "query" else "target_candidate_pool",
        rejection_type=rejection,
        dataset_dir=str(DATA_DIR),
    )
    patents = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        patents.append((item["appnum"], item["drawings"][:MAX_N_DRW]))
    return patents


def description_to_attribute_record(description: str) -> dict[str, Any]:
    return {"category": "", "attributes": {"description": description}}


def default_cache_payload(appnums: list[str]) -> dict[str, Any]:
    n = len(appnums)
    return {
        "description_texts": [None] * n,
        "attribute_texts": [None] * n,
        "attribute_embedding": [],
        "api_cost": [{} for _ in range(n)],
        "appnums": appnums,
        "model": MODEL_ID,
        "prompt_source": "AI4Patents/IMPACT Caption generation/caption_gen.py",
        "prompt_template": IMPACT_PROMPT_TEMPLATE,
        "max_n_drw": MAX_N_DRW,
        "max_tokens": MAX_TOKENS,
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
        if len(cache.get("description_texts", [])) == len(appnums):
            cache.setdefault("attribute_texts", [None] * len(appnums))
            cache.setdefault("attribute_embedding", [])
            cache["prompt_template"] = IMPACT_PROMPT_TEMPLATE
            return cache
    cache = default_cache_payload(appnums)
    save_pickle(out_path, cache)
    return cache


def is_failed_description(text: Any) -> bool:
    if not isinstance(text, str):
        return True
    stripped = text.strip()
    return not stripped or stripped.startswith("[FAILED:")


def indices_to_submit(cache: dict[str, Any], retry_fails: bool) -> list[int]:
    descriptions = cache.get("description_texts", [])
    todo = []
    for idx, desc in enumerate(descriptions):
        if desc is None:
            todo.append(idx)
        elif retry_fails and is_failed_description(desc):
            todo.append(idx)
    return todo


def load_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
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
    return [json.loads(raw) for raw in text.splitlines() if raw.strip()]


def init_state(rejection: str, mode: str, appnums: list[str], out_path: Path) -> dict[str, Any]:
    return {
        "rejection": rejection,
        "mode": mode,
        "model": MODEL_ID,
        "prompt_source": "AI4Patents/IMPACT Caption generation/caption_gen.py",
        "prompt_template": IMPACT_PROMPT_TEMPLATE,
        "created_at": time.time(),
        "output_cache_path": str(out_path),
        "appnums": appnums,
        "max_n_drw": MAX_N_DRW,
        "max_tokens": MAX_TOKENS,
        "submitted_batches": [],
        "skipped_failures": {},
        "title_fallback_count": 0,
    }


def pending_undownloaded_batches(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [b for b in state.get("submitted_batches", []) if not b.get("downloaded", False)]


def build_patent_request(
    index: int,
    appnum: str,
    drawings: list[str],
    titles: dict[str, str],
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
        return PatentRequest(index, appnum, None, 0, "[FAILED: no drawings]")

    title, _ = patent_title_for(appnum, titles)
    prompt = impact_prompt(title)
    content: list[dict[str, Any]] = []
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
    content.append({"type": "text", "text": prompt})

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
    return PatentRequest(index, appnum, request, request_bytes, None)


def prepare_context(
    rejection: str,
    mode: str,
    retry_fails: bool,
    limit: int | None,
) -> tuple[Path, Path, dict[str, Any], list[tuple[str, list[str]]], dict[str, str], list[int], int]:
    out_path = cache_path(rejection, mode)
    manifest_path = state_path(rejection, mode)
    patents = load_patents(rejection, mode)
    appnums = [appnum for appnum, _ in patents]
    titles = load_titles(rejection, mode)
    cache = load_or_init_cache(out_path, appnums)
    todo_indices = indices_to_submit(cache, retry_fails)
    if limit is not None:
        todo_indices = todo_indices[:limit]

    fallback_count = sum(1 for idx in todo_indices if patent_title_for(patents[idx][0], titles)[1])
    return out_path, manifest_path, cache, patents, titles, todo_indices, fallback_count


def prepare_requests(
    rejection: str,
    mode: str,
    retry_fails: bool,
    limit: int | None,
    prep_workers: int,
) -> tuple[Path, Path, dict[str, Any], list[PatentRequest], int]:
    out_path, manifest_path, cache, patents, titles, todo_indices, fallback_count = prepare_context(
        rejection, mode, retry_fails, limit
    )
    with ThreadPoolExecutor(max_workers=prep_workers) as pool:
        requests = list(
            pool.map(
                lambda idx: build_patent_request(idx, patents[idx][0], patents[idx][1], titles, rejection, mode),
                todo_indices,
            )
        )
    return out_path, manifest_path, cache, requests, fallback_count


def summarize_dry_run(rejection: str, mode: str, requests: list[PatentRequest], fallback_count: int, max_batch_bytes: int) -> None:
    valid = [r for r in requests if r.request is not None]
    skipped = [r for r in requests if r.failure_description is not None]
    total_bytes = sum(r.request_bytes for r in valid)
    batches = 0
    cur = len(b'{"requests":[]}')
    cur_count = 0
    for req in valid:
        if cur > len(b'{"requests":[]}') and (
            cur + req.request_bytes > max_batch_bytes or cur_count >= MAX_REQUESTS_PER_BATCH
        ):
            batches += 1
            cur = len(b'{"requests":[]}')
            cur_count = 0
        cur += req.request_bytes
        cur_count += 1
    if cur > len(b'{"requests":[]}'):
        batches += 1
    print(
        f"[dry-run {rejection}/{mode}] submit={len(valid)} skipped_empty={len(skipped)} "
        f"title_fallback={fallback_count} approx_bytes={total_bytes/1024/1024:.1f}MB batches≈{batches}",
        flush=True,
    )


def summarize_dry_run_streaming(
    rejection: str,
    mode: str,
    patents: list[tuple[str, list[str]]],
    titles: dict[str, str],
    todo_indices: list[int],
    fallback_count: int,
    max_batch_bytes: int,
) -> None:
    valid = 0
    skipped = 0
    total_bytes = 0
    batches = 0
    cur = len(b'{"requests":[]}')
    cur_count = 0
    for idx in todo_indices:
        patent_req = build_patent_request(idx, patents[idx][0], patents[idx][1], titles, rejection, mode)
        if patent_req.failure_description is not None:
            skipped += 1
            continue
        valid += 1
        total_bytes += patent_req.request_bytes
        if cur > len(b'{"requests":[]}') and (
            cur + patent_req.request_bytes > max_batch_bytes or cur_count >= MAX_REQUESTS_PER_BATCH
        ):
            batches += 1
            cur = len(b'{"requests":[]}')
            cur_count = 0
        cur += patent_req.request_bytes
        cur_count += 1
    if cur > len(b'{"requests":[]}'):
        batches += 1
    print(
        f"[dry-run {rejection}/{mode}] submit={valid} skipped_empty={skipped} "
        f"title_fallback={fallback_count} approx_bytes={total_bytes/1024/1024:.1f}MB batches≈{batches}",
        flush=True,
    )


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
    out_path, manifest_path, cache, patents, titles, todo_indices, fallback_count = prepare_context(
        rejection, mode, retry_fails, limit
    )
    if not todo_indices:
        print(f"[{rejection}/{mode}] nothing to submit")
        return

    state = load_state(manifest_path)
    if state is None:
        state = init_state(rejection, mode, list(cache["appnums"]), out_path)
    elif pending_undownloaded_batches(state):
        raise RuntimeError(
            f"[{rejection}/{mode}] state has undownloaded batches; run status/download first: {manifest_path}"
        )
    state["title_fallback_count"] = int(state.get("title_fallback_count", 0)) + fallback_count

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

    for idx in todo_indices:
        patent_req = build_patent_request(idx, patents[idx][0], patents[idx][1], titles, rejection, mode)
        if patent_req.failure_description is not None:
            state["skipped_failures"][str(patent_req.index)] = {
                "appnum": patent_req.appnum,
                "description": patent_req.failure_description,
            }
            continue
        if patent_req.request_bytes > max_batch_bytes:
            raise RuntimeError(
                f"[{rejection}/{mode}] single request too large: index={patent_req.index} bytes={patent_req.request_bytes:,}"
            )
        if flushable(patent_req.request_bytes):
            response = await post_json(session, f"{API_BASE}/messages/batches", api_key, {"requests": current_requests})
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
            print(f"[{rejection}/{mode}] submitted {response['id']} ({len(current_requests)} req, submitted={submitted})", flush=True)
            save_state(manifest_path, state)
            current_requests = []
            current_bytes = len(b'{"requests":[]}')
            current_indices = []

        current_requests.append(patent_req.request)
        current_indices.append(patent_req.index)
        current_bytes += patent_req.request_bytes

    if current_requests:
        response = await post_json(session, f"{API_BASE}/messages/batches", api_key, {"requests": current_requests})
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
        print(f"[{rejection}/{mode}] submitted {response['id']} ({len(current_requests)} req, submitted={submitted})", flush=True)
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
        f"[{rejection}/{mode}] batches={len(state.get('submitted_batches', []))} ended={ended} "
        f"processing={total['processing']} succeeded={total['succeeded']} errored={total['errored']} "
        f"canceled={total['canceled']} expired={total['expired']}",
        flush=True,
    )
    return state


def extract_text_from_message(message: dict[str, Any]) -> str:
    texts = []
    for block in message.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text", "")))
    return "\n".join(texts).strip()


def usage_from_message(message: dict[str, Any]) -> tuple[int, int]:
    usage = message.get("usage", {})
    return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)


async def download_split_results(session: httpx.AsyncClient, api_key: str, rejection: str, mode: str) -> None:
    manifest_path = state_path(rejection, mode)
    state = load_state(manifest_path)
    if state is None:
        print(f"[{rejection}/{mode}] no state file")
        return

    out_path = Path(state["output_cache_path"])
    cache = load_or_init_cache(out_path, list(state["appnums"]))
    cache.setdefault("attribute_texts", [None] * len(cache["appnums"]))

    for idx_str, skipped in state.get("skipped_failures", {}).items():
        idx = int(idx_str)
        desc = skipped["description"]
        cache["description_texts"][idx] = desc
        cache["attribute_texts"][idx] = description_to_attribute_record(desc)
        cache["appnums"][idx] = skipped["appnum"]
        cache["api_cost"][idx] = {"input_tokens": 0, "output_tokens": 0, "result_type": "skipped_empty"}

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
                desc = extract_text_from_message(message)
                if not desc:
                    desc = "[FAILED: empty_response]"
                in_tok, out_tok = usage_from_message(message)
                cache["description_texts"][idx] = desc
                cache["attribute_texts"][idx] = description_to_attribute_record(desc)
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
                desc = f"[FAILED: {result_type}: {detail}]"
                cache["description_texts"][idx] = desc
                cache["attribute_texts"][idx] = description_to_attribute_record(desc)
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
    cache["prompt_source"] = "AI4Patents/IMPACT Caption generation/caption_gen.py"
    cache["prompt_template"] = IMPACT_PROMPT_TEMPLATE
    cache["total_input_tokens"] = total_in
    cache["total_output_tokens"] = total_out
    cache["total_cost_usd"] = total_in * BATCH_INPUT_PRICE + total_out * BATCH_OUTPUT_PRICE
    cache["batch_ids"] = sorted(set(batch_ids))
    save_pickle(out_path, cache)

    n_done = sum(1 for x in cache["description_texts"] if x is not None)
    n_fail = sum(1 for x in cache["description_texts"] if x is not None and is_failed_description(x))
    print(
        f"[{rejection}/{mode}] merged done={n_done}/{len(cache['description_texts'])} "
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
    parser.add_argument("--action", choices=["dry-run", "submit", "status", "download", "run"], default="dry-run")
    parser.add_argument("--splits", nargs="*", default=None, help="e.g. 103/query 102/query 103/target_candidate_pool")
    parser.add_argument("--poll-sec", type=int, default=300)
    parser.add_argument("--retry-fails", action="store_true")
    parser.add_argument("--max-batch-bytes-mb", type=int, default=128)
    parser.add_argument("--prep-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Submit at most N unresolved items per split")
    args = parser.parse_args()

    splits = parse_splits(args.splits)
    max_batch_bytes = args.max_batch_bytes_mb * 1024 * 1024

    if args.action == "dry-run":
        for rejection, mode in splits:
            _, _, _, patents, titles, todo_indices, fallback_count = prepare_context(
                rejection, mode, args.retry_fails, args.limit
            )
            summarize_dry_run_streaming(
                rejection,
                mode,
                patents,
                titles,
                todo_indices,
                fallback_count,
                max_batch_bytes,
            )
        return

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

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
