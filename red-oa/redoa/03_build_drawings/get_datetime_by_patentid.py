# %%
import json
import os
from typing import Optional

import requests

PV_ENDPOINT = "https://search.patentsview.org/api/v1/patent/"


def _normalize_patent_id(patent_id: str) -> str:
    pid = (patent_id or "").strip().upper()
    if not pid:
        raise ValueError("patent_id is empty.")
    # Extract digits only when a prefix/suffix is attached (e.g. USD1102089S1)
    if pid.startswith("US") and len(pid) > 2:
        pid = pid[2:]
    if pid.startswith("D"):
        digits = "".join(ch for ch in pid if ch.isdigit())
        if digits:
            return f"D{digits.lstrip('0') or '0'}"
    return pid

def get_patent_date_by_id(patent_id: str, *, api_key: Optional[str] = None) -> Optional[str]:
    """Return ISO date string (YYYY-MM-DD) for a given patent id."""
    key = api_key or os.getenv("patent_view_api_key")
    if not key:
        raise RuntimeError(
            "A PatentsView API key is required. Set the PATENTSVIEW_API_KEY environment variable or the api_key argument."
        )

    headers = {"X-Api-Key": key}
    normalized_id = _normalize_patent_id(patent_id)
    params = {
        "q": json.dumps({"patent_id": normalized_id}),
        "f": '["patent_id","patent_date","patent_type"]',
        "o": '{"size":1}'
    }
    r = requests.get(PV_ENDPOINT, params=params, headers=headers, timeout=20)
    try:
        r.raise_for_status()
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            raise RuntimeError(
                "PatentsView API key is invalid or unauthorized (HTTP 403)."
            ) from exc
        raise
    data = r.json()

    # Endpoint dictionary specifies "patents" as the response key.
    rows = data.get("patents") or data.get("results") or data.get("data") or []
    if not rows:
        return None
    rec = rows[0]
    return rec.get("patent_date")


if __name__ == "__main__":
    api_key = ""
    print(get_patent_date_by_id("D473238", api_key=api_key))