"""Talking to the FDIC's BankFind Suite API (free, no account needed).

Every request returns {"meta": {"total": N}, "data": [{"data": {...one row...}}, ...]}, up to 10,000 rows
at a time; longer results are fetched page by page with offset.
"""
import time

import requests

BASE = "https://api.fdic.gov/banks"
PAGE = 10000


def get(endpoint, filters="", fields="", sort_by="", sort_order="ASC", limit=PAGE, offset=0):
    params = {"limit": limit, "offset": offset, "format": "json"}
    if filters:
        params["filters"] = filters
    if fields:
        params["fields"] = fields
    if sort_by:
        params.update(sort_by=sort_by, sort_order=sort_order)
    for attempt in range(4):  # the API sometimes times out under load: wait and try again
        try:
            reply = requests.get(f"{BASE}/{endpoint}", params=params, timeout=120)
            if reply.status_code == 200:
                return reply.json()
            if reply.status_code < 500 and reply.status_code != 429:
                raise RuntimeError(f"FDIC API said {reply.status_code}: {reply.text[:300]}")
        except requests.RequestException:
            if attempt == 3:
                raise
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("The FDIC API didn't answer after 4 tries. Try again later.")


def rows(endpoint, **kwargs):
    """Every row of a query, fetching page by page."""
    out, offset = [], 0
    while True:
        reply = get(endpoint, offset=offset, **kwargs)
        batch = [item["data"] for item in reply.get("data", [])]
        out += batch
        total = reply.get("meta", {}).get("total", len(out))
        if not batch or len(out) >= total:
            return out
        offset += len(batch)


def download(url, path):
    reply = requests.get(url, timeout=120)
    reply.raise_for_status()
    path.write_bytes(reply.content)
    return len(reply.content)
