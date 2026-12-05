# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
import os
import requests
import time
from typing import List, Dict, Union, Optional
from thefuzz import fuzz  # type: ignore
import datetime

from dotenv import load_dotenv  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
print(f"Semantic Scholar API key: {'set' if S2_API_KEY else 'not set (unauthenticated, lower rate limits)'}")


# --- SEMANTIC SCHOLAR UTILS ---

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_MAX_RETRIES = 3
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class S2LookupError(Exception):
    """Semantic Scholar could not be queried (HTTP error, rate limit, network).

    Distinct from "no matching paper", for which s2_title_search returns None,
    so callers can tell a real miss apart from a lookup that never happened.
    """


def _s2_search_request(title_query: str, headers: Dict) -> requests.Response:
    """GET the search endpoint, retrying rate limits / server errors with backoff."""
    last_error = None
    for attempt in range(S2_MAX_RETRIES):
        try:
            rsp = requests.get(
                S2_SEARCH_URL,
                headers=headers,
                params={
                    "query": title_query,
                    "limit": 3,
                    "fields": "title,authors,venue,year,abstract,citationCount,journal,publicationDate",
                },
                timeout=10,
            )
        except requests.RequestException as e:
            last_error = f"{type(e).__name__}: {e}"
        else:
            if rsp.status_code == 200:
                return rsp
            last_error = f"HTTP {rsp.status_code}"
            if rsp.status_code not in _RETRYABLE_STATUS:
                break
            retry_after = rsp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                time.sleep(min(int(retry_after), 60))
                continue
        if attempt < S2_MAX_RETRIES - 1:
            time.sleep(2 ** (attempt + 1))
    raise S2LookupError(last_error or "unknown error")


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    """Find the best Semantic Scholar match for a paper title.

    Returns the matching paper dict, or None if no sufficiently close match
    published before ``cutoff_date`` exists. Raises S2LookupError if the API
    could not be queried, so the caller can report it instead of treating it
    as "paper not found".
    """
    headers = {"X-API-KEY": S2_API_KEY} if S2_API_KEY else {}

    def is_date_valid(p_date, p_year, cutoff_str):
        if not cutoff_str:
            return True
        try:
            c_year, c_month = map(int, cutoff_str.split("-"))
            cutoff_dt = datetime.datetime(c_year, c_month, 1)
            if p_date:
                try:
                    p_dt = datetime.datetime.strptime(p_date, "%Y-%m-%d")
                    return p_dt < cutoff_dt
                except ValueError:
                    pass
            if p_year:
                if p_year < c_year:
                    return True
                if p_year == c_year and c_month > 1:
                    return True
                return False
            return True
        except Exception:
            return True

    rsp = _s2_search_request(title_query, headers)
    try:
        results = rsp.json().get("data", [])
    except ValueError as e:
        raise S2LookupError(f"invalid JSON response: {e}") from e
    if not results:
        return None

    best_match = None
    highest_ratio = 0

    for r in results:
        if not r.get("title"):
            continue
        if not is_date_valid(r.get("publicationDate"), r.get("year"), cutoff_date):
            continue

        ratio = fuzz.ratio(title_query.lower(), r["title"].lower())
        if year_hint and r.get("year") == year_hint:
            ratio += 10

        if ratio > highest_ratio:
            highest_ratio = ratio
            best_match = r

    if highest_ratio > 70:
        return best_match
    return None
