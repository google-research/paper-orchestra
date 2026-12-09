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
from email.utils import parsedate_to_datetime

from dotenv import load_dotenv  # type: ignore
from utils.llm_adapters import BackendError

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")


# --- SEMANTIC SCHOLAR UTILS ---

class ScholarlySearchError(BackendError):
    """A scholarly search could not be completed."""


def search_scholarly_papers(
    query: str, limit: int = 10, *, api_key: str | None = None
) -> list[dict]:
    if not query.strip() or not 1 <= limit <= 100:
        raise ScholarlySearchError("A nonempty search and a valid result limit are required.")
    key = S2_API_KEY if api_key is None else api_key
    headers = {"X-API-KEY": key} if key else {}
    for attempt in range(4):
        try:
            response = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                headers=headers,
                params={
                    "query": query,
                    "limit": limit,
                    "fields": "paperId,url,title,authors,venue,year,abstract,citationCount,journal,publicationDate",
                },
                timeout=10,
            )
        except requests.RequestException:
            raise ScholarlySearchError("Semantic Scholar discovery request failed.") from None
        if response.status_code != 429 or attempt == 3:
            break
        retry_after = response.headers.get("Retry-After")
        delay = 2 ** attempt
        if isinstance(retry_after, str):
            try:
                delay = int(retry_after)
            except ValueError:
                try:
                    retry_time = parsedate_to_datetime(retry_after)
                    delay = max(0, (retry_time - datetime.datetime.now(datetime.timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass
        if delay < 0 or delay > 30:
            raise ScholarlySearchError("Semantic Scholar rate limit requires a retry later (HTTP 429).")
        time.sleep(delay)
    if response.status_code != 200:
        raise ScholarlySearchError(
            f"Semantic Scholar discovery failed (HTTP {response.status_code})."
        )
    try:
        data = response.json()
    except ValueError:
        raise ScholarlySearchError("Semantic Scholar returned invalid JSON.") from None
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ScholarlySearchError("Semantic Scholar returned an invalid result.")
    if any(not isinstance(item, dict) for item in data["data"]):
        raise ScholarlySearchError("Semantic Scholar returned an invalid paper record.")
    return data["data"]


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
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

    try:
        rsp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            headers=headers,
            params={
                "query": title_query,
                "limit": 3,
                "fields": "title,authors,venue,year,abstract,citationCount,journal,publicationDate",
            },
            timeout=5,
        )
        if rsp.status_code != 200:
            return None
        results = rsp.json().get("data", [])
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
    except Exception as e:
        print(f"      ⚠️ S2 Error for '{title_query}': {e}")
        return None
