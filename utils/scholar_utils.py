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
import re
import requests
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from typing import List, Dict, Union, Optional
from thefuzz import fuzz  # type: ignore
import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from dotenv import dotenv_values, load_dotenv  # type: ignore
from utils.llm_adapters import BackendError

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
_arxiv_lock = threading.Lock()
_last_arxiv_request: float | None = None


# --- SEMANTIC SCHOLAR UTILS ---

class ScholarlySearchError(BackendError):
    """A scholarly search could not be completed."""


class CitationResolutionError(ScholarlySearchError):
    """A single citation lacks verified identity or usable evidence."""


def _search_request(url: str, params: dict, headers: dict, provider: str) -> dict:
    for attempt in range(4):
        try:
            response = requests.get(
                url, headers=headers, params=params,
                timeout=10,
            )
        except requests.RequestException:
            raise ScholarlySearchError(f"{provider} discovery request failed.") from None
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
            raise ScholarlySearchError(f"{provider} rate limit requires a retry later (HTTP 429).")
        time.sleep(delay)
    if response.status_code != 200:
        raise ScholarlySearchError(
            f"{provider} discovery failed (HTTP {response.status_code})."
        )
    try:
        data = response.json()
    except ValueError:
        raise ScholarlySearchError(f"{provider} returned invalid JSON.") from None
    if not isinstance(data, dict):
        raise ScholarlySearchError(f"{provider} returned an invalid result.")
    return data


def search_scholarly_papers(
    query: str, limit: int = 10, *, api_key: str | None = None
) -> list[dict]:
    if not query.strip() or not 1 <= limit <= 100:
        raise ScholarlySearchError("A nonempty search and a valid result limit are required.")
    key = S2_API_KEY if api_key is None else api_key
    headers = {"X-API-KEY": key} if key else {}
    data = _search_request(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        {"query": query, "limit": limit,
         "fields": "paperId,url,title,authors,venue,year,abstract,citationCount,journal,publicationDate"},
        headers, "Semantic Scholar",
    )
    if not isinstance(data.get("data"), list):
        raise ScholarlySearchError("Semantic Scholar returned an invalid result.")
    if any(not isinstance(item, dict) for item in data["data"]):
        raise ScholarlySearchError("Semantic Scholar returned an invalid paper record.")
    return data["data"]


def _openalex_abstract(index) -> str | None:
    if index is None:
        return None
    if not isinstance(index, dict):
        raise ScholarlySearchError("OpenAlex returned an invalid abstract index.")
    words = {}
    for word, positions in index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            raise ScholarlySearchError("OpenAlex returned an invalid abstract index.")
        for position in positions:
            if isinstance(position, bool) or not isinstance(position, int) or position < 0 or position in words:
                raise ScholarlySearchError("OpenAlex returned an invalid abstract index.")
            words[position] = word
    if sorted(words) != list(range(len(words))):
        raise ScholarlySearchError("OpenAlex returned an invalid abstract index.")
    return " ".join(words[position] for position in range(len(words))) or None


def search_openalex_papers(query: str, limit: int = 10, *, api_key: str | None = None) -> list[dict]:
    if not query.strip() or not 1 <= limit <= 100:
        raise ScholarlySearchError("A nonempty search and a valid result limit are required.")
    if api_key is None:
        api_key = (
            os.environ["OPENALEX_API_KEY"] if "OPENALEX_API_KEY" in os.environ
            else dotenv_values(os.path.join(cur_dir, "../.env")).get("OPENALEX_API_KEY")
        )
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = _search_request(
        "https://api.openalex.org/works",
        {"search": query, "per-page": limit,
         "select": "id,doi,title,authorships,publication_date,publication_year,primary_location,locations,biblio,abstract_inverted_index,cited_by_count"},
        headers, "OpenAlex",
    )
    works = data.get("results")
    if not isinstance(works, list) or any(not isinstance(work, dict) for work in works):
        raise ScholarlySearchError("OpenAlex returned an invalid result.")
    records = []
    for work in works:
        authorships = work.get("authorships") or []
        if not isinstance(authorships, list) or any(not isinstance(author, dict) for author in authorships):
            raise ScholarlySearchError("OpenAlex returned invalid authors.")
        authors = []
        for authorship in authorships:
            author = authorship.get("author") or {}
            if not isinstance(author, dict):
                raise ScholarlySearchError("OpenAlex returned invalid authors.")
            name = author.get("display_name")
            if isinstance(name, str) and name.strip():
                authors.append({"name": name})
        location = work.get("primary_location") or {}
        if not isinstance(location, dict):
            raise ScholarlySearchError("OpenAlex returned invalid publication metadata.")
        source = location.get("source") or {}
        biblio = work.get("biblio") or {}
        if not isinstance(source, dict) or not isinstance(biblio, dict):
            raise ScholarlySearchError("OpenAlex returned invalid publication metadata.")
        venue = source.get("display_name") or ""
        locations = work.get("locations") or []
        if not isinstance(locations, list) or any(not isinstance(item, dict) for item in locations):
            raise ScholarlySearchError("OpenAlex returned invalid publication locations.")
        first_page = biblio.get("first_page")
        last_page = biblio.get("last_page")
        pages = f"{first_page}-{last_page}" if first_page and last_page and first_page != last_page else first_page
        records.append({
            "paperId": work.get("id"), "url": work.get("doi") or work.get("id"),
            "title": work.get("title"), "year": work.get("publication_year"),
            "publicationDate": work.get("publication_date"), "authors": authors,
            "abstract": _openalex_abstract(work.get("abstract_inverted_index")),
            "venue": venue, "journal": {"name": venue, "volume": biblio.get("volume"), "pages": pages},
            "citationCount": work.get("cited_by_count"),
            **({"locations": locations} if locations else {}),
        })
    return records


def _linked_arxiv_ids(locations: list) -> set[str]:
    identifiers = set()
    for location in locations:
        for field in ("landing_page_url", "pdf_url"):
            url = location.get(field)
            if not isinstance(url, str):
                continue
            try:
                parsed = urlsplit(url)
                if (
                    parsed.scheme not in ("http", "https")
                    or parsed.hostname not in ("arxiv.org", "www.arxiv.org")
                    or parsed.username is not None or parsed.password is not None
                    or parsed.port is not None
                ):
                    continue
            except ValueError:
                continue
            match = re.fullmatch(
                r"/(?:abs|pdf)/((?:[0-9]{4}\.[0-9]{4,5}|[a-z][a-z.-]*/[0-9]{7}))(?:v[1-9][0-9]*)?(?:\.pdf)?",
                parsed.path, re.IGNORECASE,
            )
            if match:
                identifiers.add(match.group(1).lower())
    return identifiers


def _normalize_arxiv_metadata(value: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", value).casefold() if char.isalnum())


def fetch_openalex_arxiv_abstract(record: dict, cutoff_date: str) -> tuple[str, str]:
    locations = record.get("locations") or []
    if not isinstance(locations, list) or any(not isinstance(item, dict) for item in locations):
        raise ScholarlySearchError("OpenAlex returned invalid publication locations.")
    identifiers = _linked_arxiv_ids(locations)
    if len(identifiers) != 1:
        raise CitationResolutionError("The required OpenAlex citation has no unique linked arXiv ID.")
    identifier = next(iter(identifiers)) + "v1"
    global _last_arxiv_request
    with _arxiv_lock:
        if _last_arxiv_request is not None:
            delay = 3.0 - (time.monotonic() - _last_arxiv_request)
            if delay > 0:
                time.sleep(delay)
        _last_arxiv_request = time.monotonic()
        try:
            response = requests.get(
                "https://export.arxiv.org/api/query", params={"id_list": identifier, "max_results": 1},
                timeout=10, allow_redirects=False,
            )
        except requests.RequestException:
            raise ScholarlySearchError("arXiv abstract request failed.") from None
    if response.status_code in (404, 410):
        raise CitationResolutionError("The linked arXiv evidence is unavailable.")
    if response.status_code != 200:
        raise ScholarlySearchError(f"arXiv abstract request failed (HTTP {response.status_code}).")
    if len(response.content) > 1024 * 1024 or b"<!DOCTYPE" in response.content.upper():
        raise ScholarlySearchError("arXiv returned an invalid response.")
    try:
        feed = ET.fromstring(response.content)
    except ET.ParseError:
        raise ScholarlySearchError("arXiv returned invalid XML.") from None
    atom = "{http://www.w3.org/2005/Atom}"
    entries = feed.findall(f"{atom}entry")
    if len(entries) != 1:
        raise CitationResolutionError("arXiv did not return a unique paper.")
    entry = entries[0]
    entry_id = entry.findtext(f"{atom}id") or ""
    if not re.fullmatch(r"https?://(?:www\.)?arxiv\.org/abs/" + re.escape(identifier), entry_id, re.IGNORECASE):
        raise CitationResolutionError("arXiv returned a different paper version.")
    title = record.get("title")
    arxiv_title = entry.findtext(f"{atom}title") or ""
    if not isinstance(title, str) or not _normalize_arxiv_metadata(title) or _normalize_arxiv_metadata(title) != _normalize_arxiv_metadata(arxiv_title):
        raise CitationResolutionError("arXiv title does not match the OpenAlex citation.")
    authors = record.get("authors")
    if not isinstance(authors, list):
        raise ScholarlySearchError("OpenAlex returned invalid authors.")
    names = {
        _normalize_arxiv_metadata(author["name"])
        for author in authors
        if isinstance(author, dict) and isinstance(author.get("name"), str)
        and _normalize_arxiv_metadata(author["name"])
    }
    arxiv_names = {
        _normalize_arxiv_metadata(name)
        for author in entry.findall(f"{atom}author")
        if (name := author.findtext(f"{atom}name")) and _normalize_arxiv_metadata(name)
    }
    if not names.intersection(arxiv_names):
        raise CitationResolutionError("arXiv authors do not match the OpenAlex citation.")
    try:
        cutoff = datetime.datetime.strptime(cutoff_date, "%Y-%m").date()
        dates = [
            datetime.datetime.fromisoformat((entry.findtext(f"{atom}{field}") or "").replace("Z", "+00:00"))
            for field in ("published", "updated")
        ]
    except ValueError:
        raise ScholarlySearchError("arXiv returned an invalid publication date.") from None
    if any(value.tzinfo is None or value.utcoffset() is None for value in dates):
        raise ScholarlySearchError("arXiv returned an invalid publication date.")
    if any(value.astimezone(datetime.timezone.utc).date() >= cutoff for value in dates):
        raise CitationResolutionError("The arXiv version is not verified before the research cutoff.")
    abstract = " ".join((entry.findtext(f"{atom}summary") or "").split())
    if not abstract:
        raise CitationResolutionError("arXiv returned no abstract for the required citation.")
    return abstract, f"https://arxiv.org/abs/{identifier}"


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
