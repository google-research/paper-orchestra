# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Semantic Scholar resolution retaining identity constraints and outcomes."""
import calendar
import datetime
import os
from dataclasses import dataclass, field
from typing import Dict, Optional
from urllib.parse import quote

import requests
from dotenv import load_dotenv
from thefuzz import fuzz

from utils.paper_metadata import identifiers_for, identities_conflict, lookup_ids, signed_unit_conflict

load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
S2_BASE = "https://api.semanticscholar.org/graph/v1/paper"
S2_FIELDS = "title,authors,venue,year,abstract,citationCount,journal,publicationDate,externalIds,url,openAccessPdf"


@dataclass
class PaperLookupResult:
    status: str
    paper: Optional[Dict] = None
    method: Optional[str] = None
    attempts: list = field(default_factory=list)


def parse_cutoff(value):
    """Inclusive end of an explicitly supplied day, month, or year."""
    if not value:
        return None
    parts = str(value).split("-")
    if len(parts) == 1:
        return datetime.date(int(parts[0]), 12, 31)
    if len(parts) == 2:
        year, month = map(int, parts)
        return datetime.date(year, month, calendar.monthrange(year, month)[1])
    if len(parts) == 3:
        return datetime.date.fromisoformat(value)
    raise ValueError("cutoff_date must be YYYY, YYYY-MM, or YYYY-MM-DD")


def publication_status(paper, cutoff):
    if cutoff is None:
        return "allowed"
    try:
        if paper.get("publicationDate"):
            published = datetime.date.fromisoformat(paper["publicationDate"])
            return "allowed" if published <= cutoff else "date_filtered"
        if paper.get("year"):
            year = int(paper["year"])
            if year < cutoff.year:
                return "allowed"
            if year > cutoff.year:
                return "date_filtered"
            return "allowed" if (cutoff.month, cutoff.day) == (12, 31) else "date_unknown"
    except (ValueError, TypeError):
        pass
    return "date_unknown"


def candidate_conflict(title, authors, paper):
    conflict = signed_unit_conflict(title, authors, paper["title"],
                                    [a["name"] for a in paper.get("authors", []) if a.get("name")])
    return "candidate_" + conflict if conflict else None


def s2_resolve_paper(title_query="", year_hint=None, cutoff_date=None, identifiers=None,
                     source_urls=None, authors=None, *, session=None, search_limit=3):
    """IDs first; title fallback cannot contradict supplied IDs or signed units.

    No hidden retries, cutoff widening, or conversion of API errors to no-match.
    The original candidate should be retained by the caller with this receipt.
    """
    attempts = []
    try:
        cutoff = parse_cutoff(cutoff_date)
    except (ValueError, TypeError):
        return PaperLookupResult("invalid_cutoff", attempts=attempts)
    transport = session or requests
    known = identifiers_for(identifiers or {}, source_urls or [])
    headers = {"X-API-KEY": S2_API_KEY} if S2_API_KEY else {}

    def fetch(url, params, method):
        try:
            response = transport.get(url, headers=headers, params=params, timeout=5)
        except requests.RequestException as exc:
            attempts.append({"method": method, "status": "api_error", "error_type": type(exc).__name__})
            return None, "api_error"
        status = response.status_code
        if status == 404:
            attempts.append({"method": method, "status": "no_results", "http_status": status})
            return None, "no_results"
        if status != 200:
            attempts.append({"method": method, "status": "api_error", "http_status": status})
            return None, "api_error"
        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Expected an object")
        except (ValueError, TypeError):
            attempts.append({"method": method, "status": "invalid_response", "http_status": status})
            return None, "api_error"
        return data, None

    for paper_id in lookup_ids(known, source_urls or []):
        method = paper_id.split(":", 1)[0] if ":" in paper_id else "S2"
        paper, error = fetch(S2_BASE + "/" + quote(paper_id, safe=""), {"fields": S2_FIELDS}, method)
        if error == "api_error":
            return PaperLookupResult(error, attempts=attempts)
        if paper is None:
            continue
        if not paper.get("paperId") or not paper.get("title"):
            attempts.append({"method": method, "status": "invalid_response"})
            return PaperLookupResult("api_error", attempts=attempts)
        conflict = ("identity_conflict" if identities_conflict(known, identifiers_for(paper))
                    else candidate_conflict(title_query, authors, paper))
        status = conflict or publication_status(paper, cutoff)
        attempts.append({"method": method, "status": status, "paper_id": paper["paperId"]})
        return PaperLookupResult("matched" if status == "allowed" else status, paper, method, attempts)

    if not title_query:
        return PaperLookupResult("no_results" if attempts else "missing_identity", attempts=attempts)
    data, error = fetch(S2_BASE + "/search", {
        "query": title_query, "limit": search_limit, "fields": S2_FIELDS,
    }, "title")
    if error:
        return PaperLookupResult(error, attempts=attempts)
    results = data.get("data")
    if not isinstance(results, list):
        attempts.append({"method": "title", "status": "invalid_response"})
        return PaperLookupResult("api_error", attempts=attempts)
    if not results:
        attempts.append({"method": "title", "status": "no_results"})
        return PaperLookupResult("no_results", attempts=attempts)
    best, best_score, excluded = None, 0, []
    for paper in results:
        if not isinstance(paper, dict) or not paper.get("title") or not paper.get("paperId"):
            continue
        score = fuzz.ratio(title_query.lower(), paper["title"].lower())
        if year_hint and paper.get("year") == year_hint:
            score += 10
        if score <= 70:
            continue
        status = ("identity_conflict" if identities_conflict(known, identifiers_for(paper))
                  else candidate_conflict(title_query, authors, paper)) or publication_status(paper, cutoff)
        if status != "allowed":
            excluded.append(status)
            continue
        if score > best_score:
            best, best_score = paper, score
    if best is not None:
        attempts.append({"method": "title", "status": "matched", "score": best_score, "paper_id": best["paperId"]})
        return PaperLookupResult("matched", best, "title", attempts)
    status = next((s for s in ["identity_conflict", "candidate_title_conflict", "candidate_author_conflict", "candidate_source_unit_conflict", "date_unknown", "date_filtered"]
                   if s in excluded), "title_mismatch")
    attempts.append({"method": "title", "status": status, "excluded": excluded})
    return PaperLookupResult(status, attempts=attempts)


def s2_title_search(title_query: str, year_hint: int = None, cutoff_date: str = None) -> Optional[Dict]:
    """Compatibility wrapper; new callers should inspect the structured receipt."""
    result = s2_resolve_paper(title_query, year_hint, cutoff_date)
    return result.paper if result.status == "matched" else None
