# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""The metadata-only candidate path used by the writer; no model SDK import."""
import calendar
import copy
from datetime import date
import hashlib
from urllib.parse import urlparse

from utils.formal_sources import FormalAbstractReader
from utils.paper_metadata import (build_paper_record, identifiers_for, identities_conflict,
                                  signed_unit_conflict, identity_key, merge_paper_records)
from utils.scholar_utils import s2_resolve_paper, parse_cutoff


def _source_date_bounds(source):
    """A verified month is an interval, never an invented first-of-month day."""
    if not isinstance(source.get("publication_date"), str):
        return None, "source_date_unknown"
    try:
        parts = [int(x) for x in source["publication_date"].split("-")]
        year = int(source["year"])
        if parts[0] != year:
            return None, "source_date_conflict"
        if len(parts) == 1:
            first, last = date(year, 1, 1), date(year, 12, 31)
        elif len(parts) == 2:
            first = date(year, parts[1], 1)
            last = date(year, parts[1], calendar.monthrange(year, parts[1])[1])
        elif len(parts) == 3:
            first = last = date(*parts)
        else:
            return None, "source_date_unknown"
    except (KeyError, TypeError, ValueError):
        return None, "source_date_unknown"
    return (first, last), None


def _source_date_status(source, cutoff):
    bounds, error = _source_date_bounds(source)
    if error:
        return error
    first, last = bounds
    try:
        boundary = parse_cutoff(cutoff)
    except (TypeError, ValueError):
        return "source_date_unknown"
    if boundary is None or last <= boundary:
        return "allowed"
    return "date_filtered" if first > boundary else "date_unknown"


def _valid_source_url(value):
    if not isinstance(value, str) or any(character.isspace() for character in value):
        return False
    try:
        parsed = urlparse(value)
        # Accessing port also rejects malformed/out-of-range port numbers.
        _ = parsed.port
        return bool(parsed.scheme in {"http", "https"} and parsed.hostname
                    and parsed.username is None and parsed.password is None)
    except ValueError:
        return False


def _provided_formal_record(candidate, sources, cutoff, section, s2_status):
    """Only already-verified, supplied formal sources can replace an unavailable index."""
    known = identifiers_for(candidate)
    attempts, accepted, verified_dates = [], [], []
    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            attempts.append({"source_index": index, "status": "invalid_source_record"})
            continue
        verification = source.get("verification") or {}
        provenance = source.get("abstract_source") or source.get("metadata_source") or {}
        required = ("source", "identifiers", "title", "authors", "publication_date")
        if not isinstance(verification, dict) or not isinstance(provenance, dict):
            attempts.append({"source_index": index, "status": "invalid_source_record"})
            continue
        evidence = verification.get("evidence") or {}
        status = None
        if (not isinstance(evidence, dict) or not all(verification.get(key) is True for key in required)
                or not evidence.get("source_url") or not evidence.get("locator")):
            status = "source_not_verified"
        elif (provenance.get("source_type") not in {"formal_abstract", "formal_record"}
              or not _valid_source_url(provenance.get("source_url"))
              or evidence["source_url"] != provenance["source_url"]):
            status = "not_a_formal_source"
        elif (not isinstance(source.get("title"), str) or not source["title"]
              or not isinstance(source.get("authors"), list) or not source["authors"]
              or not all(isinstance(name, str) and name.strip() for name in source["authors"])
              or not isinstance(source.get("journal"), str) or not source["journal"]
              or source.get("year") is None
              or (source.get("abstract") is not None and not isinstance(source["abstract"], str))):
            status = "incomplete_formal_metadata"
        ids = {key: value for key, value in identifiers_for(source).items()
               if key in {"doi", "pmid", "pmcid"}}
        common = known.keys() & ids.keys()
        if status is None and (not common or identities_conflict(known, ids)):
            status = "source_identity_conflict"
        if status is None:
            conflict = signed_unit_conflict(candidate.get("title"), candidate.get("authors"),
                                             source["title"], source["authors"])
            status = "source_" + conflict if conflict else None
        if status is None and candidate.get("year") is not None:
            try:
                if int(candidate["year"]) != int(source["year"]):
                    status = "candidate_year_conflict"
            except (ValueError, TypeError):
                status = "source_date_unknown"
        if status is None:
            date_status = _source_date_status(source, cutoff)
            bounds, error = _source_date_bounds(source)
            if not error:
                verified_dates.append({**copy.deepcopy(provenance), "verification": copy.deepcopy(verification),
                                       "publication_date": source["publication_date"], "year": source["year"],
                                       "cutoff_status": date_status})
            status = date_status if date_status != "allowed" else None
        if status:
            attempts.append({"source_index": index, "status": status})
            continue
        # No Semantic Scholar identifier is constructed or inferred from this path.
        paper = {"title": source["title"], "authors": [{"name": name} for name in source["authors"]],
                 "year": int(source["year"]), "externalIds": ids, "abstract": "",
                 "url": provenance["source_url"], "venue": source["journal"],
                 "journal": {"name": source["journal"], "volume": source.get("volume"), "pages": source.get("pages")}}
        key = "Formal" + str(paper["year"]) + "_" + hashlib.sha256(identity_key(paper).encode()).hexdigest()[:16]
        # Keep unconfirmed candidate IDs/URLs in the diagnostic, not in the formal record.
        record = build_paper_record(paper, {}, section, key, "verified_formal_source", [source])
        record["identifiers"] = ids
        record["publication_date"] = source["publication_date"]
        record["metadata_source"] = {"source_type": "formal_publication", "provider": provenance.get("provider"),
                                     "source_url": provenance["source_url"], "verification": copy.deepcopy(verification),
                                     "source_identity_note": source.get("source_identity_note")}
        record["provider_status"] = {"semantic_scholar": s2_status}
        if not record["abstract"]:
            record["pending_reason"] = "verified_source_missing_abstract"
        attempts.append({"source_index": index, "status": "verified_formal_source", "identifiers": ids})
        accepted.append(record)
    # Compare the same publication-date field across supplied records before merging.
    # Compatible month/day evidence can refine precision; contradictory dates cannot.
    verified_intervals = [_source_date_bounds(item)[0] for item in verified_dates]
    if verified_intervals and max(bounds[0] for bounds in verified_intervals) > min(bounds[1] for bounds in verified_intervals):
        attempts.append({"status": "conflicting_formal_publication_dates",
                         "publication_dates": [item["publication_date"] for item in verified_dates]})
        return None, attempts
    if not accepted:
        return None, attempts
    intervals = [_source_date_bounds(item)[0] for item in accepted]
    most_precise = min(zip(accepted, intervals), key=lambda item: (item[1][1] - item[1][0]).days)[0]
    date_value, date_provenance = most_precise["publication_date"], copy.deepcopy(most_precise["metadata_source"])
    record = accepted[0]
    for other in accepted[1:]:
        record, status = merge_paper_records(record, other)
        if "conflict" in status:
            attempts.append({"status": "ambiguous_formal_sources"})
            return None, attempts
    record["publication_date"], record["metadata_source"] = date_value, date_provenance
    if len(verified_dates) > 1:
        record["metadata_source"]["supporting_sources"] = verified_dates
    return record, attempts


def resolve_candidate(candidate, cutoff_date=None, *, session=None,
                      formal_reader=None, source_records=(), section="Introduction"):
    urls = list(candidate.get("source_urls") or [])
    if candidate.get("url"):
        urls.append(candidate["url"])
    result = s2_resolve_paper(candidate.get("title", ""), candidate.get("year"), cutoff_date,
                            identifiers=candidate, source_urls=urls,
                            authors=candidate.get("authors"), session=session)
    diagnostic = {"candidate": candidate, "section": section, "status": result.status,
                  "match_method": result.method, "attempts": result.attempts,
                  "provider_status": {"semantic_scholar": result.status}}
    paper, date_source = result.paper, None
    if result.status != "matched":
        diagnostic["returned_record"] = result.paper
        if (result.status in {"api_error", "no_results", "title_mismatch"}
                or (result.status == "date_unknown" and result.paper is not None
                    and not result.paper.get("publicationDate"))):
            record, attempts = _provided_formal_record(candidate, source_records, cutoff_date, section, result.status)
            diagnostic["provided_source_attempts"] = attempts
            if record:
                if result.status == "date_unknown":
                    conflict = signed_unit_conflict(
                        result.paper["title"], [a["name"] for a in result.paper.get("authors", [])],
                        record["title"], record["authors"])
                    if identities_conflict(identifiers_for(result.paper), record["identifiers"]):
                        conflict = "identity_conflict"
                    if result.paper.get("year") is not None and int(result.paper["year"]) != record["year"]:
                        conflict = "date_conflict"
                    if conflict:
                        attempts.append({"status": "resolved_record_" + conflict})
                        diagnostic["reading_status"] = "pending_metadata"
                        return None, diagnostic
                    paper, date_source = copy.deepcopy(result.paper), record
                    paper["publicationDate"] = record["publication_date"]
                    diagnostic.update(provider_fallback_status="verified_publication_date",
                                      original_provider_publication_date=result.paper.get("publicationDate"),
                                      publication_date=record["publication_date"])
                else:
                    record["found_in_sections"] = [section]
                    diagnostic.update(provider_fallback_status="verified_formal_source",
                                      reading_status=record["reading_status"], identifiers=record["identifiers"])
                    return record, diagnostic
        if date_source is None:
            diagnostic["reading_status"] = "pending_metadata"
            return None, diagnostic
    key = "Paper" + str(paper.get("year") or "") + "_" + paper["paperId"]
    sources = list(source_records)
    record = build_paper_record(paper, candidate, section, key, result.method, sources)
    if not record["abstract"]:
        official = (formal_reader or FormalAbstractReader(session=session)).resolve(paper)
        diagnostic["formal_fallback_status"] = official.status
        diagnostic["formal_fallback_attempts"] = official.attempts
        if official.record:
            sources.append(official.record)
            record = build_paper_record(paper, candidate, section, key, result.method, sources)
        if not record["abstract"]:
            record["pending_reason"] = official.status
    record["provider_status"] = diagnostic["provider_status"]
    if date_source is not None:
        record["metadata_source"] = date_source["metadata_source"]
        record["metadata_source"].update(fields=["publication_date"],
                                          original_provider_publication_date=result.paper.get("publicationDate"))
    record["found_in_sections"] = [section]
    diagnostic.update(reading_status=record["reading_status"], identifiers=record["identifiers"],
                      source_handoff_diagnostics=record["source_handoff_diagnostics"])
    return record, diagnostic
