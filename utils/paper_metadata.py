# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Pure metadata/provenance helpers, independent of LLM SDKs."""
import re
import copy
import json
from difflib import SequenceMatcher
from urllib.parse import unquote, urlparse


def identifiers_for(record, urls=()):
    """Normalize only supplied IDs or IDs encoded in known public URLs."""
    values = dict(record.get("externalIds") or {})
    values.update(record.get("identifiers") or {})
    values.update({k: v for k, v in record.items() if not isinstance(v, (dict, list))})
    out = {}
    aliases = {"doi": "doi", "pmid": "pmid", "pubmed": "pmid", "pmcid": "pmcid", "pubmedcentral": "pmcid",
               "s2_id": "s2_id", "s2id": "s2_id", "paperid": "s2_id", "corpusid": "corpus_id"}
    for key, value in values.items():
        if value is None or str(value).strip() == "":
            continue
        name = aliases.get(key.lower())
        value = str(value).strip()
        if name == "doi":
            if (urlparse(value).hostname or "").lower() in {"doi.org", "dx.doi.org"}:
                value = urlparse(value).path.lstrip("/")
            value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)\s*", "", unquote(value), flags=re.I).lower()
            if re.fullmatch(r"10\.\d{4,9}/\S+", value):
                out[name] = value
        elif name in ("pmid", "pmcid", "corpus_id"):
            value = re.sub(r"^(?:pmid:|pmcid:|corpusid:)", "", value, flags=re.I)
            value = re.sub(r"^pmc", "", value, flags=re.I)
            if value.isdigit():
                out[name] = value
        elif name == "s2_id" and re.fullmatch(r"[0-9a-fA-F]{40}", value):
            out[name] = value.lower()
    all_urls = list(urls) + list(record.get("source_urls") or []) + [record.get("url")]
    for url in all_urls:
        if not isinstance(url, str):
            continue
        parsed = urlparse(url)
        host, path = (parsed.hostname or "").lower(), unquote(parsed.path)
        extra = {}
        if host in ("doi.org", "dx.doi.org"):
            extra["doi"] = path.lstrip("/")
        elif host == "pubmed.ncbi.nlm.nih.gov" and path.strip("/").isdigit():
            extra["pmid"] = path.strip("/")
        elif host in ("pmc.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov"):
            match = re.search(r"/articles/PMC(\d+)", path, re.I)
            if match:
                extra["pmcid"] = match[1]
        elif host in ("semanticscholar.org", "www.semanticscholar.org"):
            match = re.search(r"/([a-fA-F0-9]{40})/?$", path)
            if match:
                extra["s2_id"] = match[1]
        for key, val in identifiers_for(extra).items() if extra else []:
            out.setdefault(key, val)
    return out


def identities_conflict(a, b):
    return any(a[key] != b[key] for key in a.keys() & b.keys())


def author_keys(names):
    """Compare clear surname differences, accepting both 'Given Family' and 'Family G'."""
    keys = set()
    for name in names:
        parts = name.replace(",", " ").split()
        if parts:
            last = parts[-1].strip(".")
            key = parts[0] if len(last) == 1 or (len(last) <= 3 and last.isupper()) else last
            keys.add(key.lower())
    return keys


def signed_unit_conflict(title, authors, other_title, other_authors):
    """One source-unit check for lookup, source overlays and registry merges."""
    if title and other_title and SequenceMatcher(None, title.lower(), other_title.lower()).ratio() <= .55:
        return "title_conflict"
    left, right = author_keys(authors or []), author_keys(other_authors or [])
    if left and right and not left & right:
        return "author_conflict"
    def reply(value):
        return bool(re.search(r"\breply[.\s]*$", value or "", re.I)
                    or re.match(r"\s*(?:reply|response)\s+to\b", value or "", re.I))
    if title and other_title and reply(title) != reply(other_title) and not (left and left == right):
        return "source_unit_conflict"
    return None


def lookup_ids(ids, urls=()):
    result = []
    for key, prefix in [("doi", "DOI:"), ("pmid", "PMID:"), ("pmcid", "PMCID:"),
                        ("s2_id", ""), ("corpus_id", "CorpusId:")]:
        if ids.get(key):
            result.append(prefix + ids[key])
    for url in urls:
        if (urlparse(url).hostname or "").lower().removeprefix("www.") in {
            "semanticscholar.org", "arxiv.org", "aclweb.org", "acm.org", "biorxiv.org"
        }:
            result.append("URL:" + url)
    return list(dict.fromkeys(result))


def identity_key(record):
    ids = identifiers_for(record)
    for key in ("doi", "s2_id", "pmid", "pmcid", "corpus_id"):
        if ids.get(key):
            return key + ":" + ids[key]
    return "title:" + re.sub(r"[^a-z0-9]", "", record.get("title", "").lower())


def find_record_key(records, incoming):
    """Find an existing alias even when a later source adds its first DOI."""
    wanted = identifiers_for(incoming)
    for key, record in records.items():
        known = identifiers_for(record)
        if any(wanted[name] == known[name] for name in wanted.keys() & known.keys()):
            return key
    return None


def merge_paper_records(existing, incoming):
    """Merge verified aliases/provenance; never let first-seen pending hide evidence."""
    left, right = identifiers_for(existing), identifiers_for(incoming)
    if not left.keys() & right.keys() or identities_conflict(left, right):
        return existing, "duplicate_identity_conflict"
    if signed_unit_conflict(existing["title"], existing.get("authors"), incoming["title"], incoming.get("authors")):
        return existing, "duplicate_source_unit_conflict"
    upgraded = not existing.get("abstract") and bool(incoming.get("abstract"))
    merged = copy.deepcopy(incoming if upgraded else existing)
    other = existing if upgraded else incoming
    for key, value in other.items():
        if not merged.get(key) and value:
            merged[key] = copy.deepcopy(value)
    merged["citation_key"] = existing["citation_key"]
    merged["identifiers"] = dict(left, **right)
    for key in ("source_urls", "full_text_sources", "source_handoff_diagnostics"):
        values, seen = [], set()
        for value in list(existing.get(key) or []) + list(incoming.get(key) or []):
            encoded = json.dumps(value, sort_keys=True)
            if encoded not in seen:
                values.append(copy.deepcopy(value)); seen.add(encoded)
        merged[key] = values
    merged["found_in_sections"] = list(dict.fromkeys(
        (existing.get("found_in_sections") or [existing["found_in_section"]])
        + (incoming.get("found_in_sections") or [incoming["found_in_section"]])))
    if merged.get("abstract"):
        merged["reading_status"], merged["pending_reason"] = "abstract_available", None
    return merged, "duplicate_upgraded_evidence" if upgraded else "duplicate_same_identity"


def build_paper_record(paper, candidate, section, citation_key, method, source_records=()):
    """An abstract is writing evidence only with a declared, same-ID source."""
    ids = identifiers_for(paper)
    for key, value in identifiers_for(candidate).items():
        ids.setdefault(key, value)
    urls = list(dict.fromkeys([u for u in [candidate.get("url"), paper.get("url")]
                              + list(candidate.get("source_urls") or []) if u]))
    abstract = paper.get("abstract") or ""
    abstract_source = {"source_type": "provider_abstract", "provider": "semantic_scholar",
                       "source_url": paper.get("url")} if abstract else None
    full_text, handoff_diagnostics = [], []
    authors = [a["name"] for a in paper.get("authors", [])]
    journal = dict(paper.get("journal") or {})
    if (paper.get("openAccessPdf") or {}).get("url"):
        full_text.append({"url": paper["openAccessPdf"]["url"], "source_type": "provider_open_access_link",
                          "provider_field": "openAccessPdf", "content_type": "unverified", "content_status": "not_read"})
    if ids.get("pmcid"):
        full_text.append({"url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC" + ids["pmcid"] + "/",
                          "source_type": "pmc", "content_status": "not_read"})
    for source in source_records:
        source_ids = identifiers_for(source)
        common = ids.keys() & source_ids.keys()
        if not common or identities_conflict(ids, source_ids):
            continue
        source_title = source.get("title")
        if not source_title and (common == {"doi"} or source.get("abstract")):
            handoff_diagnostics.append({"status": "source_unit_unconfirmed", "identifiers": source_ids})
            continue
        conflict = signed_unit_conflict(paper["title"], authors, source_title, source.get("authors"))
        if conflict:
            handoff_diagnostics.append({"status": "handoff_" + conflict, "source_title": source_title})
            continue
        for key, value in source_ids.items():
            ids.setdefault(key, value)
        if not authors and source.get("authors"):
            authors = source["authors"]
        if not journal.get("name") and source.get("journal"):
            journal.update(name=source["journal"], volume=source.get("volume"), pages=source.get("pages"))
        full_text.extend(source.get("full_text_sources") or [])
        provenance = source.get("abstract_source") or {}
        if (not abstract and source.get("abstract") and provenance.get("source_type") == "formal_abstract"
                and provenance.get("source_url")):
            abstract, abstract_source = source["abstract"], provenance
            if provenance["source_url"] not in urls:
                urls.append(provenance["source_url"])
    return dict(citation_key=citation_key, title=paper["title"],
                authors=authors,
                venue=paper.get("venue") or journal.get("name") or "arXiv",
                year=paper.get("year") or candidate.get("year"), abstract=abstract,
                citation_count=paper.get("citationCount") or 0, found_in_section=section,
                reason=candidate.get("reason", ""), journal=journal.get("name"),
                volume=journal.get("volume"), pages=journal.get("pages"),
                publication_date=paper.get("publicationDate"), identifiers=ids, source_urls=urls,
                abstract_source=abstract_source, full_text_sources=full_text,
                reading_status="abstract_available" if abstract else "pending_full_text",
                pending_reason=None if abstract else "s2_abstract_missing",
                match_method=method, source_handoff_diagnostics=handoff_diagnostics)


def citation_map(records):
    return {p["citation_key"]: {key: p.get(key) for key in (
        "citation_key", "title", "authors", "venue", "year", "abstract", "identifiers",
        "source_urls", "abstract_source", "full_text_sources", "reading_status", "pending_reason", "match_method",
        "metadata_source", "provider_status", "publication_date"
    )} for p in records if p.get("abstract")}


def bibtex(records):
    def escaped(value):
        return str(value).replace("{", "\\{").replace("}", "\\}").replace("%", "\\%").replace("&", "\\&")
    entries, used = [], set()
    for p in records:
        base, suffix = p["citation_key"], 0
        while p["citation_key"] in used:
            suffix += 1
            p["citation_key"] = f"{base}_{suffix}"
        used.add(p["citation_key"])
        fields = {"title": p["title"], "author": " and ".join(p["authors"]), "year": p["year"]}
        fields["journal" if p.get("journal") else "booktitle"] = p.get("journal") or p["venue"]
        for key in ("volume", "pages"):
            if p.get(key):
                fields[key] = p[key]
        ids = p.get("identifiers") or {}
        for key in ("doi", "pmid", "pmcid"):
            if ids.get(key):
                fields[key] = ("PMC" if key == "pmcid" else "") + ids[key]
        if ids.get("s2_id"):
            fields["s2id"] = ids["s2_id"]
        urls = p.get("source_urls") or []
        if ids.get("doi"):
            fields["url"] = "https://doi.org/" + ids["doi"]
        elif urls:
            fields["url"] = urls[0]
        kind = "article" if p.get("journal") else "inproceedings"
        entries.append("@" + kind + "{" + p["citation_key"] + ",\n" + ",\n".join(
            f"  {k}={{{escaped(v)}}}" for k, v in fields.items()) + "\n}")
    return "\n\n".join(entries)
