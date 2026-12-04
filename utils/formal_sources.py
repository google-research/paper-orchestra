# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Official bibliographic abstract fallback; never substitutes author summaries."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from xml.etree import ElementTree

import requests
from utils.paper_metadata import identifiers_for, identities_conflict
from utils.scholar_utils import candidate_conflict

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PUBMED_FETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


@dataclass
class FormalLookupResult:
    status: str
    record: dict = None
    attempts: list = field(default_factory=list)


class _AbstractText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in {"p", "br", "h2", "h3", "h4", "sec", "title"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"p", "h2", "h3", "h4", "sec", "title"}:
            self.parts.append("\n")


def abstract_text(value):
    parser = _AbstractText(); parser.feed(value)
    return "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())


class FormalAbstractReader:
    """Cache raw official responses per query, then check each signed unit anew."""
    def __init__(self, session=None):
        self.session = session or requests
        self.cache = {}

    def resolve(self, paper):
        ids = identifiers_for(paper)
        pubmed_attempts = []
        pubmed_record = None
        if ids.get("pmid"):
            pubmed = self._pubmed(paper, ids)
            if pubmed.status == "formal_abstract_available" or pubmed.status not in {"api_error", "no_results", "no_abstract"}:
                return pubmed
            pubmed_attempts = pubmed.attempts
            pubmed_record = pubmed.record
        queries = []
        if ids.get("pmid"):
            queries.append(f'EXT_ID:{ids["pmid"]} AND SRC:MED')
        if ids.get("doi"):
            queries.append(f'DOI:"{ids["doi"]}"')
        if ids.get("pmcid"):
            queries.append("EXT_ID:PMC" + ids["pmcid"] + " AND SRC:PMC")
        attempts = list(pubmed_attempts)
        for query in queries:
            if query not in self.cache:
                try:
                    response = self.session.get(EUROPE_PMC_SEARCH, params={
                        "query": query, "format": "json", "resultType": "core", "pageSize": 5,
                    }, timeout=15)
                    if response.status_code != 200:
                        self.cache[query] = (None, {"status": "api_error", "http_status": response.status_code})
                    else:
                        data = response.json()
                        if not isinstance(data, dict) or not isinstance(data.get("resultList", {}).get("result"), list):
                            raise ValueError("Invalid Europe PMC response")
                        self.cache[query] = (data, None)
                except requests.RequestException as exc:
                    self.cache[query] = (None, {"status": "api_error", "error_type": type(exc).__name__})
                except (ValueError, TypeError):
                    self.cache[query] = (None, {"status": "invalid_response"})
            data, error = self.cache[query]
            if error:
                attempts.append(dict(provider="europe_pmc", query=query, **error))
                return FormalLookupResult("api_error", pubmed_record, attempts)
            hits = data["resultList"]["result"]
            if not hits:
                attempts.append({"provider": "europe_pmc", "query": query, "status": "no_results"})
                continue
            matches, conflicts = [], []
            for hit in hits:
                hit_ids = identifiers_for({"doi": hit.get("doi"), "pmid": hit.get("pmid"), "pmcid": hit.get("pmcid")})
                # MED's id is its PMID even when the optional pmid field is absent.
                if hit.get("source") == "MED" and str(hit.get("id", "")).isdigit():
                    hit_ids.setdefault("pmid", str(hit["id"]))
                if hit.get("source") == "PMC":
                    for key, value in identifiers_for({"pmcid": hit.get("id")}).items():
                        hit_ids.setdefault(key, value)
                if not ids.keys() & hit_ids.keys() or identities_conflict(ids, hit_ids):
                    conflicts.append("identity_conflict"); continue
                authors = [a.get("fullName", "") for a in hit.get("authorList", {}).get("author", [])]
                check = {"title": hit.get("title", ""), "authors": [{"name": a} for a in authors]}
                conflict = candidate_conflict(paper.get("title"), [a["name"] for a in paper.get("authors", [])], check)
                if conflict:
                    conflicts.append(conflict); continue
                matches.append((hit, hit_ids, authors))
            if len(matches) != 1:
                status = "ambiguous_identity" if len(matches) > 1 else "identity_conflict"
                attempts.append({"provider": "europe_pmc", "query": query, "status": status, "conflicts": conflicts})
                return FormalLookupResult(status, attempts=attempts)
            hit, hit_ids, authors = matches[0]
            source_url = "https://europepmc.org/article/" + hit.get("source", "MED") + "/" + str(hit["id"])
            fulltext = []
            if hit_ids.get("pmcid"):
                fulltext.append({"url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC" + hit_ids["pmcid"] + "/",
                                 "source_type": "pmc", "content_status": "not_read"})
            for item in hit.get("fullTextUrlList", {}).get("fullTextUrl", []):
                if item.get("url"):
                    fulltext.append({"url": item["url"], "source_type": "official_record_link",
                                     "availability": item.get("availability"), "content_status": "not_read"})
            text = abstract_text(hit.get("abstractText") or "")
            source = {"title": hit.get("title"), "authors": authors, "identifiers": hit_ids,
                      "journal": hit.get("journalInfo", {}).get("journal", {}).get("title"),
                      "volume": hit.get("journalInfo", {}).get("volume"), "pages": hit.get("pageInfo"),
                      "abstract": text, "abstract_source": {
                          "source_type": "formal_abstract", "provider": "europe_pmc",
                          "source_url": source_url, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                      } if text else None, "full_text_sources": fulltext}
            status = "formal_abstract_available" if text else "no_abstract"
            attempts.append({"provider": "europe_pmc", "query": query, "status": status, "source_url": source_url})
            return FormalLookupResult(status, source, attempts)
        return FormalLookupResult("no_abstract" if pubmed_record else "no_results" if queries else "missing_official_identifier",
                                  pubmed_record, attempts)

    def _pubmed(self, paper, ids):
        key = "PUBMED:" + ids["pmid"]
        if key not in self.cache:
            try:
                response = self.session.get(PUBMED_FETCH, params={"db": "pubmed", "id": ids["pmid"], "retmode": "xml"}, timeout=15)
                if response.status_code != 200:
                    self.cache[key] = (None, {"status": "api_error", "http_status": response.status_code})
                else:
                    self.cache[key] = (response.text, None)
            except requests.RequestException as exc:
                self.cache[key] = (None, {"status": "api_error", "error_type": type(exc).__name__})
        text, error = self.cache[key]
        if error:
            return FormalLookupResult("api_error", attempts=[dict(provider="pubmed", **error)])
        try:
            root = ElementTree.fromstring(text)
        except (ElementTree.ParseError, TypeError):
            return FormalLookupResult("api_error", attempts=[{"provider": "pubmed", "status": "invalid_response"}])
        articles = root.findall(".//PubmedArticle")
        if len(articles) != 1:
            return FormalLookupResult("no_results" if not articles else "ambiguous_identity",
                                      attempts=[{"provider": "pubmed", "status": "no_results" if not articles else "ambiguous_identity"}])
        article = articles[0]
        external = {"pmid": article.findtext(".//MedlineCitation/PMID")}
        for item in article.findall(".//ArticleIdList/ArticleId"):
            kind = {"doi": "doi", "pmc": "pmcid", "pubmed": "pmid"}.get(item.get("IdType"))
            if kind:
                external[kind] = item.text
        for item in article.findall(".//ELocationID"):
            if item.get("EIdType") == "doi":
                external.setdefault("doi", item.text)
        found_ids = identifiers_for(external)
        title_node = article.find(".//ArticleTitle")
        title = "".join(title_node.itertext()) if title_node is not None else ""
        authors = []
        for author in article.findall(".//AuthorList/Author"):
            name = author.findtext("CollectiveName") or " ".join(filter(None, [author.findtext("ForeName"), author.findtext("LastName")]))
            if name:
                authors.append(name)
        check = {"title": title, "authors": [{"name": a} for a in authors]}
        conflict = "identity_conflict" if identities_conflict(ids, found_ids) or found_ids.get("pmid") != ids["pmid"] else candidate_conflict(
            paper.get("title"), [a["name"] for a in paper.get("authors", [])], check)
        if conflict:
            return FormalLookupResult(conflict, attempts=[{"provider": "pubmed", "status": conflict}])
        sections = []
        for node in article.findall(".//Article/Abstract/AbstractText"):
            value = "".join(node.itertext()).strip()
            if value:
                sections.append((node.get("Label") + ": " if node.get("Label") else "") + value)
        value = "\n".join(sections)
        source_url = "https://pubmed.ncbi.nlm.nih.gov/" + ids["pmid"] + "/"
        routes = [{"url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC" + found_ids["pmcid"] + "/",
                   "source_type": "pmc", "content_status": "not_read"}] if found_ids.get("pmcid") else []
        pages = article.findtext(".//Article/Pagination/MedlinePgn")
        if not pages:
            pages = "-".join(filter(None, [article.findtext(".//Article/Pagination/StartPage"),
                                         article.findtext(".//Article/Pagination/EndPage")])) or None
        source = {"title": title, "authors": authors, "identifiers": found_ids, "abstract": value,
                  "journal": article.findtext(".//Article/Journal/Title"),
                  "volume": article.findtext(".//Article/Journal/JournalIssue/Volume"),
                  "pages": pages,
                  "abstract_source": {"source_type": "formal_abstract", "provider": "pubmed",
                                      "source_url": source_url, "retrieved_at": datetime.now(timezone.utc).isoformat()} if value else None,
                  "full_text_sources": routes}
        status = "formal_abstract_available" if value else "no_abstract"
        return FormalLookupResult(status, source, [{"provider": "pubmed", "status": status, "source_url": source_url}])
