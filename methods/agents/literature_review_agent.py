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

import json
import os
import re
import datetime
import threading
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict
from pydantic import BaseModel
from google.genai import types  # type: ignore

from methods.prompts.literature_review_agent import (
    literature_review_agent_writter_prompt,
)
from utils.gemini_utils import call_gemini_with_contents, parse_gemini_latex_results
from utils.scholar_utils import (
    CitationResolutionError, fetch_openalex_arxiv_abstract,
    search_openalex_papers, search_scholarly_papers,
)
from utils.llm_adapters import InvalidOutputError, ProviderError, TextInput
from utils.citation_utils import citation_instructions, escape_latex_text, load_local_citations
from utils.literature_cache import LiteratureCache
from utils.workflow_config import WorkflowConfig, generate_for_agent


class CandidatePaper(BaseModel):
    title: str
    year: int
    reason: str


class DiscoveryResult(BaseModel):
    section_name: str
    candidates: List[CandidatePaper]


class PaperData(BaseModel):
    citation_key: str
    title: str
    authors: List[str]
    venue: str
    year: int
    abstract: str
    citation_count: int
    found_in_section: str
    reason: str
    journal: Optional[str] = None
    volume: Optional[str] = None
    pages: Optional[str] = None
    publication_date: Optional[str] = None
    url: Optional[str] = None
    abstract_source: Optional[str] = None
    paper_id: Optional[str] = None


class WriterOutput(BaseModel):
    sections_written: List[str]
    latex_code: str


class HybridLiteratureAgent:
    def __init__(
        self,
        idea_path: str,
        experimental_log_path: str,
        latex_template_path: str,
        conference_guidelines_path: str,
        output_dir: str,
        model_name: str = "gemini-3.1-pro-preview",
        max_workers: int = 5,
        workflow_config: WorkflowConfig | None = None,
        literature_cache: LiteratureCache | None = None,
    ):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model_name = model_name
        self.max_workers = max_workers
        self.workflow_config = workflow_config
        self.literature_cache = literature_cache
        self.local_citations = load_local_citations(Path(idea_path).parent)
        self.unresolved_citations: list[dict] = []
        self.discovery_complete = False
        self.context_paths = {
            "idea.md": idea_path,
            "experimental_log.md": experimental_log_path,
            "template.tex": latex_template_path,
            "conference_guidelines.md": conference_guidelines_path,
        }
        self.context_files = self._load_context_files()
        self.google_search_tool = types.Tool(google_search=types.GoogleSearch())

        self.registry_lock = threading.Lock()
        self.print_lock = threading.Lock()
        self.paper_sections: Dict[str, set[str]] = {}

    def _safe_print(self, message: str):
        """Thread-safe printing to prevent garbled output."""
        with self.print_lock:
            print(message)

    def run(
        self,
        outline_path: str,
        cutoff_date: Optional[str] = None,
    ):
        if not cutoff_date:
            cutoff_date = datetime.datetime.now().strftime("%Y-%m")

        self._safe_print(
            f"🚀 Starting Fast Hybrid Literature Agent (Cutoff: {cutoff_date}, Threads: {self.max_workers})..."
        )

        with open(outline_path, "r") as f:
            outline = json.load(f)

        outline_output_path = f"{self.output_dir}/outline_v1.json"
        unique_papers_registry: Dict[str, PaperData] = {}
        self.paper_sections = {}
        self.unresolved_citations = []
        self.discovery_complete = False
        self._save_citation_status()
        processed_tasks = set()

        # --- PHASE 1: DISCOVERY & RETRIEVAL ---
        self._safe_print(f"📚 Phase 1: Analyzing Plan & Executing Search Tasks...")

        search_tasks = self._collect_search_tasks(outline)
        self._safe_print(
            f"    -> Identified {len(search_tasks)} distinct search tasks."
        )

        self._execute_tasks_in_parallel(
            search_tasks, outline, unique_papers_registry, processed_tasks, cutoff_date
        )
        if not unique_papers_registry and not self.unresolved_citations:
            for task in search_tasks or [{
                "focus": "No usable literature found", "section": "Introduction and Related Work",
                "source": "intro_related_work_plan",
            }]:
                self._record_unresolved(task, "empty_discovery")
        self.discovery_complete = True
        self._save_citation_status()

        self._safe_print(
            f"\n✨ Final Count: {len(unique_papers_registry)} unique enriched papers retrieved."
        )

        # --- PHASE 2: ASSET GENERATION ---
        final_papers_list = list(unique_papers_registry.values())
        bibtex_str = self._generate_bibtex(final_papers_list)
        citation_map = self._generate_citation_map(final_papers_list)

        self._safe_print("🔄 Injecting citations back into Outline...")
        updated_outline = self._inject_citations_into_outline(
            outline, unique_papers_registry
        )

        # --- PHASE 3: WRITING ---
        self._safe_print("✍️  Phase 3: Writing Introduction & Related Work...")
        latex_content = self._synthesize_content(
            updated_outline, final_papers_list, cutoff_date
        )

        # --- PHASE 4: SAVING ---
        self._save_outputs(
            latex_content,
            bibtex_str,
            citation_map,
            updated_outline,
            outline_output_path,
        )
        self._safe_print(
            f"✅ Done! Literature Review Outputs saved to {self.output_dir}/"
        )

    def _save_citation_status(self):
        report = {
            "status": (
                "incomplete_draft" if self.unresolved_citations else
                "citations_resolved" if self.discovery_complete else "discovery_in_progress"
            ),
            "unresolved_citations": self.unresolved_citations,
        }
        with open(Path(self.output_dir) / "unresolved_citations.json", "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

    def _record_unresolved(self, task, reason, details=None):
        identifier = "C" + hashlib.sha256(task["focus"].strip().casefold().encode()).hexdigest()[:10]
        issue = {
            "id": identifier, "hint": task["focus"], "section": task["section"],
            "source": task.get("source"), "reason": reason,
            **({"details": details} if details else {}),
        }
        if any(existing["hint"] == issue["hint"] and existing["section"] == issue["section"]
               for existing in self.unresolved_citations):
            return
        self.unresolved_citations.append(issue)
        self._save_citation_status()
        self._safe_print(f"ERROR: Unresolved citation {identifier} ({reason}); see unresolved_citations.json. Continuing as an incomplete draft.")

    def _cached_search(self, search, query, limit, namespace="semantic_scholar_search"):
        if self.literature_cache is None:
            return search(query, limit=limit)
        return self.literature_cache.get_or_fetch(
            namespace, {"query": query, "limit": limit},
            lambda: search(query, limit=limit),
        )

    def _execute_tasks_in_parallel(
        self, tasks, outline, registry, processed_tasks_set, cutoff_date
    ):
        """Run a batch of search tasks concurrently."""
        active_tasks = []
        for task in tasks:
            task_id = f"{task['section']}:{task['focus']}"
            if task_id in processed_tasks_set:
                continue
            active_tasks.append(task)
            processed_tasks_set.add(task_id)

        if not active_tasks:
            if self.workflow_config:
                raise ProviderError("The outline contains no literature search tasks.")
            return

        search_tasks = []
        for task in active_tasks:
            local = self.local_citations.get(task["focus"].strip().casefold())
            if local is None:
                search_tasks.append(task)
                continue
            if not self._is_verified_before_cutoff(local, cutoff_date):
                self._record_unresolved(task, "local_citation_outside_cutoff")
                continue
            try:
                enriched = self._enrich_and_register_paper(
                    {"title": local["title"], "year": local["year"], "reason": "User-verified local evidence; not claim verification."},
                    task, registry, cutoff_date, s2_data=local,
                )
                if not enriched:
                    self._record_unresolved(task, "missing_usable_local_metadata")
            except CitationResolutionError as exc:
                self._record_unresolved(task, "unverified_local_citation", str(exc))
        active_tasks = search_tasks

        if self.workflow_config and self.workflow_config.search_provider in ("semantic_scholar", "openalex"):
            is_openalex = self.workflow_config.search_provider == "openalex"
            provider_name = "OpenAlex" if is_openalex else "Semantic Scholar"
            provider_search = search_openalex_papers if is_openalex else search_scholarly_papers

            def search(query, limit):
                return self._cached_search(
                    provider_search, query, limit, f"{self.workflow_config.search_provider}_search"
                )
            self._safe_print(f"   🔎 Discovering papers with {provider_name}...")
            for task in active_tasks:
                if task["search_type"] == "targeted":
                    try:
                        records, _ = self._search_targeted_citation(
                            task, search, cutoff_date, provider_name, is_openalex
                        )
                    except CitationResolutionError as exc:
                        self._record_unresolved(task, "no_verified_match", str(exc))
                        continue
                else:
                    records = search(task["focus"], limit=15)
                    records = [
                        record for record in records
                        if self._is_verified_before_cutoff(record, cutoff_date)
                    ]
                    if not records:
                        self._safe_print(f"      No results for {task['search_type']} search.")
                if records and task["search_type"] != "targeted":
                    candidates = [
                        {"paper_id": record.get("paperId"), "title": record.get("title"),
                         "year": record.get("year"), "abstract": record.get("abstract")}
                        for record in records if isinstance(record.get("paperId"), str) and record.get("paperId")
                    ]
                    if len(candidates) < len(records):
                        self._safe_print("      Skipping search records without verifiable paper IDs.")
                    if not candidates or len({candidate["paper_id"] for candidate in candidates}) != len(candidates):
                        raise InvalidOutputError("Broad search returned missing or duplicate verifiable paper IDs.")
                    selection = generate_for_agent(
                        self.workflow_config, "literature",
                        (TextInput(
                            "Select only papers directly relevant to the research search task and its "
                            "context. Exclude tangential results; select none if none are relevant. "
                            "Return JSON with one field, paper_ids, containing an array of selected "
                            "IDs from the provided candidates.\n"
                            + json.dumps({"query": task["focus"], "context": task["context"],
                                          "candidates": candidates})
                        ),), "json",
                    ).output
                    selected_ids = selection.get("paper_ids") if isinstance(selection, dict) else None
                    available_ids = {candidate["paper_id"] for candidate in candidates}
                    if (
                        not isinstance(selected_ids, list)
                        or any(not isinstance(paper_id, str) or paper_id not in available_ids
                               for paper_id in selected_ids)
                        or len(set(selected_ids)) != len(selected_ids)
                    ):
                        raise InvalidOutputError("Broad search returned invalid selected paper IDs.")
                    records = [record for record in records if record.get("paperId") in selected_ids]
                    if not records:
                        self._safe_print("      No relevant results selected for exploration search.")
                enriched = False
                for record in records:
                    if not record.get("title") or not record.get("year"):
                        self._safe_print("      Skipping a record without a title or year.")
                        continue
                    candidate = {
                        "title": record["title"], "year": record["year"],
                        "reason": f"Retrieved from {provider_name}.",
                    }
                    try:
                        enriched = self._enrich_and_register_paper(
                            candidate, task, registry, cutoff_date, s2_data=record
                        )
                    except CitationResolutionError as exc:
                        self._record_unresolved(task, "unverified_abstract", str(exc))
                        continue
                if task["search_type"] == "targeted" and not enriched:
                    self._record_unresolved(task, "missing_usable_metadata")
            return

        self._safe_print(f"   🔎 Phase 1a: Google Candidates Discovery (MaxPool=10)...")
        all_candidates_with_tasks = []

        with ThreadPoolExecutor(max_workers=10) as executor:  # Fast for Google Search!
            future_to_task = {
                executor.submit(
                    self._process_search_task_google, task, outline, cutoff_date
                ): task
                for task in active_tasks
            }
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                cands = future.result()
                if cands:
                    all_candidates_with_tasks.append({"candidates": cands, "task": task})
                elif task["search_type"] == "targeted":
                    self._record_unresolved(task, "no_verified_match")

        self._safe_print(
            f"   📊 Phase 1b: Semantic Scholar Enrichment (Rate-limited, sequential)..."
        )
        import time

        for item in all_candidates_with_tasks:
            task = item["task"]
            enriched = False
            for candidate in item["candidates"]:
                time.sleep(1.0)
                try:
                    if self._enrich_and_register_paper(
                        candidate, task, registry, cutoff_date
                    ):
                        enriched = True
                except CitationResolutionError:
                    self._safe_print("ERROR: Discovered paper could not be verified; skipping candidate.")
            if task["search_type"] == "targeted" and not enriched:
                self._record_unresolved(task, "no_verified_match")

    def _search_targeted_citation(self, task, search, cutoff_date, provider_name, is_openalex):
        config = self.workflow_config
        if config is None:
            raise InvalidOutputError("Targeted search requires a workflow configuration.")

        query = task["focus"]
        for attempt in range(2):
            records = search(query, limit=10)
            returned_count = len(records)
            records = [
                record for record in records
                if self._is_verified_before_cutoff(record, cutoff_date)
            ]
            diagnostic = (
                f"{provider_name}; outline {task.get('source', 'location unavailable')}; "
                f"attempt {attempt + 1}; {returned_count} returned, {len(records)} before cutoff"
            )
            candidates = [
                {"paper_id": record.get("paperId"), "title": record.get("title"),
                 "year": record.get("year"), "abstract": record.get("abstract")}
                for record in records if record.get("paperId")
            ]
            if records and not candidates:
                raise InvalidOutputError(
                    f"Targeted search returned no verifiable paper IDs ({diagnostic})."
                )
            if candidates:
                selection_context = {
                    "hint": task["focus"], "context": task["context"], "candidates": candidates,
                }
                if attempt:
                    selection_context["idea"] = self.context_files.get("idea.md", "")
                    selection_context["experimental_log"] = self.context_files.get("experimental_log.md", "")
                selection = generate_for_agent(
                    config, "literature",
                    (TextInput(
                        "Choose the one exact paper matching the citation hint from the "
                        "provided search results. If no result matches, choose null. "
                        "Return JSON with one field, paper_id, containing the chosen ID or null.\n"
                        + json.dumps(selection_context)
                    ),), "json",
                ).output
                if not isinstance(selection, dict) or "paper_id" not in selection:
                    raise InvalidOutputError(
                        f"Targeted citation selection returned invalid JSON ({diagnostic})."
                    )
                selected_id = selection["paper_id"]
                if selected_id is not None:
                    selected = [record for record in records if record.get("paperId") == selected_id]
                    if len(selected) != 1:
                        raise InvalidOutputError(
                            f"Targeted citation selection returned an unknown paper ID ({diagnostic})."
                        )
                    return selected, diagnostic

            if attempt == 0:
                rewritten = generate_for_agent(
                    config, "literature",
                    (TextInput(
                        "Rewrite this citation hint as a short scholarly search query for the "
                        "original paper. Use only the most distinctive name words; omit generic "
                        "terms like model, method, dataset, paper, and report. If the full name "
                        "is given, omit a parenthesized acronym. Use the research context to "
                        "disambiguate abbreviations. Do not add quotation marks or invent authors, "
                        "dates, or details. For example, a hint introducing "
                        "'Vision Transformer Model (ViT)' becomes 'Vision Transformer'. "
                        "Return JSON with one nonempty string field, query.\n"
                        + json.dumps({
                            "hint": task["focus"], "context": task["context"],
                            "idea": self.context_files.get("idea.md", ""),
                            "experimental_log": self.context_files.get("experimental_log.md", ""),
                        })
                    ),), "json",
                ).output
                if (
                    not isinstance(rewritten, dict)
                    or not isinstance(rewritten.get("query"), str)
                    or not rewritten["query"].strip()
                ):
                    raise InvalidOutputError(
                        f"Targeted citation query refinement returned invalid JSON ({diagnostic})."
                    )
                refined_query = rewritten["query"].strip()
                if refined_query.casefold() != query.strip().casefold():
                    self._safe_print("      Retrying targeted search with a refined query.")
                    query = refined_query
                    continue
            break

        if not records:
            raise CitationResolutionError(f"A required targeted citation could not be found ({diagnostic}).")
        id_pattern = r"https://openalex\.org/W[0-9]+" if is_openalex else r"[0-9a-fA-F]{40}"
        candidate_ids = [
            candidate["paper_id"] for candidate in candidates
            if isinstance(candidate["paper_id"], str)
            and re.fullmatch(id_pattern, candidate["paper_id"])
        ]
        raise CitationResolutionError(
            f"A required targeted citation could not be matched ({diagnostic}; "
            f"model selected no match from {len(candidates)} candidates; "
            f"validated candidate IDs: {', '.join(candidate_ids) or 'none'})."
        )

    def _collect_search_tasks(self, outline: Dict) -> List[Dict]:
        tasks = []
        plan = outline.get("intro_related_work_plan", {})

        # 1. Introduction Macro-Tasks
        intro_strat = plan.get("introduction_strategy", {})
        for direction_index, direction in enumerate(intro_strat.get("search_directions", [])):
            tasks.append(
                {
                    "section": "Introduction",
                    "focus": direction,
                    "context": f"Hook: {intro_strat.get('hook_hypothesis', '')}. Gap: {intro_strat.get('problem_gap_hypothesis', '')}",
                    "search_type": "exploration",
                    "source": f"intro_related_work_plan.introduction_strategy.search_directions[{direction_index}]",
                }
            )

        # 2. Related Work Micro-Tasks
        rw_strat = plan.get("related_work_strategy", {})
        for sub_index, sub in enumerate(rw_strat.get("subsections", [])):
            queries = sub.get("limitation_search_queries", [])
            if not queries:
                queries = [
                    f"{sub.get('subsection_title', '')} {sub.get('methodology_cluster', '')}"
                ]

            for q in queries:
                tasks.append(
                    {
                        "section": f"Related Work: {sub.get('subsection_title', 'General')}",
                        "focus": q,
                        "context": f"Mission: {sub.get('sota_investigation_mission', '')}. Hypothesis: {sub.get('limitation_hypothesis', '')}",
                        "search_type": "exploration",
                        "source": f"intro_related_work_plan.related_work_strategy.subsections[{sub_index}]",
                    }
                )

        # 3. Targeted Tasks (Must-Haves from Section Plan)
        blueprint = outline.get("section_plan", [])
        for section_index, section in enumerate(blueprint):
            section_title = section.get("section_title", "Unknown Section")
            for subsection_index, subsection in enumerate(section.get("subsections", [])):
                sub_title = subsection.get("subsection_title", "General")
                bullets = subsection.get("content_bullets", [])
                context_str = " ".join(bullets)

                hints = subsection.get("citation_hints", [])
                for hint_index, hint in enumerate(hints):
                    tasks.append(
                        {
                            "section": f"{section_title} - {sub_title}",
                            "focus": hint,
                            "context": f"Must-have citation for section covering: {context_str}",
                            "search_type": "targeted",
                            "source": (
                                f"section_plan[{section_index}].subsections[{subsection_index}]"
                                f".citation_hints[{hint_index}]"
                            ),
                        }
                    )

        return tasks

    def _inject_citations_into_outline(
        self, outline: Dict, registry: Dict[str, PaperData]
    ) -> Dict:
        # Group keys by section name
        section_to_keys = {}
        for normalized_title, p in registry.items():
            sections = (
                self.paper_sections.get(normalized_title, {p.found_in_section})
                if self.workflow_config else {p.found_in_section}
            )
            for sec in sections:
                if sec not in section_to_keys:
                    section_to_keys[sec] = []
                section_to_keys[sec].append(p.citation_key)

        plan = outline.get("intro_related_work_plan", {})

        # Introduction
        intro_strat = plan.get("introduction_strategy", {})
        intro_keys = section_to_keys.get("Introduction", [])
        intro_strat["citation_candidates"] = list(set(intro_keys))

        # Related Work
        rw_strat = plan.get("related_work_strategy", {})
        for sub in rw_strat.get("subsections", []):
            key = f"Related Work: {sub.get('subsection_title', 'General')}"
            sub["citation_candidates"] = section_to_keys.get(key, [])

        # Other Sections
        blueprint = outline.get("section_plan", [])
        for section in blueprint:
            section_title = section.get("section_title", "Unknown Section")
            for sub in section.get("subsections", []):
                sub_title = sub.get("subsection_title", "General")
                key = f"{section_title} - {sub_title}"
                sub["citation_candidates"] = section_to_keys.get(key, [])
                if "citation_hints" in sub:
                    del sub["citation_hints"]

        if self.unresolved_citations:
            outline["unresolved_citations"] = self.unresolved_citations
        return outline

    def _process_search_task_google(self, task, outline, cutoff_date) -> list:
        if self.workflow_config:
            self._safe_print(f"   🔎 {task.get('search_type', 'exploration')} literature search")
        elif task.get("search_type") == "targeted":
            self._safe_print(
                f"   🎯 Targeted Search [{task['section']}]: '{task['focus']}'"
            )
        else:
            self._safe_print(
                f"   🔎 Exploration [{task['section']}]: '{task['focus']}'"
            )

        return self._discover_candidates(task, outline, cutoff_date)

    def _enrich_and_register_paper(self, cand, task, registry, cutoff_date, s2_data=None):
        cand_title = getattr(cand, "title", None) or cand.get("title")
        cand_year = getattr(cand, "year", None) or cand.get("year")
        cand_reason = getattr(cand, "reason", None) or cand.get("reason", "")

        norm_title = self._normalize_title(cand_title)

        if s2_data is None:
            records = self._cached_search(search_scholarly_papers, cand_title, limit=3)
            matches = [
                record for record in records
                if record.get("title") and self._is_verified_before_cutoff(record, cutoff_date)
                and self._normalize_title(record["title"]) == norm_title
                and record.get("year") == cand_year
            ]
            if len(matches) != 1:
                raise CitationResolutionError(
                    "Semantic Scholar enrichment did not identify one exact candidate title and year."
                )
            s2_data = matches[0]

        if not s2_data:
            raise CitationResolutionError("A discovered paper could not be enriched by Semantic Scholar.")
        if not self._is_verified_before_cutoff(s2_data, cutoff_date):
            return False

        if not s2_data.get("abstract", ""):
            if (
                self.workflow_config
                and self.workflow_config.search_provider == "openalex"
                and task.get("search_type") == "targeted"
            ):
                self._safe_print("      Retrieving the required abstract from arXiv.")
                if self.literature_cache is None:
                    abstract, source = fetch_openalex_arxiv_abstract(s2_data, cutoff_date)
                else:
                    abstract, source = self.literature_cache.get_or_fetch(
                        "verified_arxiv_abstract",
                        {"record": s2_data, "cutoff": cutoff_date},
                        lambda: fetch_openalex_arxiv_abstract(s2_data, cutoff_date),
                    )
                s2_data = {**s2_data, "abstract": abstract, "abstract_source": source}
            else:
                self._safe_print("      Skipping a record without an abstract.")
                return False

        authors_list = [a["name"] for a in s2_data.get("authors", [])]
        j_info = s2_data.get("journal") or {}
        abstract_text = s2_data.get("abstract") or ""
        if len(abstract_text) > 1500:
            abstract_text = abstract_text[:1500] + "... [Truncated]"

        full_obj = PaperData(
            citation_key=self._generate_key(
                s2_data.get("authors", []), s2_data.get("year"), s2_data["title"],
            ),
            title=s2_data["title"],
            authors=authors_list,
            venue=s2_data.get("venue") or (
                "" if self.workflow_config or s2_data.get("abstract_source") else "arXiv"
            ),
            year=s2_data.get("year") or cand_year,
            abstract=abstract_text,
            citation_count=s2_data.get("citationCount") or 0,
            found_in_section=task["section"],
            reason=cand_reason,
            journal=j_info.get("name"),
            volume=j_info.get("volume"),
            pages=j_info.get("pages"),
            publication_date=s2_data.get("publicationDate"),
            url=s2_data.get("url"),
            abstract_source=s2_data.get("abstract_source"),
            paper_id=(
                None if str(s2_data.get("paperId", "")).startswith("local:")
                else s2_data.get("paperId")
            ),
        )
        final_norm_title = self._normalize_title(full_obj.title)
        with self.registry_lock:
            existing = registry.get(final_norm_title)
            if existing and (
                existing.year != full_obj.year
                or [name.strip().casefold() for name in existing.authors]
                != [name.strip().casefold() for name in full_obj.authors]
                or (existing.paper_id and full_obj.paper_id and existing.paper_id != full_obj.paper_id)
                or (not existing.authors and not (
                    existing.paper_id and existing.paper_id == full_obj.paper_id
                ))
            ):
                raise CitationResolutionError(
                    "Distinct or unverifiable papers share a title; title-only citation reuse was rejected."
                )
            if final_norm_title not in registry:
                registry[final_norm_title] = full_obj
                self._safe_print("      -> 📚 Added an enriched paper.")
            self.paper_sections.setdefault(final_norm_title, set()).add(task["section"])
        return True

    @staticmethod
    def _is_verified_before_cutoff(paper: Dict, cutoff_date: str) -> bool:
        cutoff = datetime.datetime.strptime(cutoff_date, "%Y-%m").date()
        publication_date = paper.get("publicationDate")
        if publication_date:
            try:
                return datetime.date.fromisoformat(publication_date) < cutoff
            except (TypeError, ValueError):
                raise InvalidOutputError("Literature provider returned an invalid publication date.") from None
        year = paper.get("year")
        return isinstance(year, int) and not isinstance(year, bool) and year < cutoff.year

    def _is_paper_allowed(self, s2_data: Dict, cutoff_date_str: str) -> bool:
        if not cutoff_date_str:
            return True

        c_parts = [int(x) for x in cutoff_date_str.split("-")]
        c_y = c_parts[0]
        c_m = c_parts[1] if len(c_parts) > 1 else 12
        c_d = c_parts[2] if len(c_parts) > 2 else 1

        p_y, p_m, p_d = None, None, None
        if s2_data.get("publicationDate"):
            try:
                p_parts = [int(x) for x in str(s2_data["publicationDate"]).split("-")]
                p_y = p_parts[0]
                p_m = p_parts[1] if len(p_parts) > 1 else None
                p_d = p_parts[2] if len(p_parts) > 2 else None
            except:
                pass

        if p_y is None and s2_data.get("year"):
            p_y = int(s2_data["year"])

        if p_y is None:
            return True
        if p_y > c_y:
            return False
        if p_y < c_y:
            return True
        if p_m is None:
            return True
        if p_m > c_m:
            return False
        if p_m < c_m:
            return True
        if p_d is None:
            return True
        if p_d > c_d:
            return False

        return True

    def _discover_candidates(self, task, outline, cutoff_date) -> List[CandidatePaper]:
        intro_plan = outline.get("intro_related_work_plan", {}).get(
            "introduction_strategy", {}
        )
        core_problem = intro_plan.get("problem_gap_hypothesis", "N/A")

        if task.get("search_type") == "targeted":
            prompt = f"""
            Identify the SPECIFIC academic paper described by this hint: "{task['focus']}".
            
            CONTEXT: {task['context']}
            CUTOFF DATE: Published BEFORE {cutoff_date}
            
            INSTRUCTIONS:
            1. Use Google Search to find the EXACT title and year of this paper.
            2. If the hint refers to a dataset, model architecture, or baseline (e.g., "research paper introducing..."), you MUST find the primary, original paper that introduced it.
            3. Return EXACTLY 1 candidate paper that matches best.

            YOU MUST return the results in json format (```json content```) following this schema:
            {DiscoveryResult.model_json_schema()}
            """
        else:
            prompt = f"""
            Find 10-15 highly relevant, influential academic papers matching the search task. Do not force results; only return strictly relevant papers.
            
            SEARCH TASK: {task['focus']}
            CONTEXT FOR TASK: {task['context']}
            BROADER PROJECT PROBLEM: {core_problem}
            CUTOFF DATE: Published BEFORE {cutoff_date}
            
            INSTRUCTIONS:
            1. Use Google Search to find REAL papers (ArXiv, CVPR, NeurIPS, ICML, ICLR, etc.).
            2. Only return papers published in top-tier conferences or journals, or highly-cited works, or the exact state-of-the-art relevant to the task.

            YOU MUST return the results in json format (```json content```) following this schema:
            {DiscoveryResult.model_json_schema()}
            """

        response_dict = call_gemini_with_contents(
            model_name="gemini-3-flash-preview",
            contents=[prompt],
            generation_configs={
                "tools": [self.google_search_tool],
                "temperature": 0.1 if task.get("search_type") == "targeted" else 0.4,
            },
        )

        parsed = response_dict["parsed_response"]
        if not isinstance(parsed, dict) or not isinstance(parsed.get("candidates"), list):
            raise InvalidOutputError("Google literature discovery returned invalid candidate JSON.")
        return parsed["candidates"]

    def _synthesize_content(self, outline, papers: List[PaperData], cutoff_date: str):
        paper_keys = [p.citation_key for p in papers]
        papers_payload = [
            p.model_dump(exclude=(
                {"paper_id"} | ({"url"} if not self.workflow_config else set())
                | ({"abstract_source"} if not p.abstract_source else set())
            )) for p in papers
        ]

        context_payload = {
            "template.tex": self.context_files.get("template.tex", ""),
            "intro_related_work_plan": outline.get("intro_related_work_plan", {}),
            "project_idea": self.context_files.get("idea.md", ""),
            "project_experimental_log": self.context_files.get(
                "experimental_log.md", ""
            ),
            "citation_checklist": paper_keys,
            "collected_papers": papers_payload,
        }

        writer_system_prompt = literature_review_agent_writter_prompt.format(
            paper_count=len(papers),
            min_cite_paper_count=int(len(papers) * 0.9),
            cutoff_date=cutoff_date,
        )

        user_prompt = "Generate the LaTeX for Introduction and Related Work sections."
        user_prompt += citation_instructions(self.unresolved_citations)
        if self.workflow_config:
            return generate_for_agent(
                self.workflow_config, "literature",
                (TextInput(user_prompt), TextInput(json.dumps(context_payload))),
                "latex", system_instruction=writer_system_prompt,
            ).output
        response_dict = call_gemini_with_contents(
            model_name=self.model_name,
            contents=[user_prompt, json.dumps(context_payload)],
            generation_configs={"system_instruction": writer_system_prompt},
            result_parsing_func=parse_gemini_latex_results,
        )
        return response_dict["parsed_response"]

    def _generate_key(self, authors_raw, year, title):
        if not authors_raw:
            first_author = "Unknown"
        elif isinstance(authors_raw[0], dict):
            first_author = authors_raw[0]["name"].split()[-1]
        else:
            first_author = str(authors_raw[0]).split()[-1]

        clean_author = re.sub(r"[^a-zA-Z]", "", first_author).capitalize()
        year_str = str(year) if year else "2024"
        clean_title_str = re.sub(r"[^a-zA-Z0-9\s]", "", title.lower())
        words = clean_title_str.split()
        stopwords = {
            "the",
            "a",
            "an",
            "in",
            "on",
            "at",
            "for",
            "to",
            "of",
            "and",
            "is",
            "are",
            "with",
            "by",
            "study",
        }
        meaningful = [w.capitalize() for w in words if w not in stopwords]
        title_part = "".join(meaningful[:2]) if meaningful else "Paper"
        return f"{clean_author}{year_str}{title_part}"

    def _generate_bibtex(self, papers: List[PaperData]) -> str:
        entries = []
        seen_keys = set()
        for p in papers:
            base_key = p.citation_key
            unique_key = base_key
            suffix = "a"
            while unique_key.casefold() in seen_keys:
                unique_key = f"{base_key}{suffix}"
                suffix = chr(ord(suffix) + 1)
            p.citation_key = unique_key
            seen_keys.add(unique_key.casefold())

            author_str = " and ".join(escape_latex_text(author) for author in p.authors) if p.authors else "Unknown"
            entry_type = (
                "article" if p.journal else
                "misc" if not p.venue and (self.workflow_config or p.abstract_source) else "inproceedings"
            )

            entry = f"@{entry_type}{{{p.citation_key},\n  title={{{escape_latex_text(p.title)}}},\n"
            if p.authors or not self.workflow_config:
                entry += f"  author={{{author_str}}},\n"
            if p.journal:
                entry += f"  journal={{{escape_latex_text(p.journal)}}},\n"
            elif p.venue:
                entry += f"  booktitle={{{escape_latex_text(p.venue)}}},\n"
            entry += f"  year={{{p.year}}}"
            if p.volume:
                entry += f",\n  volume={{{escape_latex_text(p.volume)}}}"
            if p.pages:
                entry += f",\n  pages={{{escape_latex_text(p.pages)}}}"
            if p.url:
                entry += f",\n  url={{{p.url}}}"
            entry += "\n}"
            entries.append(entry)
        return "\n\n".join(entries)

    def _generate_citation_map(self, papers: List[PaperData]) -> Dict[str, Dict]:
        return {
            p.citation_key: {
                "citation_key": p.citation_key,
                "title": p.title,
                "authors": p.authors,
                "venue": p.venue,
                "year": p.year,
                "abstract": p.abstract.strip(),
                **({"url": p.url} if p.url else {}),
                **({"abstract_source": p.abstract_source} if p.abstract_source else {}),
            }
            for p in papers
            if p.abstract
        }

    def _save_outputs(self, latex, bibtex, citation_map, outline, outline_path):
        with open(
            f"{self.output_dir}/updated_template.tex", "w", encoding="utf-8"
        ) as f:
            f.write(latex)
        with open(f"{self.output_dir}/references.bib", "w", encoding="utf-8") as f:
            f.write(bibtex)
        with open(f"{self.output_dir}/citation_map.json", "w", encoding="utf-8") as f:
            json.dump(citation_map, f, indent=4)
        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, indent=4)

    def _load_context_files(self) -> Dict[str, str]:
        loaded = {}
        for name, path in self.context_paths.items():
            if os.path.exists(path):
                with open(path, "r") as f:
                    loaded[name] = f.read()
            else:
                loaded[name] = ""
        return loaded

    def _normalize_title(self, title):
        return re.sub(r"[^a-z0-9]", "", title.lower())
