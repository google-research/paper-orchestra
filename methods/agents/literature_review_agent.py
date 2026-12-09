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
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict
from pydantic import BaseModel
from google.genai import types  # type: ignore

from methods.prompts.literature_review_agent import (
    literature_review_agent_writter_prompt,
)
from utils.gemini_utils import call_gemini_with_contents, parse_gemini_latex_results
from utils.scholar_utils import s2_title_search, search_scholarly_papers
from utils.llm_adapters import InvalidOutputError, ProviderError, TextInput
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
    ):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.model_name = model_name
        self.max_workers = max_workers
        self.workflow_config = workflow_config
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
        if self.workflow_config and not unique_papers_registry:
            raise ProviderError("Literature discovery produced no verifiable papers before the cutoff.")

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

        if self.workflow_config and self.workflow_config.search_provider == "semantic_scholar":
            self._safe_print("   🔎 Discovering papers with Semantic Scholar...")
            for task in active_tasks:
                records = search_scholarly_papers(
                    task["focus"], limit=10 if task["search_type"] == "targeted" else 15
                )
                records = [
                    record for record in records
                    if self._is_verified_before_cutoff(record, cutoff_date)
                ]
                if not records:
                    if task["search_type"] == "targeted":
                        raise ProviderError("A required targeted citation could not be found before the cutoff.")
                    self._safe_print(f"      No results for {task['search_type']} search.")
                if records and task["search_type"] == "targeted":
                    candidates = [
                        {"paper_id": record.get("paperId"), "title": record.get("title"),
                         "year": record.get("year"), "abstract": record.get("abstract")}
                        for record in records if record.get("paperId")
                    ]
                    if not candidates:
                        raise InvalidOutputError("Targeted search returned no verifiable paper IDs.")
                    selection = generate_for_agent(
                        self.workflow_config, "literature",
                        (TextInput(
                            "Choose the one exact paper matching the citation hint from the "
                            "provided search results. If no result matches, choose null. "
                            "Return JSON with one field, paper_id, containing the chosen ID or null.\n"
                            + json.dumps({"hint": task["focus"], "context": task["context"],
                                          "candidates": candidates})
                        ),), "json",
                    ).output
                    if not isinstance(selection, dict) or "paper_id" not in selection:
                        raise InvalidOutputError("Targeted citation selection returned invalid JSON.")
                    selected_id = selection["paper_id"]
                    if selected_id is None:
                        raise ProviderError("A required targeted citation could not be matched.")
                    else:
                        records = [record for record in records if record.get("paperId") == selected_id]
                        if len(records) != 1:
                            raise InvalidOutputError("Targeted citation selection returned an unknown paper ID.")
                elif records:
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
                for record in records:
                    if not record.get("title") or not record.get("year"):
                        self._safe_print("      Skipping a record without a title or year.")
                        continue
                    candidate = {
                        "title": record["title"], "year": record["year"],
                        "reason": "Retrieved from Semantic Scholar.",
                    }
                    self._enrich_and_register_paper(
                        candidate, task, registry, cutoff_date, s2_data=record
                    )
                if task["search_type"] == "targeted":
                    title = records[0].get("title")
                    if not isinstance(title, str) or task["section"] not in self.paper_sections.get(
                        self._normalize_title(title), set()
                    ):
                        raise ProviderError("A required targeted citation could not be enriched.")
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
                try:
                    cands = future.result()
                    if cands:
                        for cand_item in cands:
                            all_candidates_with_tasks.append(
                                {"cand": cand_item, "task": task}
                            )
                except Exception as exc:
                    if self.workflow_config:
                        raise
                    self._safe_print(
                        f"      ❌ Google Search failed for '{task['focus'][:20]}...': {exc}"
                    )

        self._safe_print(
            f"   📊 Phase 1b: Semantic Scholar Enrichment (Rate-limited, sequential)..."
        )
        import time

        for item in all_candidates_with_tasks:
            # wait 1s per query to avoid SS rate limits!
            time.sleep(1.0)
            self._enrich_and_register_paper(
                item["cand"], item["task"], registry, cutoff_date
            )

    def _collect_search_tasks(self, outline: Dict) -> List[Dict]:
        tasks = []
        plan = outline.get("intro_related_work_plan", {})

        # 1. Introduction Macro-Tasks
        intro_strat = plan.get("introduction_strategy", {})
        for direction in intro_strat.get("search_directions", []):
            tasks.append(
                {
                    "section": "Introduction",
                    "focus": direction,
                    "context": f"Hook: {intro_strat.get('hook_hypothesis', '')}. Gap: {intro_strat.get('problem_gap_hypothesis', '')}",
                    "search_type": "exploration",
                }
            )

        # 2. Related Work Micro-Tasks
        rw_strat = plan.get("related_work_strategy", {})
        for sub in rw_strat.get("subsections", []):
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
                    }
                )

        # 3. Targeted Tasks (Must-Haves from Section Plan)
        blueprint = outline.get("section_plan", [])
        for section in blueprint:
            section_title = section.get("section_title", "Unknown Section")
            for subsection in section.get("subsections", []):
                sub_title = subsection.get("subsection_title", "General")
                bullets = subsection.get("content_bullets", [])
                context_str = " ".join(bullets)

                hints = subsection.get("citation_hints", [])
                for hint in hints:
                    tasks.append(
                        {
                            "section": f"{section_title} - {sub_title}",
                            "focus": hint,
                            "context": f"Must-have citation for section covering: {context_str}",
                            "search_type": "targeted",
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

        retry_count = 0
        while retry_count < 3:
            try:
                candidates = self._discover_candidates(task, outline, cutoff_date)
                if candidates:
                    return candidates
                retry_count += 1
            except Exception:
                retry_count += 1
                if self.workflow_config and retry_count == 3:
                    raise ProviderError("Google literature discovery failed after retries.") from None
        if self.workflow_config:
            raise ProviderError("Google literature discovery returned no candidates after retries.")
        return []

    def _enrich_and_register_paper(self, cand, task, registry, cutoff_date, s2_data=None):
        cand_title = getattr(cand, "title", None) or cand.get("title")
        cand_year = getattr(cand, "year", None) or cand.get("year")
        cand_reason = getattr(cand, "reason", None) or cand.get("reason", "")

        norm_title = self._normalize_title(cand_title)

        with self.registry_lock:
            if norm_title in registry:
                if self.workflow_config:
                    self.paper_sections.setdefault(norm_title, set()).add(task["section"])
                return

        try:
            if s2_data is None:
                if self.workflow_config:
                    from thefuzz import fuzz
                    records = search_scholarly_papers(cand_title, limit=3)
                    matches = [
                        record for record in records
                        if record.get("title") and
                        fuzz.ratio(cand_title.lower(), record["title"].lower()) > 70
                    ]
                    s2_data = max(
                        matches,
                        key=lambda record: fuzz.ratio(cand_title.lower(), record["title"].lower()),
                        default=None,
                    )
                else:
                    s2_data = s2_title_search(cand_title, cand_year, cutoff_date)

            if not s2_data and self.workflow_config:
                raise ProviderError("A discovered paper could not be enriched by Semantic Scholar.")
            if s2_data:
                if self.workflow_config:
                    if not self._is_verified_before_cutoff(s2_data, cutoff_date):
                        return
                elif not self._is_paper_allowed(s2_data, cutoff_date):
                    return

                if not s2_data.get("abstract", ""):
                    if self.workflow_config:
                        self._safe_print("      Skipping a record without an abstract.")
                    return

                authors_list = [a["name"] for a in s2_data.get("authors", [])]
                j_info = s2_data.get("journal") or {}

                abstract_text = s2_data.get("abstract") or ""
                if len(abstract_text) > 1500:
                    abstract_text = abstract_text[:1500] + "... [Truncated]"

                full_obj = PaperData(
                    citation_key=self._generate_key(
                        s2_data.get("authors", []),
                        s2_data.get("year"),
                        s2_data["title"],
                    ),
                    title=s2_data["title"],
                    authors=authors_list,
                    venue=s2_data.get("venue") or ("" if self.workflow_config else "arXiv"),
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
                )

                final_norm_title = self._normalize_title(full_obj.title)

                with self.registry_lock:
                    if final_norm_title not in registry:
                        registry[final_norm_title] = full_obj
                        if self.workflow_config:
                            self._safe_print("      -> 📚 Added an enriched paper.")
                        else:
                            self._safe_print(
                                f"      -> 📚 Added enriched paper: {full_obj.title}"
                            )
                    if self.workflow_config:
                        self.paper_sections.setdefault(final_norm_title, set()).add(task["section"])
        except Exception:
            if self.workflow_config:
                raise
            pass

    @staticmethod
    def _is_verified_before_cutoff(paper: Dict, cutoff_date: str) -> bool:
        cutoff = datetime.datetime.strptime(cutoff_date, "%Y-%m").date()
        publication_date = paper.get("publicationDate")
        if publication_date:
            try:
                return datetime.date.fromisoformat(publication_date) < cutoff
            except (TypeError, ValueError):
                raise InvalidOutputError("Semantic Scholar returned an invalid publication date.") from None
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

        if response_dict["parsed_response"]:
            return response_dict["parsed_response"].get("candidates", [])
        return []

    def _synthesize_content(self, outline, papers: List[PaperData], cutoff_date: str):
        paper_keys = [p.citation_key for p in papers]
        papers_payload = [
            p.model_dump(exclude={"url"} if not self.workflow_config else None) for p in papers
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
            while unique_key in seen_keys:
                unique_key = f"{base_key}{suffix}"
                suffix = chr(ord(suffix) + 1)
            p.citation_key = unique_key
            seen_keys.add(unique_key)

            author_str = " and ".join(p.authors) if p.authors else "Unknown"
            entry_type = (
                "article" if p.journal else
                "misc" if self.workflow_config and not p.venue else "inproceedings"
            )

            entry = f"@{entry_type}{{{p.citation_key},\n  title={{{p.title}}},\n"
            if p.authors or not self.workflow_config:
                entry += f"  author={{{author_str}}},\n"
            if p.journal:
                entry += f"  journal={{{p.journal}}},\n"
            elif p.venue:
                entry += f"  booktitle={{{p.venue}}},\n"
            entry += f"  year={{{p.year}}}"
            if p.volume:
                entry += f",\n  volume={{{p.volume}}}"
            if p.pages:
                entry += f",\n  pages={{{p.pages}}}"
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
