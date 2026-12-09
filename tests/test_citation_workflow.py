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

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from methods.agents.content_refinement_agent import ContentRefinementAgent
from methods.agents.literature_review_agent import HybridLiteratureAgent, PaperData
from utils.citation_utils import load_local_citations, mark_incomplete_draft
from utils.literature_cache import LiteratureCache
from utils.llm_adapters import ConfigurationError, LLMResponse, ProviderError
from utils.scholar_utils import CitationResolutionError, ScholarlySearchError
from utils.workflow_config import resolve_workflow_config


LATEX = r"\documentclass{article}\begin{document}Research draft.\end{document}"


class CitationWorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            search_provider="openalex", dotenv_path=self.root / ".env",
        )
        self.outline = self.root / "outline.json"
        self.outline.write_text(json.dumps({"section_plan": [{
            "section_title": "Methods", "subsections": [{
                "subsection_title": "Backbone", "citation_hints": ["ViT-B"],
            }],
        }]}))
        self.cache = LiteratureCache(self.root / "cache")
        self.output = self.root / "output"
        self.record = {
            "paperId": "https://openalex.org/W123", "title": "Vision Transformer",
            "year": 2020, "authors": [{"name": "A Author"}], "abstract": "Evidence.",
        }
        self.capture = io.StringIO()
        redirect = contextlib.redirect_stdout(self.capture)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def agent(self):
        return HybridLiteratureAgent(
            str(self.root / "idea"), str(self.root / "log"), str(self.root / "template"),
            str(self.root / "guidelines"), str(self.output), workflow_config=self.config,
            literature_cache=self.cache,
        )

    def response(self, output):
        return LLMResponse("response", output, "copilot", "fusion")

    def report(self):
        return json.loads((self.output / "unresolved_citations.json").read_text())

    def test_unmatched_vit_b_continues_to_synthesis_and_preserves_repair_information(self):
        with patch("methods.agents.literature_review_agent.search_openalex_papers",
                   return_value=[self.record]) as search, patch(
            "utils.workflow_config.generate", side_effect=[
                self.response({"paper_id": None}), self.response({"query": "ViT-B"}),
                self.response(LATEX),
            ],
        ) as generate:
            self.agent().run(str(self.outline), "2024-09")
        self.assertEqual(search.call_count, 1)
        self.assertEqual(self.report()["status"], "incomplete_draft")
        issue = self.report()["unresolved_citations"][0]
        self.assertEqual(issue["hint"], "ViT-B")
        self.assertEqual(issue["source"], "section_plan[0].subsections[0].citation_hints[0]")
        self.assertIn("ERROR: Unresolved citation", self.capture.getvalue())
        self.assertIn("citation needed", generate.call_args.args[0].inputs[0].text)
        self.assertEqual((self.output / "references.bib").read_text(), "")
        updated = json.loads((self.output / "outline_v1.json").read_text())
        self.assertEqual(updated["unresolved_citations"], [issue])

    def test_one_unresolved_citation_does_not_skip_the_next_hint(self):
        outline = json.loads(self.outline.read_text())
        outline["section_plan"][0]["subsections"][0]["citation_hints"].append("original transformer")
        self.outline.write_text(json.dumps(outline))
        with patch("methods.agents.literature_review_agent.search_openalex_papers",
                   return_value=[self.record]), patch("utils.workflow_config.generate", side_effect=[
            self.response({"paper_id": None}), self.response({"query": "ViT-B"}),
            self.response({"paper_id": self.record["paperId"]}), self.response(LATEX),
        ]):
            self.agent().run(str(self.outline), "2024-09")
        self.assertEqual(len(self.report()["unresolved_citations"]), 1)
        self.assertIn("Vision Transformer", (self.output / "references.bib").read_text())

    def test_unresolved_report_survives_later_synthesis_service_failure(self):
        with patch("methods.agents.literature_review_agent.search_openalex_papers",
                   return_value=[]), patch("utils.workflow_config.generate", side_effect=[
            self.response({"query": "ViT-B"}), ProviderError("writing service unavailable"),
        ]), self.assertRaises(ProviderError):
            self.agent().run(str(self.outline), "2024-09")
        self.assertEqual(self.report()["unresolved_citations"][0]["hint"], "ViT-B")
        self.assertEqual(len(list((self.root / "cache").glob("*.json"))), 1)

    def test_authentication_rate_limit_and_service_failures_are_not_citation_misses(self):
        for status in (401, 403, 429, 503):
            with self.subTest(status=status), patch(
                "methods.agents.literature_review_agent.search_openalex_papers",
                side_effect=ScholarlySearchError(f"OpenAlex discovery failed (HTTP {status})."),
            ), patch("utils.workflow_config.generate") as generate, self.assertRaises(ScholarlySearchError):
                self.agent().run(str(self.outline), "2024-09")
            generate.assert_not_called()
            self.assertEqual(self.report()["unresolved_citations"], [])
        self.assertEqual(list((self.root / "cache").glob("*.json")), [])

    def test_failed_run_reuses_search_but_reapplies_selection_and_cutoff(self):
        with patch("methods.agents.literature_review_agent.search_openalex_papers",
                   return_value=[self.record]) as search:
            with patch("utils.workflow_config.generate", side_effect=[
                self.response({"paper_id": self.record["paperId"]}), ProviderError("offline"),
            ]), self.assertRaises(ProviderError):
                self.agent().run(str(self.outline), "2024-09")
            with patch("utils.workflow_config.generate", side_effect=[
                self.response({"paper_id": None}), self.response({"query": "ViT-B"}),
                self.response(LATEX),
            ]) as generate:
                self.agent().run(str(self.outline), "2024-09")
            self.assertEqual(generate.call_count, 3)
            with patch("utils.workflow_config.generate", side_effect=[
                self.response({"query": "ViT-B"}), self.response(LATEX),
            ]) as generate:
                self.agent().run(str(self.outline), "2019-09")
            self.assertIn("no_verified_match", self.report()["unresolved_citations"][0]["reason"])
            self.assertEqual(generate.call_count, 2)
        search.assert_called_once()

    def test_google_enrichment_requires_exact_candidate_title_and_year(self):
        candidate = {"title": "Attention Is All You Need", "year": 2017, "reason": "original"}
        task = {"section": "Methods", "focus": "original transformer", "search_type": "targeted"}
        agent = self.agent()
        agent.literature_cache = None
        for title, year in (("Attention Is Not All You Need", 2017),
                            ("Attention Is All You Need", 2018)):
            with self.subTest(title=title, year=year), patch(
                "methods.agents.literature_review_agent.search_scholarly_papers",
                return_value=[{**self.record, "title": title, "year": year}],
            ), self.assertRaises(CitationResolutionError):
                agent._enrich_and_register_paper(candidate, task, {}, "2024-09")

    def test_deduplication_does_not_bypass_identity_or_evidence(self):
        candidate = {"title": self.record["title"], "year": 2020, "reason": "original"}
        first = {"section": "Introduction"}
        second = {"section": "Methods"}
        for change in ({"abstract": ""}, {"authors": [{"name": "Other Author"}]},
                       {"year": 2021}, {"paperId": "https://openalex.org/W456"}):
            with self.subTest(change=change):
                agent = self.agent()
                registry = {}
                self.assertTrue(agent._enrich_and_register_paper(
                    candidate, first, registry, "2024-09", s2_data=self.record,
                ))
                changed = {**self.record, **change}
                if "abstract" in change:
                    self.assertFalse(agent._enrich_and_register_paper(
                        candidate, second, registry, "2024-09", s2_data=changed,
                    ))
                else:
                    with self.assertRaises(CitationResolutionError):
                        agent._enrich_and_register_paper(
                            candidate, second, registry, "2024-09", s2_data=changed,
                        )
                self.assertEqual(list(registry.values())[0].authors, ["A Author"])
                self.assertNotIn("Methods", agent.paper_sections[agent._normalize_title(candidate["title"])])

    def test_google_model_candidate_judgments_are_not_cached(self):
        agent = self.agent()
        task = {"section": "Introduction", "focus": "query", "search_type": "exploration"}
        with patch.object(agent, "_discover_candidates", side_effect=[
            [{"title": "First judgment"}], [{"title": "Second judgment"}],
        ]) as discover:
            first = agent._process_search_task_google(task, {}, "2024-09")
            second = agent._process_search_task_google(task, {}, "2024-09")
        self.assertNotEqual(first, second)
        self.assertEqual(discover.call_count, 2)

    def test_conflicting_local_repair_is_reported_without_aborting_writing(self):
        outline = json.loads(self.outline.read_text())
        outline["section_plan"][0]["subsections"][0]["citation_hints"].append("Other ViT")
        self.outline.write_text(json.dumps(outline))
        entry = {
            "hint": "ViT-B", "title": "Vision Transformer", "authors": ["A Author"],
            "year": 2020, "abstract": "Evidence.", "verified": True,
        }
        (self.root / "local_citations.json").write_text(json.dumps([
            entry, {**entry, "hint": "Other ViT", "authors": ["Other Author"]},
        ]))
        with patch("methods.agents.literature_review_agent.search_openalex_papers") as search, patch(
            "utils.workflow_config.generate", return_value=self.response(LATEX),
        ):
            self.agent().run(str(self.outline), "2024-09")
        search.assert_not_called()
        self.assertEqual(self.report()["status"], "incomplete_draft")
        self.assertEqual(self.report()["unresolved_citations"][0]["hint"], "Other ViT")
        self.assertTrue((self.output / "updated_template.tex").exists())

    def test_google_enrichment_miss_is_persisted_before_later_service_failure(self):
        agent = self.agent()
        agent.workflow_config = resolve_workflow_config(
            provider_override="copilot", default_model="fusion",
            search_provider="gemini_google", dotenv_path=self.root / ".env",
        )
        tasks = [
            {"section": "Methods", "focus": title, "context": "", "search_type": "targeted"}
            for title in ("First paper", "Second paper")
        ]
        with patch.object(agent, "_discover_candidates", side_effect=lambda task, *_: [{
            "title": task["focus"], "year": 2020, "reason": "original",
        }]), patch(
            "methods.agents.literature_review_agent.as_completed", side_effect=lambda futures: list(futures),
        ), patch("time.sleep"), patch(
            "methods.agents.literature_review_agent.search_scholarly_papers",
            side_effect=[[], ScholarlySearchError("service unavailable")],
        ), self.assertRaises(ScholarlySearchError):
            agent._execute_tasks_in_parallel(tasks, {}, {}, set(), "2024-09")
        self.assertEqual(self.report()["unresolved_citations"][0]["hint"], "First paper")

    def test_exploration_identity_conflict_does_not_skip_later_selected_papers(self):
        agent = self.agent()
        registry = {}
        agent._enrich_and_register_paper(
            {"title": self.record["title"], "year": 2020, "reason": ""},
            {"section": "Introduction"}, registry, "2024-09", s2_data=self.record,
        )
        conflict = {**self.record, "paperId": "https://openalex.org/W456",
                    "authors": [{"name": "Other Author"}]}
        valid = {**self.record, "paperId": "https://openalex.org/W789", "title": "Grounded Methods"}
        task = {"section": "Related Work", "focus": "methods", "context": "",
                "search_type": "exploration"}
        with patch("methods.agents.literature_review_agent.search_openalex_papers",
                   return_value=[conflict, valid]), patch(
            "utils.workflow_config.generate",
            return_value=self.response({"paper_ids": [conflict["paperId"], valid["paperId"]]}),
        ):
            agent._execute_tasks_in_parallel([task], {}, registry, set(), "2024-09")
        self.assertIn(agent._normalize_title(valid["title"]), registry)
        self.assertEqual(len(self.report()["unresolved_citations"]), 1)

    def test_local_repair_supplies_bibliography_without_remote_lookup(self):
        entry = {
            "hint": "ViT-B", "title": "Vision Transformer", "authors": ["A Author"],
            "year": 2020, "abstract": "Evidence.", "verified": True,
        }
        (self.root / "local_citations.json").write_text(json.dumps([entry]))
        with patch("methods.agents.literature_review_agent.search_openalex_papers") as search, patch(
            "utils.workflow_config.generate", return_value=self.response(LATEX),
        ):
            self.agent().run(str(self.outline), "2024-09")
        search.assert_not_called()
        self.assertEqual(self.report()["unresolved_citations"], [])
        self.assertIn("Vision Transformer", (self.output / "references.bib").read_text())
        paper = next(iter(json.loads((self.output / "citation_map.json").read_text()).values()))
        self.assertIn("user-verified local", paper["abstract_source"])

    def test_local_evidence_validation_and_pdf_path_confinement(self):
        entry = {
            "hint": "ViT-B", "title": "Vision Transformer", "authors": ["A Author"],
            "year": 2020, "abstract": "Evidence.", "verified": True,
        }
        invalid = (
            {**entry, "verified": False}, {**entry, "abstract": ""},
            {**entry, "publication_date": "2021-01-01"},
            {**entry, "pdf": "../outside.pdf"},
        )
        for repair in invalid:
            with self.subTest(repair=repair):
                (self.root / "local_citations.json").write_text(json.dumps([repair]))
                with self.assertRaises(ConfigurationError):
                    load_local_citations(self.root)
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((50, 50), "Vision Transformer\nA Author\nEvidence.")
        document.save(self.root / "paper.pdf")
        document.close()
        (self.root / "local_citations.json").write_text(json.dumps([{**entry, "pdf": "paper.pdf"}]))
        self.assertIn(":paper.pdf", load_local_citations(self.root)["vit-b"]["abstract_source"])
        (self.root / "local_citations.json").write_text(json.dumps([
            {**entry, "pdf": "paper.pdf", "abstract": "Unsupported evidence"},
        ]))
        with self.assertRaises(ConfigurationError):
            load_local_citations(self.root)

    def test_markers_are_visible_idempotent_and_escape_latex(self):
        issues = [{"id": "C123", "hint": "ViT_B 50% & {test}", "section": "Method"}]
        marked = mark_incomplete_draft(LATEX, issues)
        self.assertEqual(mark_incomplete_draft(marked, issues), marked)
        self.assertIn(r"[citation needed: C123]", marked)
        self.assertIn(r"ViT\_B 50\% \& \{test\}", marked)
        self.assertEqual(mark_incomplete_draft(LATEX, []), LATEX)

    def _compile_bibliography(self, titles, author="A Author", venue="Conference"):
        agent = self.agent()
        papers = [
            PaperData(
                citation_key=agent._generate_key([{"name": author}], 2020, title),
                title=title, authors=[author], venue=venue, year=2020,
                abstract="Evidence.", citation_count=0, found_in_section="Methods", reason="",
            )
            for title in titles
        ]
        bibliography = agent._generate_bibtex(papers)
        work = self.root / "bibliography"
        refiner = ContentRefinementAgent(
            str(self.root / "log"), str(self.output / "citation_map.json"),
            str(self.root / "guidelines"), work_dir=str(work), workflow_config=self.config,
        )
        (work / "references.bib").write_text(bibliography)
        keys = ",".join(paper.citation_key for paper in papers)
        (work / "paper.tex").write_text(
            r"\documentclass{article}\begin{document}\cite{" + keys
            + r"}\bibliographystyle{plain}\bibliography{references}\end{document}"
        )
        pdf = work / "paper.pdf"
        refiner._compile_latex(str(pdf), "paper")
        with pymupdf.open(pdf) as document:
            text = " ".join(page.get_text() for page in document)
        return papers, text

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX unavailable")
    def test_plain_bibliography_metadata_with_latex_characters_compiles(self):
        _, text = self._compile_bibliography(
            [r"Vision & Language: 100% #1_data {study} $cost$"],
            author="A & Author", venue="Research & Development_100%",
        )
        self.assertIn("100%", text)
        self.assertIn("$cost$", text)

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX unavailable")
    def test_case_only_citation_key_collisions_compile_with_distinct_keys(self):
        papers, text = self._compile_bibliography(
            ["Cross Attention for Vision", "Crossattention"],
        )
        self.assertEqual(len({paper.citation_key.casefold() for paper in papers}), 2)
        self.assertIn("Crossattention", text)

    @unittest.skipUnless(shutil.which("pdflatex") and shutil.which("bibtex"), "LaTeX unavailable")
    def test_compilation_restores_draft_markers_after_model_omits_them(self):
        self.output.mkdir()
        (self.output / "citation_map.json").write_text("{}")
        issue = {"id": "C123", "hint": "ViT_B", "section": "Methods", "reason": "no_verified_match"}
        (self.output / "unresolved_citations.json").write_text(json.dumps({
            "status": "incomplete_draft", "unresolved_citations": [issue],
        }))
        agent = ContentRefinementAgent(
            str(self.root / "log"), str(self.output / "citation_map.json"),
            str(self.root / "guidelines"), work_dir=str(self.root / "refine"),
            workflow_config=self.config,
        )
        source = self.root / "refine" / "candidate.tex"
        source.write_text(LATEX)
        pdf = self.root / "refine" / "candidate-output.pdf"
        agent._compile_latex(str(pdf), "candidate")
        with pymupdf.open(pdf) as document:
            text = " ".join(page.get_text() for page in document)
        self.assertIn("DRAFT", text)
        self.assertIn("not submission-ready", text)
        self.assertIn("citation needed: C123", text)
        self.assertIn("ViT B", text)


if __name__ == "__main__":
    unittest.main()
