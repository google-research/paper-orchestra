# <div align="center">🎻 PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing</div>
<div align="center">Yiwen Song<sup>1</sup>, Yale Song<sup>1</sup>, Tomas Pfister<sup>1</sup>, and Jinsung Yoon<sup>1</sup></div>
<div align="center"><sup>1</sup>Google Cloud AI Research</div>
<br><br>

PaperOrchestra is a multi-agent framework for automated AI research paper writing. It flexibly transforms unconstrained pre-writing materials (ideas and experimental logs) into submission-ready LaTeX manuscripts, including comprehensive literature synthesis and generated visuals, such as plots and conceptual diagrams.

Acting like an orchestrated team of specialized agents, it handles outline generation, literature review, section writing, content refinement, and plotting to close the gap between raw research materials and submission ready papers.

<div align="center">
  <img src="assets/overview.png" alt="PaperOrchestra Overview" width="90%"/>
</div>

## Key Features

- **Multi-Agent Pipeline**: Orchestrates specialized agents (Outline, Literature Review, Section Writing, Content Refinement, Plotting) for end-to-end paper generation.
- **Comprehensive Literature Synthesis**: Automatically searches, prioritizes, and integrates relevant literature into the manuscript.
- **Visuals Generation**: Generates plots and supports the inclusion of conceptual diagrams.
- **LaTeX Automation**: Produces submission-ready LaTeX manuscripts adhering to target conference templates.

## Installation

1.  **Environment Setup**: The project relies on a Conda environment named `paper_orchestra`. You can set up a similar environment with Python 3.11 and install the required dependencies.
    ```bash
    conda create -n paper_orchestra python=3.11
    conda activate paper_orchestra
    pip install -r requirements.txt
    ```

2.  **Environment Variables**: Create a `.env` file in the root of the project and add your API keys:
    ```env
    # Add keys if you have them, otherwise leave them empty
    # You need to specify related keys if you want to use the model
    # For example, if you want to use Gemini models, you need to specify either VERTEX_AI_PROJECT and VERTEX_AI_LOCATION, or GEMINI_API_KEY
    # If you want to use OpenAI models, you need to specify OPENAI_API_KEY
    
    SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key
    OPENAI_API_KEY=your_openai_api_key
    VERTEX_AI_PROJECT=your_vertex_ai_project
    VERTEX_AI_LOCATION=your_vertex_ai_location
    GEMINI_API_KEY=your_gemini_api_key

    # if you want to run demo and send emails to yourself at the end, set these 2 fields as well
    SMTP_EMAIL=your_email
    SMTP_PASSWORD=your_password
    ```

## Dataset

The dataset used for paper generation is **not included** in this code repository. It will be released separately at a later date.
Once available, you should download the dataset and place it under the `datasets/` directory.

## Usage

You can run the paper generation pipeline using the provided bash script or directly via the Python CLI.

### Using the Bash Script
```bash
./paper_writing_cli.sh
```

### Using the Python CLI directly
```bash
python paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir /path_to_your_latex_template/ \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting true
```

### Key Arguments
*   `--raw_materials_dir`: (Required) Directory containing the raw materials (e.g., idea and experimental log).
*   `--latex_template_dir`: (Required) Directory containing the LaTeX template (e.g., `templates/cvpr2025`).
*   `--output_dir`: Directory to output the generated paper. If not specified, an automatic folder with a timestamp is created.
*   `--use_plotting`: Enable the plotting agent workflow to generate figures from code (Default: `False`).
*   `--writer_model_name`: LLM for writer and literature agents.
*   `--reflection_model_name`: LLM for reflection agents.

### Interactive Demo

We provide an interactive Streamlit demo for the paper generation pipeline. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

## Candidate metadata and official-abstract recovery

The writer preserves DOI, PMID, PMCID, Semantic Scholar IDs and source URLs discovered with each candidate. Resolution uses supported IDs before the original title-search fallback. An ID match must also agree with the candidate's title/authors: a signed comment and an authors' reply can share a DOI. Conflicts remain in `lookup_diagnostics.json` with the original candidate and returned record.

When S2 has no abstract, the default path reads the same PMID from PubMed, or searches the same DOI/PMID in Europe PMC, checks the returned identity, and retains the formal abstract's provider and source URL. Responses are cached during a run. HTTP errors, no results, date exclusions, identity conflicts and records with no formal abstract are separate outcomes. A candidate with no available official abstract remains in `pending_full_text.json` with known reading routes; it is not silently discarded or cited as already read. The full abstract is retained, including text after character 1500.

To resolve already discovered candidates without calling a model, plotting or compiling LaTeX:

```bash
python literature_metadata_cli.py --candidates candidates.json --output_dir metadata_run --mode current
```

`candidates.json` is a list of records with `title`, optional `year`, `authors` (a list), `doi`, `pmid`, `pmcid`, `s2_id`, `url` and `source_urls`. Supply only identifiers actually obtained from the search results. This command resolves those candidates; it does not measure natural search discovery.

Current mode defaults to today's inclusive cutoff. Historical mode requires an explicit `--cutoff`; a supplied year/month includes that whole year/month, while `YYYY-MM-DD` includes that day. A year-only publication record cannot establish an intra-year cutoff and is reported as `date_unknown`.

Both the full writer (`--literature_source_records`) and metadata-only CLI (`--source_records`) can also accept an optional JSON list of independently verified source handoffs. Each entry carries `identifiers`, `title`/`authors`, `full_text_sources`, and, when available, `abstract` plus `abstract_source` with `source_type: formal_abstract` and a `source_url`. This is supplementary to automatic official-source recovery. A DOI-only handoff without a title cannot establish a signed source unit. Author explanations are not treated as formal abstracts. A full-text route is recorded as not yet read; this change does not claim full-text or claim-level verification.

When S2 fails or has no matching result, an already verified formal publication record can supply independent metadata. This requires the same DOI/PMID/PMCID, compatible title/authors/year, a journal and a `publication_date` whose precision satisfies the cutoff. The caller must declare `verification.source`, `identifiers`, `title`, `authors` and `publication_date` as `true`, with `verification.evidence.source_url` matching the formal source URL and a nonempty `locator`. These declarations describe checks already performed by the supplying reader; they are not a substitute for reviewing the underlying source. For example:

```json
{
  "identifiers": {"doi": "10.5555/example"},
  "title": "Example published study",
  "authors": ["Alice Example"],
  "year": 2026,
  "journal": "Example Journal",
  "publication_date": "2026-06-15",
  "metadata_source": {
    "source_type": "formal_record",
    "provider": "publisher_pdf",
    "source_url": "https://publisher.example/article.pdf#page=1"
  },
  "verification": {
    "source": true, "identifiers": true, "title": true,
    "authors": true, "publication_date": true,
    "evidence": {
      "source_url": "https://publisher.example/article.pdf#page=1",
      "locator": "Page 1, title/authors/publication date"
    }
  }
}
```

Use `abstract_source` with `source_type: formal_abstract` when also supplying a formally published abstract. Without one the record remains pending full-text reading. Source URLs require a host and must not contain user credentials. The original S2 error/no-match status survives in `provider_status` and diagnostics; no S2 ID is invented. If S2 returned a real record with a missing publication date, a same-identity verified date can resolve `date_unknown`; the original null date and S2 status are retained. Explicit date exclusions and identity conflicts are not overridden. Partial dates retain their precision: a month does not become its first day, and a cutoff within that month remains uncertain. Compatible dates from multiple formal sources refine precision while retaining both sources; contradictory dates are reported as a conflict.

The metadata outputs are `citation_map.json`, `references.bib`, `pending_full_text.json` and `lookup_diagnostics.json`. Identity and abstract provenance survive into the citation map and DOI/PMID/PMCID/S2ID/URL survive into BibTeX where supplied. No target author or paper gets a ranking boost.

Run the network- and model-free metadata tests with:

```bash
python -X utf8 -m unittest discover -s tests -v
```

## Project Structure

*   `autoraters/`: Contains scripts for automated evaluation.
*   `methods/`: Core logic for agents and pipeline execution.
*   `templates/`: LaTeX templates for target conferences, you can add your own template by creating a new subfolder under this directory.
*   `utils/`: Utility functions for API calls, PDF handling, etc.

## Citation

If you find this repo or our paper helpful, please cite it as follows:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

# Disclaimer

This is not an officially supported Google product.
