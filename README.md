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
*   `--llm_provider`: Explicit writing provider (`gemini`, `openai`, or `copilot`).
*   `--llm_model`: Default model for the selected provider.
*   `--llm_agent_model AGENT=MODEL`: Override `outline`, `literature`, `section`,
    `review`, `refinement`, or `formatting`; repeat for multiple agents.
*   `--llm_fusion_tier`: Optional Copilot Fusion tier (`standard`, `high`, or `max`).
*   `--literature_search`: Select `semantic_scholar` or `gemini_google`
    independently of the writing provider.

### Interactive Demo

We provide an interactive Streamlit demo for the paper generation pipeline. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

### Offline baseline tests

After installing the project dependencies, run:

```bash
python -m unittest discover -s tests -v
```

The tests mock provider and search calls; they do not require API credentials.
See the [LLM baseline and proposed contract](docs/llm-backend-contract.md).

### Selecting a writing provider

Set `LLM_PROVIDER=copilot`, `gemini`, or `openai` in the project-root `.env`
to select a provider. The process environment overrides `.env`, and
`--llm_provider` overrides both for a run. With no provider selected, the
legacy model-name routing and defaults remain in effect. Invalid values fail.
Models resolve in this order: agent override, writer/reflection stage override
(`--writer_model_name` / `--reflection_model_name`), `--llm_model`, then the
provider default. Gemini has a default; Copilot and OpenAI require explicit
models. Fusion is an explicit Copilot model choice, not a provider default.

For example, after configuring Copilot below:

```bash
python paper_writing_cli.py \
  --raw_materials_dir /path/to/materials \
  --latex_template_dir templates/cvpr2025 \
  --output_dir ./paper_output_copilot \
  --llm_provider copilot --llm_model fusion --use_plotting false
```

Copilot and OpenAI default to Semantic Scholar discovery; Gemini and legacy
runs default to Gemini Google Search. Selecting `gemini_google` explicitly
requires Gemini access even when another provider writes the paper. Semantic
Scholar receives search queries derived from the research materials; its API
key is optional but subject to its service limits. Records without a verifiable
date before the cutoff are excluded. The selected writing model screens broad
results for relevance and selects targeted citations from returned records; its
judgment is not a guarantee of relevance, so review citations manually.
Rate-limited requests are retried with bounded delays; unsuccessful discovery
fails visibly.

The configured non-plotting workflow sends figures as images. For Copilot and
OpenAI, PDF pages are rendered into PNG images for refinement: their visual
layout is retained but native PDF structure and text semantics are not.
Gemini's configured path uses native PDF input. Model image support may be
unknown until a request is made. Local `pdflatex` and `bibtex` are required
for PDF compilation. Configured workflows fail on compiler errors without
printing compiler output, which can contain research text. The frontend offers
provider and model selection and launches the same CLI.

### Optional plotting and evaluators

Plotting remains Gemini-only: Copilot and OpenAI plotting are rejected before
the workflow starts, and their image generation is not supported. Configured
Gemini plotting uses `--plotting_model_name` for text and
`--image_model_name` for diagram generation. Plotting executes
model-generated Python code with the application's local permissions; use it
only in an appropriately isolated environment with trusted inputs.

Standalone evaluators can use an explicit `WorkflowConfig`; they use its
`review` model (agent override, reflection stage, then default). Existing calls
without a configuration retain legacy routing. For example:

```python
from autoraters.lit_review_quality import rate_single_paper
from utils.workflow_config import resolve_workflow_config

config = resolve_workflow_config(provider_override="copilot", default_model="fusion")
rating = rate_single_paper("paper.pdf", workflow_config=config)
```

The citation, literature-quality, and side-by-side evaluator batch functions
also accept `workflow_config`. For Copilot and OpenAI, PDF evaluators send
rendered page images instead of native PDFs; Gemini receives native PDFs.
OpenAI PDF evaluation also includes extracted paper text, as in the legacy
OpenAI evaluators.
Configured evaluator batches run sequentially, ignoring `max_workers`, because
PyMuPDF does not support multithreading. Do not run PDF-processing calls
concurrently in threads.
Automatic output/cache filenames distinguish configured provider, review model,
and Fusion tier. If supplying an explicit output or cache path, keep results
from different configurations separate. Citation evaluation sends extracted
titles to Semantic Scholar. Explicit configured failures are surfaced rather
than converted to empty ratings. Optional workflows have offline regression
coverage but have not been verified live with these provider paths.

### Copilot setup and verification

The pinned Microsoft Copilot SDK requires Python 3.11 or newer. After installing
dependencies, prepare its runtime and authenticate with GitHub Copilot:

```bash
python -m copilot download-runtime --in-process
gh auth login
```

The SDK can also use existing Copilot CLI credentials or supported token
environment variables; see the [SDK authentication documentation](https://github.com/microsoft/copilot-sdk/blob/main/docs/auth/README.md).
An authenticated GitHub account is not proof of Copilot entitlement or model
access. Runtime downloads require network access. Models and Fusion tiers
depend on the account, policy, and runtime.

For an explicitly opted-in live smoke test, choose an available model:

```bash
COPILOT_LIVE_TEST=1 COPILOT_TEST_MODEL=fusion \
  python -m unittest discover -s tests -p test_llm_adapters.py -v
```

Optionally set `COPILOT_TEST_FUSION_TIER=standard`, `high`, or `max` when
using `fusion`. The smoke test sends a fixed, non-research prompt to Copilot
and may incur usage or charges. Other offline tests do not contact providers.
Fusion text and a synthetic image have been checked with one account; other
models and tiers have not been verified. The full Copilot paper workflow has
only been tested with mocked providers and search, not with live sample
materials. Fusion routing can vary between runs, affecting reproducibility,
latency, and usage or cost; actual model attribution is logged only when exposed.
The adapter disables tools, custom instructions, skills, hooks, and memory for
its Copilot sessions, and does not approve permission requests. The Copilot
runtime may still persist session data locally. Requests and research material
sent through an adapter are transmitted to the selected provider; inspect the
provider's data handling policies before sending sensitive material. Literature
queries are also transmitted to the selected search service.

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
