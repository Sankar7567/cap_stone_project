# Nexus GenAI Copilot

**Module 06 · GenAI Capstone Project**

An AI engineering, study, document, and career copilot with a responsive web workspace, a Python SDK and CLI, retrieval augmented generation, specialist tools, and an observable multi-step agent.

## Live deployment

This repository is configured for a direct Netlify import: the static site is in public/, the serverless endpoint is in netlify/functions/, and netlify.toml connects /api/copilot to the function. No frontend build command or build plugin is required.

The site works immediately in **Demo mode** without API keys. The demo performs local passage retrieval, public GitHub API lookups, heuristic ATS resume reviews, and static Python complexity checks. For live model synthesis, add GROQ_API_KEY and/or GEMINI_API_KEY in Netlify site environment variables.

See the [Netlify deployment guide](docs/deployment_guide.md) for the import and environment variable steps.

## Demo video

Record a 2–3 minute walkthrough using the [demo video script](docs/demo_video_script.md). Add the shareable recording link here after it is published:

> **Demo video:** _Add your YouTube Unlisted or Google Drive link._

## Five GenAI pillars

| Pillar | Web implementation | Python implementation |
| --- | --- | --- |
| LLM API integration | netlify/functions/copilot.mjs provider routing and retries; public/app.js provider controls | src/llm_client.py, src/config.py |
| Prompt engineering | netlify/functions/copilot.mjs grounded synthesis prompt | src/prompts.py |
| RAG | netlify/functions/copilot.mjs overlapping chunks and trigram similarity; public/app.js document manager | src/rag_engine.py, sample_knowledge/ |
| Tool use | netlify/functions/copilot.mjs GitHub, ATS, and Python analysis | src/tools.py |
| Multi-step agent | netlify/functions/copilot.mjs five observable stages; public/app.js trace panel | src/agent.py, cli.py |

## Architecture

```mermaid
flowchart LR
  User --> UI["Responsive browser workspace"]
  UI -->|POST /api/copilot| Fn["Netlify Function"]
  Fn --> Understand["1. Understand goal"]
  Understand --> RAG["2. Retrieve relevant passages"]
  RAG --> Tools["3. Run selected specialist tools"]
  Tools --> Verify["4. Check available evidence"]
  Verify --> Synthesize["5. Synthesize response"]
  Synthesize -->|Demo| Demo["Grounded deterministic backend"]
  Synthesize -->|Optional key| LLM["Groq or Gemini API"]
  Demo --> Result["Answer · citations · usage · trace"]
  LLM --> Result
  Result --> UI
  UI --> Local["Browser session documents"]
```

    Browser UI → /api/copilot → Netlify Function → Retrieval / Tools → Demo or LLM → Answer + trace
           └──────────────────── Python SDK and interactive CLI ───────────────────────────┘

The **System architecture** button in the web app opens an interactive diagram. Select a component to read what it does.

## Web workspace

- Three-panel workspace: model and document controls, copilot conversation, and agent trace.
- Document manager: upload TXT, Markdown, or JSON files, or index pasted notes. Built-in sample material is ready on first load.
- Quick tests: GitHub repository inspection, RAG retrieval, Python complexity analysis, and resume bullet review.
- Structured answers: direct answer, key findings, citations, confidence, and next action.
- Telemetry: response tokens, latency, and reference cost.
- Responsive design: desktop trace panel and mobile controls drawer.

Documents remain in the browser's local storage and are included in the user's request. Personal API keys can be held in session storage for the current browser tab. Prefer Netlify environment variables for a deployed site.

## Python SDK and CLI

Python 3.10 or later:

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    cp .env.example .env
    python3 cli.py --backend demo --demo-once
    python3 cli.py --backend demo

The hash-based retrieval fallback works without downloading an embedding model. Install dependencies listed in requirements.txt to enable the optional Sentence Transformers and FAISS retrieval backend. If the model cannot load, the SDK falls back to deterministic normalized hash vectors.

Pass --embeddings to the CLI to try loading Sentence Transformers; if the model package or weights are unavailable, retrieval uses the hash fallback.

Add one or both credentials to .env to use a live model:

    GROQ_API_KEY=your_groq_key
    GEMINI_API_KEY=your_gemini_key

Then launch python3 cli.py --backend groq or python3 cli.py --backend gemini.

Interactive CLI commands:

| Command | Action |
| --- | --- |
| /ingest <path> | Add a local text or Markdown document to retrieval |
| /trace | Print the latest five-stage agent trace |
| /json | Toggle structured response output |
| /tools | List registered tools and their schemas |
| /clear | Clear conversation history and token ledger |
| /exit | Quit |

## Netlify

netlify.toml configures publish directory public, functions directory netlify/functions, Node runtime 24, and an /api/* rewrite to Netlify Functions.

For a local preview, install the Netlify CLI and run:

    npm install --global netlify-cli
    netlify dev

Set provider keys in the shell before netlify dev to try live model responses. The demo provider needs no account or credential.

## Repository layout

    public/                  Static browser UI
    netlify/functions/       Serverless copilot endpoint
    src/                     Python SDK modules
    sample_knowledge/        Built-in RAG documents
    docs/                    Architecture, deploy and demo guides
    tests/                   Python SDK and capstone tests
    cli.py                   Interactive terminal copilot

## Verification

    python3 -m unittest discover -s tests -v
    python3 cli.py --demo-once
    node --check netlify/functions/copilot.mjs

The tests cover chunking and normalized retrieval, generated tool schemas, GitHub / ATS / AST tools, structured Pydantic replies, provider retries, and the five-stage agent flow.

## Safety and privacy

- Never commit .env, browser keys, or Netlify secrets.
- Browser API keys are sent only with the current request; Netlify environment keys stay server-side.
- The GitHub tool reads public repository data. Uploaded documents are not saved by the serverless function.
- ATS and code analyses are heuristics. Verify the results and do not invent resume experience or metrics.
