# AI Chat Studio

An API-powered chat application for **Module 03: LLM APIs & Application Development** in the Codomax Generative AI Internship. The repository contains a dependency-free browser interface for Netlify, a serverless API proxy, and a typed Python SDK with an interactive terminal client.

The app works with no API credentials in its offline demo mode. Add a Groq or Gemini API key to connect a live model.

## Architecture

    Browser
      ├── public/index.html + styles.css + app.js
      └── POST /api/chat
              └── Netlify Function: netlify/functions/chat.mjs
                      ├── Groq Chat Completions
                      ├── Gemini generateContent
                      └── Offline mock provider

    Python terminal client: cli_chat.py
      └── src/
          ├── config.py        .env loading and model catalog
          ├── conversation.py role history, trimming, exports
          ├── llm_client.py   Groq, Gemini, mock, retries
          ├── schemas.py      Pydantic structured reply validation
          └── cost_tracker.py session token and cost ledger

The static frontend has no bundler or runtime dependencies. The API key configured in Netlify stays in the serverless function environment. A key pasted into the optional browser field is held in sessionStorage, sent to the function only for that request, and never written to localStorage.

## Module 03 objectives

| Objective | Python implementation | Netlify implementation |
| --- | --- | --- |
| 1. API authentication and environment variables | `src/config.py` loads `.env` with python-dotenv; `.env.example` documents the key names. | Function reads `GROQ_API_KEY` or `GEMINI_API_KEY` from Netlify environment variables. A session-only key override is optional. |
| 2. Conversation state, roles, and token optimization | `src/conversation.py` stores user/assistant turns separately from the active system prompt, then pins and trims context for each request. | The browser stores chat turns and instructions in localStorage. The function pins the current system instruction and retains the configured number of recent turns. |
| 3. Structured outputs, retries, and cost management | `src/schemas.py`, `src/llm_client.py`, and `src/cost_tracker.py` provide Pydantic validation, retry/backoff, token accounting, reference-price estimates, and budget checks. | The function requests JSON mode or a Gemini response schema, validates the payload, retries rate-limit and temporary server errors, and returns usage, rate-limit headers, latency, and reference cost. |
| 4. Application and live deployment | `cli_chat.py` is the interactive Python chat application. | `public/` is the responsive web app; `netlify.toml` publishes it and routes `/api/*` to the Netlify Function. |

## Models

The course handout lists Groq IDs `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`. Groq announced their shutdown for August 16, 2026, so this project uses supported replacements: `openai/gpt-oss-20b` and `openai/gpt-oss-120b`. Current supported models and rate limits are published in the [Groq model catalog](https://console.groq.com/docs/models) and [Groq rate limits](https://console.groq.com/docs/rate-limits).

Gemini defaults to `gemini-3.7-flash` with `gemini-3.1-flash-lite` as its smaller alternative. The [Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) lists free-tier availability and the standard reference prices. Provider model IDs, quotas, prices, and free-tier terms can change; check the current provider documentation before relying on a quota or cost estimate.

The dashboard and Python ledger show estimated equivalent costs using the standard per-million-token reference prices in `src/config.py` and the Netlify function. The estimate does not represent a bill, and actual free-tier usage may cost $0.

## Run the Python CLI

Requirements: Python 3.10 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    cp .env.example .env
    python cli_chat.py --provider mock

To use a live model, add one or both credentials to the local `.env` file:

    GROQ_API_KEY=your_groq_key
    GEMINI_API_KEY=your_gemini_key

Then run the CLI with the desired provider:

    python cli_chat.py --provider groq
    python cli_chat.py --provider gemini

The CLI also accepts `--model`, `--temperature`, `--top-p`, `--max-tokens`, `--history-window`, and `--json`. Its interactive commands are:

- `/system [instruction]` — read or change the active system prompt.
- `/json` — toggle validated structured JSON replies.
- `/stats` — show session tokens, estimated cost, and remaining token budget.
- `/export [path]` — export the conversation as Markdown.
- `/clear` — clear conversation and session usage.
- `/help` and `/quit`.

When the selected live provider has no configured key, the Python client uses mock mode. API keys are never stored in the transcript or exported history.

## Deploy the website to Netlify

1. Push this repository to GitHub. The repository URL supplied for this project is [Sankar7567/llm_api](https://github.com/Sankar7567/llm_api); the project itself is named AI Chat Studio.
2. Sign in to [Netlify](https://app.netlify.com) with the GitHub account that can access the repository.
3. Select **Add new site → Import an existing project → GitHub**, then choose `Sankar7567/llm_api` and the `main` branch.
4. Netlify reads `netlify.toml`: the publish directory is `public`, the functions directory is `netlify/functions`, and the function route is `/api/chat`. No frontend build command or build plugin is needed.
5. In the site settings, add one or both environment variables:
   - `GROQ_API_KEY`
   - `GEMINI_API_KEY`
6. Deploy the site. Without either server-side key, the site still responds in Offline Demo mode. The model selector also lets a reviewer paste a personal key for the current browser session.
7. Copy the resulting `https://<site-name>.netlify.app` URL into the Module 03 submission and LinkedIn post.

### Local Netlify preview

Netlify CLI runs the static site and serverless function together:

    npm install --global netlify-cli
    netlify dev

Set `GROQ_API_KEY` or `GEMINI_API_KEY` in the shell before running Netlify CLI to exercise a live provider. The Python CLI reads the local `.env` file.

## Verification

Run the Python unit tests and check the function syntax:

    python3 -m unittest discover -s tests -v
    node --check netlify/functions/chat.mjs

The tests cover dotenv loading, message assembly, active system instructions, sliding-window trimming, JSON parsing (including fenced JSON), retry-after handling, API key errors, token budget enforcement, reference cost estimates, and mock chat turns.

## Security and privacy

- Never commit `.env`, API keys, or `node_modules/`. The repository ignores these paths; `.env.example` contains empty values.
- Add deployment keys only through Netlify environment variables.
- The optional browser key is kept in sessionStorage for the current tab, not persisted with chat history.
- Chat history and custom instructions stay in the browser's localStorage unless a request is sent to a model provider.
- Requests to Groq or Gemini are transmitted through the Netlify Function. Review provider terms and data handling before sending sensitive material.

## Author

Kuchibhotla Sankar · [GitHub](https://github.com/Sankar7567)
