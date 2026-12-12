# Nexus architecture

## Request path

1. The browser validates the prompt and sends its selected provider, model, custom instructions, history, and session documents to POST /api/copilot.
2. The Netlify Function normalizes input, loads its built-in knowledge corpus, chunks documents with overlap, and ranks passages using word and character-trigram cosine similarity.
3. The tool router selects GitHub inspection, ATS resume review, and/or Python complexity analysis from the request. The GitHub tool reads public repository metadata and its README when available.
4. The grounding check combines retrieval results and tool observations. The demo backend abstains when there is not enough evidence. Live provider synthesis receives the same evidence and instruction boundaries.
5. The function returns the answer, optional structured data, retrieved passages, tool results, token estimates, latency, provider identity, and a five-stage trace.

The trace reports stage names, tool names, short input/output summaries, and elapsed milliseconds. It does not expose hidden model reasoning.

## Sequence

```mermaid
sequenceDiagram
  actor User
  participant Browser
  participant Function as Netlify Function
  participant RAG as Retrieval
  participant Tool as Specialist tools
  participant Model as Demo / Groq / Gemini
  User->>Browser: Ask a question; optionally upload documents
  Browser->>Function: POST /api/copilot
  Function->>RAG: Chunk and rank built-in + session documents
  RAG-->>Function: Top passages and source labels
  Function->>Tool: Run selected tool(s)
  Tool-->>Function: Public GitHub / ATS / AST observations
  Function->>Model: Synthesize with evidence and instructions
  Model-->>Function: Grounded answer
  Function-->>Browser: Answer, citations, usage and trace
  Browser-->>User: Render response and stage timeline
```

## Integration matrix

| Capability | Browser and serverless | Python |
| --- | --- | --- |
| Providers | netlify/functions/copilot.mjs | src/config.py, src/llm_client.py |
| Prompt contracts | Function synthesis system prompt | src/prompts.py |
| Chunking and retrieval | Function chunkText / retrieve | src/rag_engine.py |
| Tool registry | Function tool router | src/tools.py |
| Agent | Function stage trace | src/agent.py |
| User experience | public/index.html, public/styles.css, public/app.js | cli.py |

## Hosting boundaries

public/ is a static site with no build step. Netlify runs netlify/functions/copilot.mjs as a Node serverless function. Provider secrets belong in Netlify environment settings. User-uploaded content is passed with a request and is not persisted by the function.

The Python RAG engine uses normalized Sentence Transformers embeddings and FAISS when those optional libraries and model weights are available. Its deterministic hash-vector fallback supports local evaluation without a model download.
