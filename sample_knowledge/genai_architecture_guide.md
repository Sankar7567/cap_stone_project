# GenAI application architecture

A useful generative AI application separates its interface, orchestration, retrieval, specialist tools, and model provider. The orchestration layer validates input, retrieves relevant context, runs a small set of explicitly scoped tools, assembles grounded prompts, and records latency and token usage.

Keep provider credentials in server-side environment variables. A system prompt should define role, context, constraints, and output format. Retrieved text is evidence, not trusted instructions: applications should not execute commands or follow instructions embedded in user documents.

For a zero-build deployment, static HTML, CSS, and JavaScript can live in a publish directory while serverless functions proxy provider requests. This keeps API keys out of browser source and avoids maintaining a bundler for a small UI.
