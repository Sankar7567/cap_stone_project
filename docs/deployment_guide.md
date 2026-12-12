# Netlify deployment guide

The repository is set up for Netlify's direct Git import. The static frontend has no build command.

## Import the repository

1. Push the completed repository to GitHub and confirm the default branch contains netlify.toml.
2. In Netlify, choose **Add new site → Import an existing project → GitHub**.
3. Select the repository and branch.
4. Confirm Netlify reads the repository settings:
   - Build command: leave blank.
   - Publish directory: public.
   - Functions directory: netlify/functions.
5. Deploy. Demo mode is available without an API key.

## Add live model credentials (optional)

In **Site configuration → Environment variables**, add either or both:

| Variable | Provider |
| --- | --- |
| GROQ_API_KEY | Groq |
| GEMINI_API_KEY | Google Gemini |

Trigger a new deploy after adding or rotating a key. The browser may also accept a temporary personal key; that value stays in session storage and is sent with the request. Never put a deployment credential in frontend source or commit it.

## Local preview

    npm install --global netlify-cli
    netlify dev

To use a live provider locally, export its key before starting netlify dev. Without a key, choose Demo mode.

## Routes and files

- Static site: /
- Copilot endpoint: POST /api/copilot
- Netlify function: netlify/functions/copilot.mjs
- Rewrite: /api/* → /.netlify/functions/:splat

## Troubleshooting

- **Function not found:** verify netlify.toml is at the repository root and functions are in netlify/functions/.
- **Provider authentication error:** verify the environment variable name and provider key, then redeploy.
- **429 response:** wait for the provider quota window to reset or use Demo mode.
- **GitHub tool can't read a repository:** confirm the repository is public and retry later; unauthenticated GitHub API access has rate limits.
- **Missing session documents after changing browsers:** uploaded documents are local to that browser profile and are not synchronized with Netlify.
