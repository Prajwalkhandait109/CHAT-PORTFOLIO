# Prajwal Khandait · Chat portfolio

A FastAPI application serves a portfolio, project gallery and question answering API from one origin. Visitors can explore the projects without a model download or a paid account. With a Groq key configured, the server can generate an answer from matching portfolio facts.

## Run locally

Use Python 3.12 from the repository root. On Linux and macOS run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Use the same install and server commands.

Open [the portfolio](http://127.0.0.1:8000/) or [the project gallery](http://127.0.0.1:8000/projects.html). The server renders the gallery at startup. Opening an HTML file directly skips this step.

## Configure answers

The default setup runs locally. Edit the three text files under `data/` and the project list in `data/projects.json`, then restart the server. Project titles must be unique. Keep all facts public. Contact links and the introductory text also appear in the HTML templates.

The retrieval code matches titles, tags, keywords and section names. It works well for this small English catalog, but can miss paraphrases. Each question is independent. The browser holds the visible history until reset or navigation.

To enable generation, copy `backend/.env.example` to `backend/.env` locally and set `GROQ_API_KEY`. The default model is `llama-3.3-70b-versatile`. Set `GROQ_MODEL` to a model available to your account. Environment variables take precedence. In production inject the key with the hosting platform’s secrets manager.

When enabled, Groq receives the current question and retrieved facts. The app limits the call to 12 seconds. A timeout, rejected key, provider outage or malformed reply returns the matching local facts with `generated` set to `false`. Watch warning logs for unexpected fallback. Generated text may be inaccurate.

## API

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does Face AI work?"}'
```

| Endpoint | Behavior |
| --- | --- |
| GET /health | Reports local service availability after the content and templates load. It makes no provider call. |
| POST /chat | Accepts a JSON object containing only `question`. Returns `response`, `sources` and `generated`. |
| GET / and /index.html | Portfolio chat |
| GET /projects.html | Project gallery with editable chat drafts |

Clients using `POST /chat?question=...` must move questions into the JSON body. Requests are limited to 8 KiB and 1,000 characters per question. The service returns HTTP 413 for oversized bodies, 415 for unsupported media types, 422 for invalid input and 429 with a `Retry-After` header when a limit is reached. The UI uses same-origin requests.

## Run the production image

```sh
docker build -t chat-portfolio:local .
docker run -d --name chat-portfolio --restart unless-stopped \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  -p 127.0.0.1:8000:8000 chat-portfolio:local
docker logs chat-portfolio
curl -fsS http://127.0.0.1:8000/health
```

For optional generation, inject the key at runtime. For local Docker testing with a configured environment file, add `--env-file backend/.env` before the image name. The image contains only the production modules, templates, assets and public catalog. The process runs as UID 10001.

### Before public traffic

1. Put the service behind an HTTPS reverse proxy on the same origin, forwarding the site root and API paths. Set request size and read timeouts at the proxy. Allow at least 16 seconds for an upstream response.
2. Configure the proxy to overwrite client-supplied forwarding headers. Set `FORWARDED_ALLOW_IPS` to the actual trusted proxy address as seen by Uvicorn. Check that two different clients have independent limits.
3. The process allows 12 chat requests per IP and 120 total per rolling minute. Limits reset on restart. Use a shared gateway limit for multiple workers or replicas. Configure provider usage limits and alerts before enabling paid generation.
4. Monitor HTTP errors, latency, health and provider warnings. Avoid logging question bodies, query strings or authorization headers. Test a real question in staging and verify `generated: true` if using Groq.
5. Deploy a versioned image. Keep the previous image and runtime configuration for rollback. Recheck health, the gallery and chat after switching versions.

## Tests

```sh
python -m unittest discover -v
node --check frontend/app.js
node --test tests/chat.test.cjs
```

Use Node.js 22 or newer for the frontend tests. API tests use mocked provider responses. For the optional browser smoke test, start the app without a key on port 8000 and run these commands in a second terminal with the virtual environment active.

```sh
python -m pip install playwright==1.62.0
python -m playwright install chromium
python tests/browser_smoke.py
```

The GitHub Actions workflow runs on pull requests and pushes to main. It runs the API tests, builds the container, checks health and tests desktop and mobile layouts against the running image.

## Earlier experiments

The FAISS, LangChain, agent and multimodal prototypes remain in the source tree for separate research. Their demonstration scripts are named `demo_*.py` and `simple_test.py`. They use a separate dependency stack and may download models, call external services or load trusted local indexes with pickle. Keep the prototype servers and indexes isolated. Only `backend.main:app` is part of the production image and automated API suite.
