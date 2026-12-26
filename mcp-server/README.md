# Doc Explainer MCP server

Lets a personal assistant (PAI) list your documents and ask about them. A thin adapter: it calls the running backend through the SDK and keeps no
documents. Why it works as it does: [`docs/design/d10-mcp-server.md`](../docs/design/d10-mcp-server.md).

## Setup
From the root of the repository, in its one environment (it adds four small packages and changes none):

```bash
.venv/bin/python -m pip install -e ./sdk -e ./mcp-server
```

Make a token of its own, not the backend's key, and keep it in the environment or in `.env` (never commit it):

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

| Variable | Default | Meaning |
|---|---|---|
| `DOC_EXPLAINER_MCP_TOKEN` | none, required | What callers send as `Authorization: Bearer ...`. At least 32 characters |
| `DOC_EXPLAINER_MCP_HOST` | `127.0.0.1` | Address to listen on |
| `DOC_EXPLAINER_MCP_PORT` | `9102` | |
| `DOC_EXPLAINER_MCP_ALLOWED_HOSTS` | empty | Further names callers may use for this machine, separated by commas |
| `DOC_EXPLAINER_URL` | `http://127.0.0.1:8110` | The backend. Its own default port is 8000: set this if yours runs there |
| `DOC_EXPLAINER_API_KEY` | empty | The backend's key, if it has one |
| `DOC_EXPLAINER_USER_ID` | empty | Whose documents. Empty: the backend's default user, as in the desktop app |

**The user must be the one the app uses.** The app sends `server.user_id` from `ui_config.yaml` (Settings > Server), which is empty by default; the backend then
takes its own `DOC_EXPLAINER_USER_ID`, or `default`. So leave the variable out, or give both the same value. If you set a user id in the app, set
the same one here. An empty document list usually means a different user.

## Start
With the backend running, and the variables in `.env`:

```bash
set -a; . ./.env; set +a
.venv/bin/doc-explainer-mcp
```

It listens at `http://127.0.0.1:9102/mcp` (streamable HTTP, stateless) and does not start without a valid token. It does not read `.env` itself.

## Tools
| Tool | Parameters | Model |
|---|---|---|
| `list_documents` | `query?` (part of the title) | no |
| `get_document` | `doc_id` | no |
| `get_outline` | `doc_id` | no |
| `list_jobs` | | no |
| `get_job` | `job_id` | no |
| `get_learning_status` | `doc_id` | no |
| `ask_document` | `doc_id`, `question`, `section_id?` | yes |
| `summarize_section` | `doc_id`, `section_id` | yes |
| `make_quiz` | `doc_id`, `section_id?`, `count` (1 to 10, default 5) | yes |
| `get_answer` | `answer_id` | no, it collects |

- **Sections:** without `section_id` a question searches the whole document. With it, only the text up to the end of that section.
- **Your conversations** in the app are not touched: each question gets a temporary session that is deleted afterwards. Questions do count as weak
  evidence of what you know, as in the app.
- **Slow answers:** after 20 seconds a tool returns `{"status": "running", "answer_id": "..."}`. `get_answer` fetches the result, for about an hour and
  until the server restarts. Asking the same again while it runs does not start the model twice.
- Results stay under 50 KB; `truncated` says when something was cut.
- A quiz comes without the correct options: the backend only tells them when a question is answered, and this version has no tool for that.

## Connecting from PAI
1. In PAI's `config.yaml`: `integrations.enabled: true` and `integrations.custom_server_hosts: ["host.docker.internal"]`. Without the second, PAI
   refuses addresses that are not public.
2. PAI runs in Docker, so this server must listen where a container can reach it, and accept that name:
   ```bash
   DOC_EXPLAINER_MCP_HOST=172.17.0.1                       # Docker's address of this machine on Linux: ip addr show docker0
   DOC_EXPLAINER_MCP_ALLOWED_HOSTS=host.docker.internal
   ```
   `0.0.0.0` works too, but then the port is open to your whole network, protected only by the token over plain HTTP. On Linux the container also
   needs `extra_hosts: ["host.docker.internal:host-gateway"]` in PAI's compose file. With Docker Desktop, `127.0.0.1` is enough.
3. In PAI, add a server with the address `http://host.docker.internal:9102/mcp` and the token.

| What PAI says | Look at |
|---|---|
| Did not accept the sign-in (401) | The token |
| Sent an answer PAI cannot read (421) | `DOC_EXPLAINER_MCP_ALLOWED_HOSTS` |
| Cannot be reached | `DOC_EXPLAINER_MCP_HOST`, `extra_hosts`, a firewall |

## Tests
```bash
(cd mcp-server && ../.venv/bin/python -m pytest tests -q)
```
No network and no real model. `test_with_backend.py` runs on the real backend with the scripted model, and is skipped where the backend is not installed.
