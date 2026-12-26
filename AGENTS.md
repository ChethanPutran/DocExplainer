# AGENTS.md: instructions for AI coding agents and contributors (Doc Explainer)

Read this before writing, changing or reviewing code. It applies to people and to every AI agent.

- **Known problems:** [`docs/design/ISSUES.md`](docs/design/ISSUES.md). **Planned work:** [`TODO.md`](TODO.md).
- **How the system works:** [`CLAUDE.md`](CLAUDE.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
- **Design of new features:** [`docs/design/`](docs/design/README.md).

## 1. What this project is

A personal document tutor: open a document in a desktop app and ask questions about it. Three packages in one repo:
`ui/` (PySide6 app) → `sdk/` (client) → `src/doc_explainer` (FastAPI service). A fourth, optional one, `mcp-server/`, lets a personal assistant use the
service, also through the SDK.

## 2. Commands

| Task | Command |
|---|---|
| Start the backend | `.venv/bin/doc-explainer-server` |
| Start the app | `.venv/bin/doc-explainer` |
| Backend tests (about 4 min) | `.venv/bin/python -m pytest tests -q` |
| SDK tests | `(cd sdk && ../.venv/bin/python -m pytest tests -q)` |
| UI tests | `(cd ui && QT_QPA_PLATFORM=offscreen PYTHONPATH=src:../sdk/src ../.venv/bin/python -m pytest tests -q)` |
| MCP server tests | `(cd mcp-server && ../.venv/bin/python -m pytest tests -q)` |
| Check a commit message | `python3 scripts/check_commit_msg.py --title "fix(api): ..."` |

Use the one `.venv` at the repo root. The suites do not depend on each other and can run side by side.

## 3. Rules that protect the owner

1. **Do not make real model calls without permission.** The keys are the owner's. Tests use the scripted model in `tests/fakes.py`.
2. **Never print, log, copy or commit** `.env`, keys, the reader's documents or their conversations. This repository is public.
3. **Private by default.** Nothing about the reader or their documents goes to an outside service except the model provider they chose.
4. The reader's own files are never modified. Exports write a copy.
5. Ask before deleting data, rewriting git history or stopping processes you did not start.

## 4. Code

- Make the smallest change that solves the task. No drive-by renames or reformatting.
- A package in `core/` imports only itself and `core.common`. It declares what it needs as a Protocol, and `orchestrator/adapters.py`
  supplies it. A test enforces this.
- The UI reaches the backend only through the SDK. Service calls run on worker threads in `WindowManager`; only the GUI thread touches widgets.
- A new API operation goes into REST, JSON-RPC and both SDK clients (sync and async). A test enforces this.
- Every default is written once, in the packaged YAML files, never repeated in code.
- Raise specific errors that say what to do. Never hide a failure behind an empty result.
- No emojis in the UI: use `gui/styles/icons.py`. Comments explain why, not what.

## 5. Tests

- Every fix or behaviour change has a test that fails without it.
- Tests use temporary folders, never `~/.doc_explainer`. No network, model downloads or real models.
- Never weaken or delete a test to make a change pass.
- Try UI changes in the running app, or say that you did not.

## 6. Documentation

- **Issues:** each bug, gap or mismatch you find gets a row in `ISSUES.md`. A fix updates the row in the same branch.
- **Design:** a new feature or a change to an interface gets or updates a document in `docs/design/`, before the code.
- **Status:** a finished item is ticked in `TODO.md`. How the system works now belongs in `CLAUDE.md`.
- A `TODO` comment in code names an `ISS-NNNN` or a `TODO.md` item.

## 7. Git, commit messages and pull requests

- Commit or push only when asked. Work on a branch, not `main`: `feat/<name>`, `fix/<name>`, `docs/<name>`.
- Stage files by name, not with `git add -A`. Keep one topic per commit.
- **No AI attribution** in commits or pull requests (`Co-Authored-By: <AI>`, "Generated with ..."). The checker rejects it in commit
  messages and pull request titles; leave it out of descriptions too.

```
<type>(<scope>): <what it does, imperative, lower case, no period, 100 characters or fewer>

<optional body: why, and what changed>

Fixes ISS-NNNN
```

- **Types:** feat, fix, docs, refactor, perf, test, build, ci, chore, revert, style.
- **Scopes (optional):** api, document, indexing, knowledge, learner, tutor, chat, llm, research, orchestrator, config, sdk, mcp, ui,
  viewer, voice, security, design, deps, docker, scripts, tests, ci. The list lives in `scripts/check_commit_msg.py`.
- For incompatible changes add `!` after the scope and a `BREAKING CHANGE:` line.
- **Pull requests:** the title uses the same format. Fill in every section of the template, with "None" where it does not apply.

Good: `fix(viewer): keep the selection while scrolling`. Bad: `Updated files.`

The format is checked twice: by a git hook when you commit, and by GitHub on every pull request to `main`. Turn the hook on once per clone:
`git config core.hooksPath .githooks && git config commit.template .gitmessage`

## 8. Before you say you are done

1. Re-read the diff: right layer, no debug code, no unrelated edits, no secrets or personal documents.
2. Run the tests for what you changed.
3. Update `ISSUES.md`, `TODO.md` and the design documents.
4. Report what you ran, what failed and what you did not check.
