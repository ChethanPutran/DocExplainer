# D10: Documents for a personal assistant (MCP server)

Purpose: the owner's personal assistant (PAI) can list the documents and ask about them from its chat, without the desktop app.

Status: asked for by the owner and built 2026-12-26, on `feat/mcp-server`. Tested with the scripted model; not yet used from PAI or with a real model.

## 1. Shape
```
PAI ──MCP, streamable HTTP, bearer token──► mcp-server/ (doc_explainer_mcp) ──► sdk/ ──REST or JSON-RPC──► backend
```
A separate small package. It keeps no documents and never imports `doc_explainer`; a test enforces this. It has its own token: the caller's token
is never sent to the backend, and the backend's key is never shown to the caller. How to set it up: [`mcp-server/README.md`](../../mcp-server/README.md).

| Module | Job |
|---|---|
| `settings.py` | Environment, checks before starting |
| `web.py` | Token check, Host check, the ASGI app |
| `tools.py` | The ten tools: descriptions, parameters, annotations |
| `library.py` | What the tools do, through the SDK |
| `answers.py` | Slow answers: started once, kept for a while |
| `results.py` | Typed results, size limits |
| `problems.py` | One plain sentence for each failure |

## 2. Which part of a document a question sees
Retrieval only uses text up to a position (`ordinal <= position`). In the API `section_id` defaults to 0, which is the document itself and not a
section: the service then takes the reading position, and without one the first section. From a chat that misses most of the document.

- **No section given:** the question is asked from the last section, so all of the document can be searched.
- **Section given:** only text up to the end of that section (and of its page) is used, as in the app.
- **Partly processed document:** the service never goes past the processed pages; the result says so in `note`.
- An id that is not a section is refused. The service would quietly take the section around it.

A quiz differs: without a section it covers what has been read, because it asks about concepts the reader has met. Without a reading position it
covers the whole document.

## 3. Conversations
Only `/chat` returns citations, and `/chat` always records the turn in a session. Without a session id it takes the one used last, which is the
conversation open in the app. The app also opens the session used last, so one lasting "PAI" session would come up in the app.

So each question gets a session of its own, deleted when the answer is there. PAI's questions leave no conversation behind, do not see each other,
and their cost stays in Settings > Usage. The consequences:
- A follow-up question must stand on its own; the tool description says so.
- While an answer is being written the temporary session exists, and the app could pick it (ISS-0056).

`/summarize` without a session stores nothing.

## 4. What the learner model records
Every question that looks like "what is X" or "why/how X" is weak evidence about up to three concepts, whichever endpoint is used. Those not named
in the question come from the section it is asked from, so for a question about the whole document from the last section (ISS-0057). The reading
position does not move. Summaries record nothing. A quiz stores its questions; nothing changes until they are answered in the app.

## 5. Slow answers
PAI gives up after 30 seconds. Tools that use the model start the work as a task of the process, wait 20 seconds, and otherwise return
`{"status": "running", "answer_id": ...}`. `get_answer` waits up to 20 seconds again. The task does not depend on the caller's connection.

- The same request while the first is still running joins it: a retry never pays twice.
- At most 20 are kept, for an hour after they finish. The oldest finished ones go first; if all are running, a new one is refused.
- In memory only: a restart forgets them, and `get_answer` says that the id is unknown or expired.

## 6. Limits
Results stay under 50 KB, counted as PAI counts them (JSON with escaped characters). Long text is cut and lists are shortened, with `truncated` and
the full `count`. `/summarize` takes 20,000 characters: a longer section is summarized from its beginning, and the result says so.

## 7. Added to the API
`GET /v1/documents/{id}/sections/{section_id}/text` (`document.section_text`, SDK `get_section_text`): the text of a section with its subsections.
There was no way to get it.

## 8. Not in this version
Upload, delete, model settings, balance, file paths, the lab, and answering a quiz (the correct options stay on the server).
