# D11: Ask across documents

Purpose: one question to a collection or to the whole library, answered from several documents, with a link to the passage in each.

Status: built 2026-12-26 on `feat/ask-library` (A1 to A3), with the proposals of section 9. Tried in the running app with the real model 2026-12-27.
Differences from the text below:
- Searching 50 documents of 60 passages each takes about 110 ms, so the loop stays.
- Passages stand in one block for each document, under its title; the labels stay `[P3]`, as for one document.
- `partly_searched` is not a state of its own: each document has `pages` and `searched_pages`. New state `not_read`: left out by "Only what I have read".
- Conversations of the library are addressed by their id alone; only listing and creating them need `collection_id`.
- They are found by the search (D17), too. When a search finds nothing, it offers to ask the library with the same words.
- There is no toolbar button: with one more, the names of the buttons no longer fit on a screen 1920 pixels wide. The ways in are Ctrl+Shift+K and buttons in the
  Library, Research and search windows.
- An exported conversation names the sources under each answer.
- The model is told which documents were searched only in part, and which part, so that it does not say "the paper does not explain this" (ISS-0072). The window "What was
  searched" makes all their pages searchable at one click. That is local work and costs no request; documents with a knowledge graph are left out, because theirs would.

## 1. What exists, what is missing
| Piece | Today | Needed |
|---|---|---|
| Search | One vector collection for each document, all with the same embedding model | Search several and merge |
| Sources | `Sources` numbers passages of one `DocumentStructure` | Passages of several documents under one numbering |
| Conversations | A session belongs to one document | A session that belongs to a collection or the library |
| Citations | `Citation(at, page, section, passage, sentence)` | The document as well |
| Scope | Collections hold papers; a paper has a `doc_id` once it is opened | Tell the reader what could not be searched |

Measured on the owner's library on 2026-12-26: 51 papers in 6 collections, but only 7 papers have a document. **Most questions to a collection will
miss most of its papers**, so saying what was searched is part of the feature, not a detail.

## 2. What a question sees
**Scope:** a collection, the whole library, or documents the reader ticks. Every id is checked against the reader's own documents; a foreign id
looks like "not found", as elsewhere.

**How far into each document:** the whole of what is processed. The rule "nothing later than the reader's position" protects somebody reading one
document from start to end. Somebody who asks a collection has stepped out of that, and the questions this is for ("which of these should I read
first?") are about unread papers. The MCP server decided the same for questions without a section ([D10](d10-mcp-server.md), section 2). A switch
"Only what I have read" limits each document to the reader's furthest position, and leaves out documents without one.

**Pages not processed yet** cannot be found by search. The document counts as "partly searched".

## 3. Finding passages (`core/tutor/across.py`)
1. Embed the question once. A short follow-up is searched together with the question before it, as `TutorService` does now.
2. Ask each document in scope for its best 4 chunks (`VectorIndex.search`, unchanged). The scores can be compared: same model, same measure.
3. Merge: best score first, at most 4 from one document, 12 passages and 12,000 characters in all.
4. With 6 documents or fewer, each one keeps its best passage even if others score higher. Otherwise "how do these three differ?" is answered from the
   one paper that uses the words of the question.
5. Before the passages, each document that is used is introduced by title, authors, year and (6 documents or fewer) its abstract from `DocumentSummary`.

All of this is local. The question costs **one** model call, like a question to one document.

A single shared vector collection would save the loop, but needs every document indexed again and mixes users. The loop is measured first
(task A1); above 300 ms for 50 documents this choice is looked at again.

## 4. The answer
- `LibraryTutor` in `core/tutor` reuses `MarkerFilter`, `FollowUpSplitter` and the way a level is applied. `Sources` takes a structure with each
  passage instead of one for all; for one document nothing changes.
- The prompt names the document of each passage (`[P3, "Title", page 4]`), and asks for: which document says what, disagreements stated as such, and
  "these documents do not say" when they do not. Nothing from general knowledge about a paper that is in scope but has no passage.
- `Citation` gets `doc_id` and `title`. Both are empty for questions to one document, so stored messages stay valid.
- **Level:** the one chosen in the chat; on `auto`, beliefs about concepts named in the question, from all documents, once [D12](d12-carried-knowledge.md) is
  built, else "intermediate".
- **Evidence:** none is recorded in the first version. ISS-0057 shows what goes wrong when a question is credited to concepts it does not name.

**Coverage** is sent with the result and shown under the answer: for each document `used`, `searched` (nothing fitted), `partly_searched` (pages 1 to N),
`not_opened` (a paper without a document) or `not_ready`. Example: "Searched 3 of 9 papers. 6 have not been opened yet."
If nothing can be searched, no model call is made and the reader is told what to open.

## 5. Conversations
`sessions.doc_id` becomes the scope of a session: a document id, `collection:<id>` or `library`. No migration. The ids of documents never contain a
colon; a test keeps it so. Ticked documents are kept in the `meta` of each question.
- Deleting a collection deletes its conversations, after a question that says so. Deleting a document keeps them: the citation then says that the
  document is gone, and the stored passage can still be read.
- Notes, summaries and export work as they do now, because they need only the session.

## 6. API
REST `/v1/library/...`, the same in JSON-RPC and both SDK clients:
| Operation | Does |
|---|---|
| `POST /library/chat/stream`, `POST /library/chat` | A question: `text`, `scope` (`collection_id`, `doc_ids`, or neither for all), `only_read`, `session_id`, `level`, `background` |
| `GET, POST /library/sessions`, `GET, PATCH, DELETE /library/sessions/{sid}` | Conversations of a scope |
| `.../notes`, `.../summary`, `.../export` | As for documents |

Events are the same as in the document chat; `done` also has `coverage`. Usage is charged as activity `library`, without a document
([D07](d07-usage.md)).

## 7. App
- "Ask this collection" in the Research window, "Ask my library" in the toolbar. Both open one window with the existing `ChatPanel`, a scope box
  and the switch "Only what I have read".
- A link reads "Short title, p. 4". A click opens the document if needed (`recent.json` knows its file), then `show_passage`. If the file is not on
  this computer any more, the stored passage is shown instead, with the reason.
- Coverage is one line under the answer; a click lists the documents, with "Open" for those not opened yet.
- Voice, equations and copy come with the panel. Snip and "my selection" are hidden: they belong to one document.

## 8. Tests
- Two documents with different facts: the prompt has passages of both, and each link has the right `doc_id` and page.
- Six documents where one scores highest everywhere: the others still have a passage.
- Another user's document in `doc_ids`: "not found", and nothing of it in the prompt.
- `only_read`: nothing after the position of each document. Partly processed: reported as such.
- No document in scope: no model call. A deleted document: old answers still open.

## 9. Decisions for the owner
1. Whole documents by default, with a switch for "only what I have read"? *Proposed: yes.*
2. A tool `ask_library` for the assistant? The tools are a contract with PAI. *Proposed: later, once this has been used in the app.*

## 10. Choices not taken
- One call for each document and one to combine them: costs N+1 calls at 10 a minute. Better for tables, which is what [D15](d15-compare-papers.md) does.
- Opening missing papers automatically: downloads and processing the reader did not ask for.
- A knowledge graph over the library: most documents have no graph (2 of 9 on 2026-12-26); search needs none.
