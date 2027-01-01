# Design documents: Doc Explainer

What is planned and why. Change a document in the same branch as the code it describes. How the system works today is in
[`CLAUDE.md`](../../CLAUDE.md) and [`ARCHITECTURE.md`](../ARCHITECTURE.md).

| # | Document | Covers |
|---|---|---|
| D01 | [Research journey: requirements](d01-research-requirements.md) | R1 to R15 and how the notes were read |
| D02 | [Research journey: what exists today](d02-research-audit.md) | What can be reused, what is missing |
| D03 | [Research journey: design](d03-research-design.md) | Data, algorithms, API, screens |
| D04 | [Explanation levels, feedback, language](d04-explanation-levels.md) | Level, background, what feedback does, answers in another language |
| D05 | [Web pages](d05-web-pages.md) | Pages as in a browser, links inside the app |
| D06 | [Viewer lifecycle and memory](d06-viewer-lifecycle.md) | Which documents are in memory, what is kept of the others |
| D07 | [What the language model costs](d07-usage.md) | Ledger of requests, report, what is left |
| D08 | [From an answer to its passage](d08-citations.md) | Sources of an answer, links in the chat, marks in the document |
| D09 | [From a paper to a model](d09-paper-to-model.md) | The paper's model as a checked spec, graphs in Modelwright, the reader's ideas, experiments |
| D10 | [Documents for a personal assistant](d10-mcp-server.md) | MCP server: tools, whole-document questions, temporary sessions, slow answers |
| D11 | [Ask across documents](d11-ask-across-documents.md) | Questions to a collection or the library, what was searched, links to each document |
| D12 | [Knowledge that carries over](d12-carried-knowledge.md) | What is known from one document counts in the next; when two concepts are the same |
| D13 | [Daily review](d13-daily-review.md) | What is due over all documents, the session, export for Anki |
| D14 | [Equations and figures](d14-equations-and-figures.md) | Finding them on a page, symbols with links to their definitions |
| D15 | [Compare papers](d15-compare-papers.md) | One checked card for each paper, tables made from cards |
| D16 | [Literature review draft](d16-literature-review.md) | Outline, sections with sources, BibTeX in and out |
| D17 | [Search everything](d17-search-everything.md) | One box for documents, notes, highlights and conversations |
| D18 | [Definitions on hover](d18-hover-definitions.md) | Meaning of a term and where it was introduced, from the knowledge graph |
| D19 | [EPUB books](d19-epub.md) | A PDF copy with fixed pages, what is kept and what is lost |
| D20 | [Notes on the page](d20-notes-on-the-page.md) | Notes at a place in a document, their list, comments in a saved PDF |
| D21 | [Place a paper](d21-place-papers.md) | The reader's guess beside what the paper says, areas, what changed between papers, the map |
| D22 | [What happened in my field](d22-news.md) | The bell: growth of each area, the most discussed paper, what is close to the reader's papers |
| D23 | [Quick pass](d23-quick-pass.md) | One page to decide whether a paper deserves more time |
| D24 | [Tour of the app](d24-tour.md) | First start: what the tour shows, when it appears, how to see it again |
| D25 | [A new look](d25-new-look.md) | Themes, places in one window, the ribbon that shows how far the reader has read |
| D26 | [A program to run without Python](d26-binary.md) | One download of 100 to 200 MB: embeddings and Whisper without torch, packaging, first-use downloads |
| D27 | [Local or online models](d27-local-or-online.md) | For embeddings, speech to text, reading aloud and OCR: on this computer or by the reader's provider, what is sent, what a switch does |
| D28 | [Voices](d28-voices.md) | Kokoro beside Piper, choosing a voice by language, accent and male or female, hearing it first; Moonshine beside Whisper for the microphone |
| D29 | [Connect a model](d29-connect-a-model.md) | The API key given in the app, where it is kept, a service that starts without one |
| - | [Issues](ISSUES.md) | Bugs, gaps and debt (`ISS-NNNN`) |

Planned work that is not a defect is in [`TODO.md`](../../TODO.md).

**Rules**
- Write the design before the code. Requirement IDs are never reused or removed.
- When a feature is built, update its `Status:` line and tick its items in `TODO.md`.
- A new document starts with a `Purpose:` line and a `Status:` line, and gets a row in the table above.
