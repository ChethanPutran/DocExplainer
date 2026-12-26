# Design documents: Doc Explainer

What is planned and why. Change a document in the same branch as the code it describes. How the system works today is in
[`CLAUDE.md`](../../CLAUDE.md) and [`ARCHITECTURE.md`](../ARCHITECTURE.md).

| # | Document | Covers |
|---|---|---|
| D01 | [Research journey: requirements](d01-research-requirements.md) | R1 to R15 and how the notes were read |
| D02 | [Research journey: what exists today](d02-research-audit.md) | What can be reused, what is missing |
| D03 | [Research journey: design](d03-research-design.md) | Data, algorithms, API, screens |
| D04 | [Explanation levels and feedback](d04-explanation-levels.md) | Level, background, what feedback does |
| D05 | [Web pages](d05-web-pages.md) | Pages as in a browser, links inside the app |
| D06 | [Viewer lifecycle and memory](d06-viewer-lifecycle.md) | Which documents are in memory, what is kept of the others |
| D07 | [What the language model costs](d07-usage.md) | Ledger of requests, report, what is left |
| D08 | [From an answer to its passage](d08-citations.md) | Sources of an answer, links in the chat, marks in the document |
| D09 | [From a paper to a model](d09-paper-to-model.md) | The paper's model as a checked spec, graphs in Modelwright, the reader's ideas, experiments |
| D10 | [Documents for a personal assistant](d10-mcp-server.md) | MCP server: tools, whole-document questions, temporary sessions, slow answers |
| - | [Issues](ISSUES.md) | Bugs, gaps and debt (`ISS-NNNN`) |

Planned work that is not a defect is in [`TODO.md`](../../TODO.md).

**Rules**
- Write the design before the code. Requirement IDs are never reused or removed.
- When a feature is built, update its `Status:` line and tick its items in `TODO.md`.
- A new document starts with a `Purpose:` line and a `Status:` line, and gets a row in the table above.
