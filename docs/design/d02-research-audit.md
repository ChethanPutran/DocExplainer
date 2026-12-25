# D02: Research journey, what exists today

Purpose: record what the feature can reuse and what is missing.

Status: audit of 2026-12-25.

## Gap summary
**Reusable:** background jobs, JSON model client, document structure (with reference sections), assumed concepts, link opening (arXiv),
per-user ownership, SQLite store pattern, window/table/chart patterns, the 3 s reading timer.
**Missing:** any notion of a paper, relations between documents, collections, a queue, reading time. All state today is per document.
**Needs care:** learner beliefs are per document, and PDF equations/figures are not detected as such (see R12, R13).
**Risk to existing code:** low. The feature adds a package, a database file and endpoints; existing tables are not changed.

Searched `src`, `sdk/src`, `ui/src`, `docs` and git log for: prerequisite, dependency, topological, DAG, cycle, collection, queue,
reading list, roadmap, arxiv, citation, bibliography, references, reading time, duration, estimate. No abandoned attempt was found.
`core/agent`, `core/memory` and `core/user` exist but contain no code.

| Req | Status | Evidence | Verdict |
|---|---|---|---|
| R1 | Related only | A `References` section was found in 3 of the 4 stored PDFs sampled, as plain text; nothing parses entries. `JsonLLM.ask_json` (`core/common/ports.py`) | Build new on the existing client |
| R2 | Related only | `widgets/sidebar/sidebar.py` tabs; `recommendations_panel.py` cards | Extend the sidebar |
| R3, R5 | Not present for papers | Concept graph `core/knowledge/store.py` `relations` is per document and only points earlier to later (`views.py` `learning_path`), so it needs no cycle check | Build new; do not overload the concept graph |
| R4 | Not present | - | Build new |
| R6 | Not present | No `QGraphicsView` in the UI; `sidebar/visual.py` draws static images | Build new with Qt |
| R7, R8 | Not present | `LibraryWindow` lists documents, no grouping; `RecentFiles` maps document to local file | Build new; reuse the table pattern and file map |
| R9 | Related only | `main_window.py` `_note_reading` fires every 3 s with the current page; no time is stored | Extend |
| R10 | Not present | `LearnerTracker.record` updates concepts, not documents | Build new |
| R11 | Related only | `progress_window.py` `MasteryChart` (one document) | New view, same drawing pattern |
| R12 | Partial | `ui/gui/utils/text_utils.py` `get_reading_time`: words / 200, no other caller found | Replace with a backend estimator |
| R13 | Partial | `KnowledgeView.assumed()` = concepts used but never defined; `core/tutor/web_resources.py` builds lecture/reference search links; beliefs keyed by user AND document (`learner/store.py`) | Reuse both; add a user-wide list of known concepts |
| R14 | Not present | - | Build new |
| R15 | Exists | `test_core_independence.py`, SDK sync/async parity test, `tests/fakes.py` | Follow |

## Quality notes that affect the design
- No `equation` or `figure` nodes in the 4 stored PDFs sampled (one has 46 pages, 1364 paragraphs). Counting nodes would report zero, so
  difficulty must be measured from the text (math symbols, "Figure N" captions).
- `documents.json` (`_Registry`) is a JSON file rewritten whole: fine for documents, wrong for a queue edited often. Use SQLite.
- The ingest worker handles one job at a time. Analysis must not wait behind a long ingest or delay one.
- Not determined: how well the configured model picks prerequisites from real papers. Needs a check with a live model (task T5).
