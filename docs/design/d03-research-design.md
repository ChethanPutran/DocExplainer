# D03: Research journey, design

Purpose: decide how R1 to R15 are built.

Status: approved 2026-12-25 for phase 1. Built: T1-T3 (storage, planning, REST/RPC/SDK), T9, T10 and T12
(the Research window: queue, all papers, collections, progress), T15 to T18. On 2026-12-26 the owner gave T4 to T6 (prerequisites found by the
model) low priority, because the suggest buttons (T17) cover most of the need, and dropped T13 (roadmap): the recommended order is enough. The rest is planned.

## 1. Architecture
One new core package, `core/research`, which imports only itself and `core.common` (enforced by a test):

| Module | Responsibility | AI? |
|---|---|---|
| `models.py` | Dataclasses and enums | |
| `store.py` | `SqliteResearchStore`, file `research.db` | |
| `graph.py` | Pure functions: cycle check, topological order, readiness, unlocked papers | no |
| `estimate.py` | Difficulty, reading time, personal speed | no |
| `progress.py` | Collection and overall figures, projection | no |
| `grouping.py` | Suggested groups of papers, and names for them | embeddings, on this computer |
| `references.py` | Splits a reference section into entries; finds arXiv ids and DOIs | no |
| `analyzer.py` | Prerequisites and roadmap, through `JsonLLM` | yes |
| `service.py` | `ResearchService`: the operations, each one transaction | |

`orchestrator/adapters.py` supplies document structure, assumed concepts and beliefs through Protocols; `System` builds the service.
`api/research.py` is a thin `ResearchApi`, like `LearningApi`. REST, JSON-RPC and SDK follow the existing pattern.
UI: a "Research" sidebar tab (Reading Assistant) and one `ResearchWindow` with Queue, Collections, Graph and Progress tabs.

## 2. Data (new file `research.db`; no migration of existing data)
Every table is keyed by `user_id`.
- `papers`: id, title, authors, year, arxiv_id, doi, url, doc_id (empty until opened), pages, words, difficulty, status, depth, priority,
  deadline, queue_position (empty = not queued), completed_at. Unique per user on arXiv id, DOI, and normalised title.
- `dependencies`: paper, prerequisite, strength, reason, teaches, evidence, confidence, source (`ai`/`user`), state
  (`suggested`/`accepted`/`rejected`), waived.
- `collections`; `collection_papers` (position in the learning sequence).
- `reading_sessions`: paper, started_at, seconds, pages, depth.
- `known_concepts` (user-wide); `paper_concepts` (concept, why, order).
- `analyses`: document content hash, state, error. A paper is analysed once.

Opening a document links it to an existing paper by arXiv id, then DOI, then title. Deleting a document clears `doc_id`; the paper,
its history and its dependencies stay.

## 3. Finding prerequisites (one model call per paper)
1. Take title, abstract, introduction, related work and the numbered reference list from the stored structure.
2. The model answers with reference NUMBERS, strength, reason, what it teaches, confidence and a short quote.
3. Checks in code: the number must exist and the quote must occur in the text, otherwise the entry is dropped. Titles and links come from
   the paper's own reference list, never from the model's memory, so papers cannot be invented.
4. Links: arXiv id or DOI when printed; otherwise a title search link. No lookup service is contacted.
5. Results are stored as `suggested`. **A suggestion never blocks anything until accepted** (accepting = adding it to the queue or
   confirming it). Rejected suggestions do not come back.
Concepts come from `KnowledgeView.assumed()` when the document has a knowledge graph, otherwise from the same model call.
Runs on its own single worker, after the document is ready. Setting `research.analyze: auto | ask | never`.

## 4. Algorithms
- **Cycle check** on every insert or acceptance: search from the prerequisite; if it reaches the paper, refuse and name the path.
  AI edges that would close a cycle stay `suggested` with a note. All strengths count, so the whole graph stays a DAG.
- **Order**: Kahn's algorithm; ties by priority, deadline, number of papers unlocked, shorter time. Drag order is stored separately in
  `queue_position` and never edits dependencies; a paper placed before its prerequisite shows a warning.
- **Groups** (built 2026-12-26): only papers that are in no collection are looked at. Each is compared by meaning with the embedding model on this
  computer: its title, and its abstract (or first long paragraph) once its document is there. A paper that is close enough to a collection is
  suggested for it; an empty collection is compared by its name and goal. The rest are merged, closest groups first (average linkage), until no
  two groups are close enough. A prerequisite link makes two papers count as closer; it does not force them together. Papers that stay alone
  are named as such. The limit, 0.32, was measured with all-MiniLM-L6-v2 on 33 titles of 7 topics: 87% of the pairs of one topic stay
  together, 72% of the suggested pairs are right. The mistakes are neighbouring topics, which is why nothing is saved without the reader.
  A collection with few papers needs a closer match (+0.12 for one, half for two, ...): on the same titles 73 of 86 suggestions were then right for
  collections of one paper, 90 of 98 for two and 73 of 75 for three.
  A name is the words that most titles of the group share and other titles do not, else the title nearest the middle.
- **Readiness**: computed when read, never stored, so it cannot go stale. Completed or in-progress status wins; otherwise BLOCKED if an
  accepted, unwaived Required prerequisite is incomplete, else READY.

## 5. Status changes
Any status may be set by hand. Automatic: reading time sets a waiting or paused paper to IN_PROGRESS
(there is no Start button: the app notices reading by itself; Paused is set by hand). Setting READ, UNDERSTOOD or
REPRODUCED completes the paper in one transaction: close the session, save the time, compare readiness before and after, return
`{unlocked, recommendations, collections}`. No event bus: there is one consumer. Reversing a completion re-blocks dependents.

**Recommendation score**: directly unlocked by this paper, then same collection, then number of papers it unlocks, then deadline and
priority. The reason text is built from these facts plus the stored dependency reason.

## 6. Time and progress
- Minutes = words / speed(depth) x difficulty. Starting speeds: Quick 450, Normal 180, Deep 70 words/min. Difficulty 1.0 to 2.0 from
  math-symbol density and figure captions. Papers not opened yet: assumed 12 pages, marked "rough".
- Personal factor = median of actual / estimated over the last 20 finished papers of that depth, used after 3, limited to 0.4 to 2.5.
- Actual time counts only while the app has focus and there was input or page movement in the last 2 minutes.
- Projection = remaining minutes / average minutes per day over the last 4 weeks; "not enough data" when there is none.
- Overall figures count distinct papers. SKIPPED papers are left out of completion percentages.

## 7. API (REST `/v1/research/...`, same operations in JSON-RPC and the SDK)
`papers` (list/filter, add, get, update, delete), `papers/{id}/complete`, `papers/{id}/time` (seconds just read), `documents/{id}/prerequisites`
(get, analyse), `dependencies` (add, update, delete), `graph`, `queue` (get, add, reorder, remove), `collections` (create, read, update,
delete, papers, roadmap), `groups` (suggestions only, changes nothing), `concepts/known`, `progress`. Existing endpoints do not change.

## 8. UI
- **Reading Assistant** (sidebar tab): "This paper builds on 3 papers you have not read", with checkboxes, reason, quote, strength and
  confidence. Actions: Add selected, Add all, Read in order, Already read, Not a prerequisite. A dot on the tab is the only notice; no dialogs.
- **Queue**: draggable table, filters, estimates, Start/Pause, Mark as read. On completion, an inline bar offers unlocked papers.
- **One queue for each topic** (built 2026-12-26): there is no second kind of queue. A collection has its own order (`paper_ids`), the
  `recommended_order` and `read_first` (what stands before its prerequisite), both computed when read. The queue tab can show the part that
  belongs to one collection; ordering that part moves its papers among their own places, so other topics stay where they are.
- **Adding a paper by its link** (built 2026-12-26, `utils/paper_link.py`): title, authors and year come from the `citation_...` tags of the
  page the reader gave, or from doi.org for a DOI. Nothing else is asked, and nothing is saved before the reader presses Save.
- **Suggested papers** (built 2026-12-26, `utils/paper_suggestions.py`): two buttons for the selected paper, "Suggest prerequisite papers" (its
  references) and "Suggest follow-up papers" (what cites it). The reader ticks papers; only then are they added and linked, in the right
  direction. Papers already in the list are recognised, and a link that would close a circle is left out and named. See section 10 for the source.
- **Group my papers** (built 2026-12-26): a button in Collections shows the suggested groups, all ticked. The reader renames, unticks papers or
  whole groups, and saves; new groups become collections, papers for an existing collection go to its end. After a paper is added, a bar offers
  the collection it fits, if there is one, with one button. Neither ever removes or reorders papers.
- **Collections**, **Progress**: table and chart patterns from `LibraryWindow` and `ProgressWindow`.
- **Graph** (now part of the map in [D21](d21-place-papers.md), section 7): `QGraphicsView`, columns by depth, colour plus label for state; click for details, drag between nodes to add a dependency.

## 9. Errors and edge cases
No reference section: say so and offer manual entry. Model failure: stored with a Retry button; everything else keeps working. Duplicate
papers: merge action keeps both sets of dependencies unless that would form a cycle. App closed mid-session: time is saved every minute.
Another user's ids look like "not found", as elsewhere.

## 10. Choices not taken
- Extending the concept graph: per document and ordered by position; papers are neither.
- Semantic Scholar/OpenAlex in the background: would send reading habits to a third party. **Changed by the owner on 2026-12-26 for the two
  suggestion buttons only:** on a click, that paper's arXiv id, DOI or title is sent; nothing about the reader, no account, no key.
  Semantic Scholar is asked first for prerequisites (it marks the influential references), OpenAlex first for follow-ups (it sorts by
  citations); each stands in for the other. The model's own knowledge was not used because it can invent papers.
- Grouping by the language model: better names, but it sends every title to the provider, costs a call and can change between runs. Possible
  later as a button of its own. By OpenAlex topics: goes beyond what the owner allowed. By links only: most papers have none yet.
- Filing papers without asking: with only a title to go by, some would land in the wrong place unnoticed.
- A graph library: the algorithms needed are short.

## 11. Testing
Pure modules get direct unit tests (cycles, diamonds, waivers, reversal, distinct counts). Service and API tests use the real store with the
scripted model. UI tests run offscreen. One manual check with a live model on real papers.
