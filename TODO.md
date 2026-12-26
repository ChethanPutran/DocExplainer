# TODO: planned work

Planned work that is not a defect. Defects are in [`docs/design/ISSUES.md`](docs/design/ISSUES.md).

Rules: tick an item with its commit or PR when it is done, and link the design document or `ISS-NNNN` it comes from. Each task leaves
the app working.

## Owner actions
- [ ] Revoke the old Google API key (ISS-0001).
- [ ] Choose a main model that answers, in Settings > Model (ISS-0003).
- [ ] Decide whether to remove the old `data/`, `db/` and `output/` files from the public history (ISS-0002).
- [ ] Require the `commits` and `pr-title` checks on `main` in the GitHub branch settings, so a failing check blocks the merge.

## Research journey
Requirements: [D01](docs/design/d01-research-requirements.md). Design: [D03](docs/design/d03-research-design.md).

### Phase 1: papers, queue and collections by hand
- [x] **T1** `models.py`, `store.py` (R3, R7, R8, R15). Done when: papers unique per user by arXiv id, DOI, title; users isolated.
- [x] **T2** `graph.py`, `estimate.py`, `progress.py` (R3, R4, R11, R12). Done when: cycles refused with path; readiness, order, distinct totals and projections tested.
- [x] **T3** `service.py`, System wiring, REST/RPC/SDK for papers, dependencies, queue, collections (R4, R5, R7, R8, R15). Done when: parity test passes; document delete keeps the paper.

### Phase 2: prerequisites and completion
- [ ] **T4** `references.py` (R1). Done when: splits numbered and author-year lists from real parsed PDFs; finds arXiv ids and DOIs.
- [ ] **T5** `analyzer.py`, prerequisites (R1, R13). Done when: invented references and quotes dropped; run on 3 real papers with a live model and results reviewed.
- [ ] **T6** Analysis worker, endpoints, `research.analyze` setting (R1, R2). Done when: runs once per paper; failure can be retried; ingest not delayed.
- [ ] **T7** Sessions and completion with recommendations (R9, R10). Done when: one transaction; unlocked papers correct in chains and diamonds; reversal works.

### Phase 3: reading assistant, queue and collections in the app
- [ ] **T8** Reading Assistant tab (R2, R13). Done when: all actions in the notes; no dialogs.
- [x] **T9** `ResearchWindow` with Queue; time tracking on the reading timer (R8, R9). Done when: drag order persists; idle time not counted.
- [x] **T10** Collections tab, completion bar (R7, R10). Done when: paper in two collections shown once in totals.

- [x] **T15** A collection as a queue of its own: recommended order, warnings, topic selector on the queue (R7, R8). Done when: ordering one
  topic leaves the others in place.

- [x] **T16** Add a paper by its link: details filled in from the page. Done when: arXiv, DOI and common paper sites work; failures are explained.

- [x] **T17** Suggest prerequisite and follow-up papers for a paper, from public citation indexes (R1). Done when: nothing is sent without a
  click; ticked papers are added and linked in the right direction; a circle is refused and explained.

- [x] **T18** Suggest how to group papers into collections, and a collection for a new paper (R7). Done when: works on this computer only; nothing
  is saved without a click; existing collections keep their papers and order.

### Phase 4: graph, progress, roadmap
- [ ] **T11** Graph tab with editing (R5, R6). Done when: states visible without relying on colour; cycle attempt explained.
- [x] **T12** Progress tab (R11). Done when: matches backend figures.
- [ ] **T13** Collection roadmap (R14). Done when: uses only papers already known to the app; result can be edited.
- [ ] **T14** CLAUDE.md, ARCHITECTURE.md, full test run (R15). Done when: all three suites pass.

## Usage and citations
- [x] **U1** What the model cost: total, by document, conversation, activity, model and day; what is left of a balance (D07). Done when: the
  reported cost of answers and streams is recorded; estimates are marked; nothing about the text is stored.
- [x] **U2** Links from an answer to the passage it rests on (D08). Done when: a click shows the paragraph marked and its best sentence more
  strongly, in every viewer; a marker for a passage that was not given never becomes a link; copies, voice and exports have no markers.

## From a paper to a model (Modelwright)
Asked for by the owner 2026-12-26 for vision, tabular and language models. Design: [D09](docs/design/d09-paper-to-model.md). Modelwright's
side: `../modelwright/feature-work/paper-models-2026-12-26/01-requirements.md` (built in another session).
- [x] **M1** Backend, API, SDK: spec with checked quotes, baseline and variant graphs with validation and repair, links, experiments through
  Modelwright (`core/lab`, `orchestrator/modelwright.py`). Done when: scripted model and fake Modelwright tests pass over both protocols.
- [ ] **M2** Lab panel in the app (D09 §5): the spec as a form with page links, Create in Modelwright, Open in Studio, Add my idea,
  experiments with mean, interval and the paper's numbers. Done when: tried in the running app.
  Built 2026-12-26 (sidebar tab "Paper to model", `ui/tests/test_lab_panel.py`, looked at rendered offscreen in the light and dark
  themes); NOT yet tried in the running app against a real Modelwright, so still open.
- [ ] **M3** Run against a running Modelwright (port 8100) once its A1, A2, F2 and F5 are in; check the contract, then experiments end to end.
- [ ] **M4** Try three real papers (one vision, one tabular, one language model) with a live model, with the owner's permission; review the
  specs and graphs, and tune the prompts.
- [ ] **M5** Make extract and build background jobs if they outgrow a request (ISS-0053).

## Documents for a personal assistant (MCP)
Asked for by the owner 2026-12-26. Design: [D10](docs/design/d10-mcp-server.md).
- [x] **P1** MCP server in `mcp-server/` with ten tools, and the text of a section in the API. Done when: a real MCP client gets every tool's result
  from the real backend with the scripted model; a slow answer costs one model call.
- [ ] **P2** Use it from PAI with a real model, with the owner's permission.
- [ ] **P3** Answer a quiz from the assistant. Needs a tool that is not in the first version.

## Later: learn the explanation level from feedback
Asked for by the owner; to be done after the research journey. Write a design first.
- [ ] **L1** Record each verdict with what the answer was like: level, length, topic, kind of question, also when no concept is involved.
  Nothing can be learned without it. Done when: stored per user, private, deleted with the document.
- [ ] **L2** For "Match what I know", choose the level with a contextual bandit (for example Thompson sampling) instead of a fixed rule. A bandit
  is the kind of reinforcement learning that fits: one choice, one reaction, few examples. Start from today's rule, and let quiz results count
  as well as clicks. Done when: in simulated readers it beats the fixed rule within about 20 verdicts, and never moves more than one level at once.
- [ ] **L3** Show what was learned ("you prefer shorter answers on this topic") with a way to reset it. A level the reader chose always wins.
