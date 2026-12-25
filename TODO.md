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

### Phase 4: graph, progress, roadmap
- [ ] **T11** Graph tab with editing (R5, R6). Done when: states visible without relying on colour; cycle attempt explained.
- [x] **T12** Progress tab (R11). Done when: matches backend figures.
- [ ] **T13** Collection roadmap (R14). Done when: uses only papers already known to the app; result can be edited.
- [ ] **T14** CLAUDE.md, ARCHITECTURE.md, full test run (R15). Done when: all three suites pass.
