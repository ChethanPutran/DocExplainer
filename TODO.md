# TODO: planned work

Planned work that is not a defect. Defects are in [`docs/design/ISSUES.md`](docs/design/ISSUES.md).

Rules: tick an item with its commit or PR when it is done, and link the design document or `ISS-NNNN` it comes from. Each task leaves
the app working.

## Owner actions
- [x] Revoke the old Google API key (ISS-0001). Done by the owner 2026-12-29.
- [x] Choose a main model that answers (ISS-0003): `deepseek/deepseek-v4-flash-0731`, now also the packaged default.
- [ ] Decide whether to remove the old `data/`, `db/` and `output/` files from the public history (ISS-0002).
- [ ] Require the `commits` and `pr-title` checks on `main` in the GitHub branch settings, so a failing check blocks the merge.

## Research journey
Requirements: [D01](docs/design/d01-research-requirements.md). Design: [D03](docs/design/d03-research-design.md).

### Phase 1: papers, queue and collections by hand
- [x] **T1** `models.py`, `store.py` (R3, R7, R8, R15). Done when: papers unique per user by arXiv id, DOI, title; users isolated.
- [x] **T2** `graph.py`, `estimate.py`, `progress.py` (R3, R4, R11, R12). Done when: cycles refused with path; readiness, order, distinct totals and projections tested.
- [x] **T3** `service.py`, System wiring, REST/RPC/SDK for papers, dependencies, queue, collections (R4, R5, R7, R8, R15). Done when: parity test passes; document delete keeps the paper.

### Phase 2: prerequisites and completion
T4 to T6 have **low priority** (owner, 2026-12-26): adding prerequisites by hand and the suggest buttons (T17) cover most of the need.
- [ ] **T4** (low priority) `references.py` (R1). Done when: splits numbered and author-year lists from real parsed PDFs; finds arXiv ids and DOIs.
- [ ] **T5** (low priority) `analyzer.py`, prerequisites (R1, R13). Done when: invented references and quotes dropped; run on 3 real papers with a live model and results reviewed.
- [ ] **T6** (low priority) Analysis worker, endpoints, `research.analyze` setting (R1, R2). Done when: runs once per paper; failure can be retried; ingest not delayed.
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
- [x] **T11** Graph tab with editing (R5, R6). Designed as the "Read first" view of the map in [D21](docs/design/d21-place-papers.md) (J4). Done when: states visible without relying on colour; cycle attempt explained.
- [x] **T12** Progress tab (R11). Done when: matches backend figures.
- **T13** Collection roadmap (R14). **Dropped** by the owner 2026-12-26: the recommended order with its warnings (T15) is enough. Not built.
- [x] **T14** CLAUDE.md, ARCHITECTURE.md, full test run (R15). Done when: all three suites pass.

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
- [ ] **M6** A Modelwright project for each paper (D09 §5a): models and experiments remember theirs, `lab_projects`, `lab_project`,
  `set_lab_project`, the project list in the Model tab. Done when: tested over both protocols and with the fake Modelwright, and tried in the app.
  Built 2026-12-29 (`tests/test_lab.py`, `ui/tests/test_lab_panel.py`, looked at offscreen); NOT yet tried in the running app, so still open.
- [ ] **M7** Replace the REST adapter (`orchestrator/modelwright.py`) with Modelwright's SDK once it is on PyPI, runs on Python 3.10, takes a
  project per call, and lists projects and capabilities (owner 2026-12-29: REST until then).

## Documents for a personal assistant (MCP)
Asked for by the owner 2026-12-26. Design: [D10](docs/design/d10-mcp-server.md).
- [x] **P1** MCP server in `mcp-server/` with ten tools, and the text of a section in the API. Done when: a real MCP client gets every tool's result
  from the real backend with the scripted model; a slow answer costs one model call.
- [ ] **P2** Use it from PAI with a real model, with the owner's permission.
- [ ] **P3** Answer a quiz from the assistant. Needs a tool that is not in the first version.

## Library and papers (proposed 2026-12-26)
Asked for by the owner. Designs D11 to D16; the decisions at the end of each are the owner's and come before the code. Suggested order: K0, then D11, D12, D13;
B1 can be built at any time; D14 and D15 do not depend on the others; D16 needs D15.

### Ask across documents ([D11](docs/design/d11-ask-across-documents.md))
- [x] **A1** Search over several documents and `Sources` for several structures. Done when: time measured for 50 documents; each of up to 6 documents has a passage.
- [x] **A2** `LibraryTutor`, sessions of a scope, coverage, API and SDK. Done when: links name the right document over both protocols; other users' ids are "not found".
- [x] **A3** Window, "Ask this collection", links that open the document. Done when: tried in the running app. (Tried 2026-12-27 with a live model: a source opened page 10 of the paper with its sentence marked. Found ISS-0072.)

### Knowledge that carries over ([D12](docs/design/d12-carried-knowledge.md))
- [x] **K0** Fix ISS-0058 and ISS-0060. Done when: deleting removes learner records; beliefs follow the names when a graph is built again.
- [x] **K1** A labelled set of same and different concepts, and the limits measured on it. Done when: figures are in D12; wrong matches are rarer than 1 in 50.
- [x] **K2** `carry.py`, `SameConcept`, `carried_from`, "Not the same". Done when: one quiz answer is never counted twice; switched off, results are as today.
- [ ] **K3** Shown in Progress and in the tutor's prompt. Done when: tried in the running app.

### Daily review ([D13](docs/design/d13-daily-review.md))
- [x] **V1** `schedule.py` from graded answers (ISS-0059). Done when: asking about a concept does not postpone its review; one document and all agree.
- [x] **V2** Review over all documents, questions in fives. Done when: 15 questions from 3 documents are 3 calls.
- [ ] **V3** Review window and toolbar number. Done when: tried in the running app.
- [ ] **V4** Export for Anki. Done when: imported in Anki twice without doubles.

### Equations and figures ([D14](docs/design/d14-equations-and-figures.md))
- [x] **E1** `regions.py`. Done when: 18 of 20 equations and 8 of 10 figures in 3 real papers are framed correctly; ordinals are unchanged.
- [x] **E2** `core/common/quotes.py`, moved out of `core/lab`. Done when: the lab's tests pass unchanged.
- [x] **E3** Explanation with checked quotes, stored, API and SDK. Done when: an invented quote has no link; a second request makes no call.
- [x] **E4** Frames and card in the app. Done when: tried in the running app, with a live model and the owner's permission. Tried 2026-12-27 on two equations of two papers; figures and the pointer on a real screen were not tried.

### Compare papers ([D15](docs/design/d15-compare-papers.md))
- [x] **C1** Cards with checked entries (needs E2), store, API and SDK. Done when: "not stated" and "not read yet" are told apart; the reader's changes survive.
- [x] **C2** Comparisons, own columns, export. Done when: a new column costs one call for each paper; formulas in CSV are harmless.
- [ ] **C3** Table in the Research window. Done when: tried on 5 real papers with a live model and the owner's permission, each cell checked. (Built and tested off screen 2026-12-26. Five
  real papers read with a live model 2026-12-27: 5 requests, 14 to 18 s each; one entry of all had a quote that is not in the paper and was marked. The window was tried the same day with these five; not every cell was checked by a person.)

### Literature review ([D16](docs/design/d16-literature-review.md))
- [x] **B1** BibTeX in and out. Done when: a Zotero export goes in and out without loss; keys never change. (Tested with entries written like those of Zotero and Google Scholar, 2026-12-27; not yet with a file of your own.)
- [x] **B2** Outline. Done when: every chosen paper is placed or named as not used.
- [x] **B3** Sections with sources and marks, `MarkerFilter` in `core/common`. Done when: a statement without a source is marked; edited text is never overwritten.
- [ ] **B4** Window and export. Done when: tried on 5 real papers with a live model and the owner's permission, each statement checked. (Built and tested off screen 2026-12-27; tried in the app with a live model the same day: outline and two sections about 5 papers in 51 s, each with sources, three sentences marked to look at. Sixteen numbers were found in the papers; the other statements were not checked one by one.)

### Place a paper, and the map ([D21](docs/design/d21-place-papers.md))
Approved by the owner 2026-12-27, with the proposals of the design.
- [x] **J1** Areas, placements and relations: store, API and SDK, without a model. Done when: relations change neither readiness nor order; deletions do what D21 says.
- [x] **J2** Reading a paper for its placement (after C3 was tried; seven real papers 2026-12-27). Done when: the guess is never in the request; invented works and quotes are caught.
- [x] **J3** Form with guess, comparison and saving. Done when: tried in the running app on 5 real papers with a live model and the owner's permission.
- [x] **J4** Map with both views, which also finishes T11. Done when: states are visible without colour; 200 papers stay usable; tried in the running app.

### The bell ([D22](docs/design/d22-news.md)) and the quick pass ([D23](docs/design/d23-quick-pass.md))
- [x] **W1** `core/news`: periods, growth, choice, summary; API and SDK. Done when: invented papers and numbers are caught; a period gets one issue.
- [x] **W2** Getting the lists, the bell, the window, the setting. Done when: one real issue was compared with arXiv and Hugging Face; tried in the running app.
- [x] **Q1** `GET /documents/{id}/glance` and the page with its decisions. Done when: "Undo" restores status, depth and queue; tried in the running app.

### Tour of the app ([D24](docs/design/d24-tour.md))
- [x] **T1** Welcome, each button explained and pressed, completion; shown once, again from Help. Done when: skipped or finished, it stays away; tried in a real window.

## Smaller additions (proposed 2026-12-26)
Asked for by the owner. The decisions at the end of each design are the owner's and come before the code. They do not depend on each other.

### Notes on the page ([D20](docs/design/d20-notes-on-the-page.md))
- [x] **N1** Highlights that cannot lose a note (ISS-0062): `note` field, safe saving, highlighting over, clearing. Done when: no action drops a text without asking or undo.
- [ ] **N2** Writing, showing and opening notes in the PDF and text viewers. Built 2026-12-26 and tested without a screen. Done when: tried in the running app; a click beside the icon still selects text (tested).
- [x] **N3** The list in the left panel, Markdown export, comments in the saved PDF. Done when: another PDF program shows the notes (read with `mutool`); the original is unchanged.
- [x] **N4** Web pages, and bookmarks as notes. Done when: a note on a page that changed is still in the list.

### Search everything ([D17](docs/design/d17-search-everything.md))
- [x] **S1** `core/search` with FTS5, fed and cleared with documents, notes and messages; API and SDK. Done when: nothing of a deleted document is left; users isolated.
- [ ] **S2** The box (Ctrl+K), with highlights searched by the app. Done when: tried in the running app; every hit leads to its place. (Built 2026-12-26. Tried in the running app 2026-12-27: finds texts and conversations; opening every kind of hit is still to be tried.)

### Definitions on hover ([D18](docs/design/d18-hover-definitions.md))
- [x] **D1** `GET /documents/{id}/terms`, and ISS-0061 fixed. Done when: no definition from after the reader's position is returned.
- [ ] **D2** Finding terms, the small window, PDF and text viewers. Done when: tried in the running app; hovering makes no request. (Built and tested off screen 2026-12-26; still to be tried in the running app.)
- [x] **D3** Web pages. Done when: the same terms are found as in the saved copy.

### EPUB books ([D19](docs/design/d19-epub.md))
- [ ] **H1** Try the conversion with 5 real books. Done when: results are in D19 and the owner has decided on fixed pages. (Nine books tried 2026-12-27, results in D19; the decision is open.)
- [x] **H2** `epub_book.py`: checks, conversion in its own process, copy kept. Done when: broken and protected books are refused clearly; damaged scripts are noticed.
- [ ] **H3** Opening, Recent, deleting. Done when: tried in the running app with a book of more than 800 pages. (Built, tested off screen with 1618 pages 2026-12-27; still to be tried in the running app.)

### Answers in another language ([D04](docs/design/d04-explanation-levels.md#language-of-the-answers-proposed-2026-12-26-not-built))
- [x] **G1** `language` in requests, prompts, quiz and summary; translated search text; citations without a sentence. Done when: `document` leaves every prompt unchanged.
- [ ] **G2** Setting, box in the chat, a voice for each language. Done when: tried in the running app with a live model and the owner's permission. (Built and tested off screen 2026-12-27; still to be tried.)

### A new look ([D25](docs/design/d25-new-look.md))
- [x] **L1** Five themes, one typeface, no fixed colours in widgets, "Font size" works. Done when: each text passes 4.5:1 in each theme (tested); photographs of the real window looked at.
- [x] **L2** One filled button for each window; the others are plain. Done when: a test counts them.
- [x] **L3** The tutor's choices in one line under the question. Done when: every choice of before is still there (tested).
- [x] **L4** The ribbon beside the page, in the Library and in the queue. Done when: it never moves back when the reader looks something up.
- [x] **L5** Places at the left edge, the document's own bar, Library, Research, Review and News in the main window. Done when: every action of the old toolbar is reachable.
- [x] **L6** The start page: open, or go on reading. Done when: it is what an empty window shows.
- [x] **L7** Small pictures of the themes where they are chosen; ratings only when there is an answer.
- [x] **L8** The layouts inside the places and larger windows as drawn: Library, Jobs, Research, Review, News, Compare, Literature review, Quick pass, Place. Done when: compared with the drawings, screen by screen.
- [ ] **L9** Tried by hand in the running app. Done when: each place, each theme and the ribbon were used with a real document.

## A program to run without Python ([D26](docs/design/d26-binary.md), for 0.1.0.dev2)
- [x] **X0** Owner: the live view of web pages is kept, downloaded later as a pack (decided 2026-12-29, D26 section 5).
- [ ] **X1** Measure a PyInstaller build of today's app with CPU torch, and try loading WebEngine from outside the bundle. Done when: the
  sizes and the result are in D26 sections 4 and 5.
  Sizes measured 2026-12-29 (D26 section 4: 844 MB folder, 276 MB AppImage, without torch at all). Loading WebEngine from outside: NOT tried yet (with X6).
- [x] **X2** Embeddings on onnxruntime (`embeddings.engine`). Done when: torch is not imported with `onnx`, and old indexes are kept or re-embedded.
- [ ] **X3** Whisper on faster-whisper. Done when: tests pass and the microphone was tried live.
  Built 2026-12-29 (`speech_model.py`: `SpeechModel`, `read_wav`, GPU tried with a warm-up, CPU otherwise; tests pass; a sentence spoken by Piper
  came back word for word in 0.44 s on the MX350, torch not imported). The microphone itself NOT tried live, so still open.
- [x] **X4** The rumble filter without scipy. Done when: a test compares it with the old one.
- [x] **X5** The frozen app starts itself as the service (`--serve`). Done when: tested with `sys.frozen`.
  Done 2026-12-29: `scripts/frozen_entry.py` (the bundle's entry point), `local_server.server_command()`; tests in both suites, the launcher started the real service.
- [ ] **X6** The web view as a pack downloaded on request, checked, loaded at the next start. Done when: tested with the import blocked and a
  wrong checksum, and tried by hand on the AppImage.
  Built 2026-12-30 (`gui/utils/web_pack.py`, `widgets/common/web_pack_bar.py`, the pack in `scripts/build_binary.py`): pack 85 MB (.tar.xz), AppImage 272 MB.
  The frozen folder loaded the real pack and showed a live page (local server). Left: tried by the owner on the AppImage; the full UI suite.
- [x] **X7** Models downloaded on first use, with their size shown. Done when: no network gives a clear message.
  Done 2026-12-30: `defaults/models.yaml` (sizes), `speech_model.download_note` in the microphone's status, clear errors for Whisper, Moonshine and
  the embedding model; tried with `HF_HUB_OFFLINE=1`. Voices already show their size in the picker.
- [x] **X8** `scripts/build_binary.py` and the AppImage. Done when: it runs on a clean machine and the download is under 200 MB.
  The script exists (2026-12-29): clean venv, PyInstaller, trimming, smoke test, AppImage of 276 MB that starts. Left: local OCR as a pack (~40 MB),
  trimming Qt, a try on a clean machine.
  2026-12-30: local OCR is a pack (56 MB; `orchestrator/packs.py`, `PACKS` in the build): AppImage 272 -> 218 MB.
  2026-12-30: Whisper as a pack (18 MB), Qt translations and the PDF plugin out: AppImage **194 MB** (MiB, as all sizes here; 203 MB in
  decimal megabytes).
  Clean machine (2026-12-30, a bare `ubuntu:24.04` container): the AppImage's service answered `/v1/health`; the app ran (offscreen) once
  `libgl1 libegl1 libfontconfig1 libxkbcommon0 libdbus-1-3` were there, which every desktop has. Not tried on a real second computer.

- [x] **X10** Kokoro and Moonshine as packs in the program without Python (D28 section 8). Done when: Settings > Voice offers them and they load
  from the downloaded pack.
- [x] **X9** The API key given in the app ([D29](docs/design/d29-connect-a-model.md), ISS-0091). Done when: the AppImage starts without a key and
  takes one from Settings > Model without a restart.

## Local or online models ([D27](docs/design/d27-local-or-online.md))
- [x] **Y1** Find which providers offer embeddings, transcription and speech (checked 2026-12-29, D27 section 1). Done when: in the
  `providers:` table.
- [x] **Y2** Embeddings: the index records its embedder, `OnlineEmbedder`, re-embedding after a switch as a job. Done when: tested with a fake endpoint.
  Built 2026-12-29: `orchestrator/embedders.py`, `api/embeddings.py`, `GET|PUT /v1/embeddings`, Settings > Learning "Searching documents". Embedding again runs
  on its own thread, not as a pausable job (a document asked meanwhile is done first). Tried live 2026-12-29 (owner's permission): two sentences, 1536
  numbers each, 2.6 s, 15 tokens; AIRouter reported no cost, so the listed price was used. Switching in the running app: not tried.
- [x] **Y3** OCR by the vision model. Done when: tested with the scripted model, and the page count is shown before processing.
  Built 2026-12-29: `orchestrator/ocr_online.py`, `api/ocr.py` (`GET|PUT /v1/ocr`), Settings > Learning "Text of scanned pages"; a new PDF with scanned pages
  asks first with their number and cost (`MainWindow._scanned_pages_declined`). Tried live 2026-12-29 (owner's permission): a scanned page with a
  heading and two paragraphs came back word for word from `alibaba/qwen3.7-flash` in 7 s, 612 + 598 tokens, 0.0001 $. Not tried in the running app.
- [ ] **Y4** Speech to text online (`POST /v1/speech/transcribe`). Done when: tested, and tried live with the microphone.
  Built 2026-12-29 (`api/speech.py`, `widgets/voice/online_speech.py`, Settings > Voice "Speech to text"); tested with a fake provider. NOT tried live: that
  is a paid call and needs the owner's permission.
  Tried live 2026-12-29 through `OnlineSpeech` (owner's permission): a Piper-spoken question came back word for word in 4 s, 0.00024 $. The microphone in the app: not yet.
- [ ] **Y5** Reading aloud online (`POST /v1/speech/say`). Done when: tested, and tried live; the words still follow the voice.
  Built 2026-12-29 with Y4 (`OnlineEngine` plays like Piper, so `on_audio` still times the words).
  Tried live 2026-12-29 through `OnlineSpeech`: a sentence came back as 3.2 s of 24 kHz WAV in 4 s, 0.00075 $ (found ISS-0089). Through the speakers in the app: not yet.
- [ ] **Y6** Settings page "Models on this computer", with the dialogs. Done when: tried in the app; a cancelled dialog changes nothing.

## Voices ([D28](docs/design/d28-voices.md))
- [x] **Z1** Try Kokoro live: sound, speed on the CPU, size of its phonemizer. Done when: the results are in D28. (2026-12-29, D28 section 6a:
  about 1x real time here against Piper's 6.6x.)
- [ ] **Z2** `voices.yaml` and the voice picker (language, accent, male or female, Play). Done when: tested and tried in the app.
  Built 2026-12-29 with the Piper voices (tests pass; a real download was checked and synthesised). NOT tried in the running app, so still open.
- [ ] **Z3** `KokoroEngine` and an engine-neutral `voice_for`; old Piper settings keep working. Done when: tested and heard live.
  Built 2026-12-29 (`widgets/voice/kokoro_engine.py`, 46 Kokoro voices in `voices.yaml`, extra `[kokoro]`), tested with a fake model. Run with
  the real model on this computer (sound made, English and French; 0.57x, so the picker's warning shows); not yet heard through the speakers.
  Left: pieces of a sentence instead of whole ones (section 6a), to start sooner.
- [ ] **Z4** Owner: the default engines (reading aloud, microphone), after trying them.
- [ ] **Z5** Moonshine v2 as a microphone engine beside Whisper (D28 section 7). Done when: tested with fakes and tried live with the microphone.
  Built 2026-12-29 (`voice.input_engine`, `voice.moonshine_model`, extra `[moonshine]`), tested with fakes. Tried on a recorded 10 s clip:
  Moonshine tiny and Whisper base both word for word, 0.50 s and 0.43 s on this computer. Not yet tried with the microphone.

## Later: learn the explanation level from feedback
Asked for by the owner; to be done after the research journey. Write a design first.
- [ ] **L1** Record each verdict with what the answer was like: level, length, topic, kind of question, also when no concept is involved.
  Nothing can be learned without it. Done when: stored per user, private, deleted with the document.
- [ ] **L2** For "Match what I know", choose the level with a contextual bandit (for example Thompson sampling) instead of a fixed rule. A bandit
  is the kind of reinforcement learning that fits: one choice, one reaction, few examples. Start from today's rule, and let quiz results count
  as well as clicks. Done when: in simulated readers it beats the fixed rule within about 20 verdicts, and never moves more than one level at once.
- [ ] **L3** Show what was learned ("you prefer shorter answers on this topic") with a way to reset it. A level the reader chose always wins.
