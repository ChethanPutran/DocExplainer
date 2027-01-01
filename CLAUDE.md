# CLAUDE.md — Doc Explainer

Shared rules for this project (code, tests, issues, commits, pull requests):

@AGENTS.md

The notes below describe the system in detail.

A personal document tutor: upload a document (pdf, epub, html, docx, txt, md, pptx), read it in a desktop app, and ask
questions in a chat. Answers are pitched to what the reader already knows. Three installable packages in one repo:

```
ui/   (doc_explainer_ui)   PySide6 desktop app   ──►  sdk/ (doc_explainer_sdk)  ──REST /v1 or JSON-RPC /rpc──►  src/doc_explainer (backend service)
```

The UI talks to the backend ONLY through the SDK; the backend runs on its own as a service
(`doc-explainer --with-server` starts it if none answers, see `gui/utils/local_server.py`; that one also stops by itself when the app is gone, `api/parent.py`); a frozen app starts its own executable with `--serve`, `scripts/frozen_entry.py`; `scripts/build_binary.py` builds the folder and the AppImage, D26). Details: `docs/ARCHITECTURE.md`.

---

## Commands

Use the ONE venv at the repo root (`.venv`); all three packages are installed in it in editable mode, so code
changes need a restart, not a reinstall (reinstall only if `pyproject.toml` dependencies/entry points change).
`ui/.venv` is stale and has no SDK: don't use it.

```bash
.venv/bin/doc-explainer-server                    # the backend (REST /v1, JSON-RPC /rpc), http://127.0.0.1:8000
.venv/bin/doc-explainer                           # the desktop UI
.venv/bin/doc-explainer --with-server --server-logs   # the UI, the backend if none runs, and a terminal with its output (logs/server.log)
.venv/bin/doc-explainer-server --init-config      # create the (commented) override files in ~/.doc_explainer/config

.venv/bin/python -m pytest tests -q               # backend, ~3.5 min (339 tests). Real System + scripted LLM, no network
(cd sdk && ../.venv/bin/python -m pytest tests -q)                                   # SDK unit tests
(cd ui && QT_QPA_PLATFORM=offscreen PYTHONPATH=src:../sdk/src ../.venv/bin/python -m pytest tests -q)   # UI, ~20 s
```

Use `.venv/bin/python`; there is no global `python`. Keep stdout greps narrow: backend logs are noisy.

---

## Architecture (backend, `src/doc_explainer/`)

```
core/common      shared types + ports (Protocols)  ← the only thing core packages may share
core/document    parse by extension → ONE DocumentStructure (document→sections→paragraphs→sentences, tables, figures)
core/indexing    chunk + embed → Chroma vector index; structure store (structure only); content store (the text)
core/knowledge   temporal knowledge graph, built section by section, only earlier→later prerequisites, replayable
core/learner     learner model: BKT per concept, evidence, diagnostic planner
core/tutor       adaptation policy, prompts, streamed answers, quizzes, in-document + web resources
core/chat        sessions, messages, notes, summaries (per user AND document)
core/news        what happened in the field: periods, growth, choice, summary (D22)
core/research    the reader's papers: prerequisites, readiness, reading queue, collections, time estimates (D03)
core/llm         provider wrappers + LLMFactory (shared clients, shared rate limiter)
orchestrator     composition root: adapters, IngestionPipeline, System, LLMJsonClient
api              FastAPI service: jobs, REST, JSON-RPC (one service layer), SSE streaming, http log
config           layered config (see below)
```

**Rule, enforced by `tests/test_core_independence.py`:** a core package imports only itself and `core.common`.
Each declares what it needs as a Protocol; `orchestrator/adapters.py` supplies implementations.

Key ideas
- **Time axis = reading-order `ordinal`.** Retrieval is filtered `ordinal <= position`; the knowledge graph is stamped with
  where each concept was introduced; nothing later than the reader's position can leak into an answer.
- **Knowledge graph** (`core/knowledge`): one LLM call per section; resumable (finished steps are skipped, failed ones retried
  in order); fails loudly (3 in a row or >30 %); built again, its concepts get new ids and the
  learner's records follow the names (`LearnerFollowsNames`); document status `ready | partial | failed | none`.
- **Knowledge carries over between documents** (D12, `learner.carry_over`): a concept without evidence starts from what the reader showed about the same one
  elsewhere (`core/learner/carry.py`), worked out on reading, never stored; `Belief.carried_from` names the document. Same = equal names and agreeing definitions
  (`orchestrator/same_concepts.py`), unless the reader said "Not the same" (`not_same` in `learner.db`).
- **Daily review** (D13): `core/learner/schedule.py` works out when a concept is due from the graded answers in `events` (nothing stored);
  `orchestrator/review.py` (`ReviewPlanner`) makes the list of one document and of all; `QuizService.kept/write` ask the questions, one call for up to five
  over several documents. Limit: `review.daily_limit`. App: `windows/review_window.py`; `WindowManager.show_source(doc_id, {page, passage})` opens a passage of any document.
- **Search** (D17): `core/search` (FTS5, `search.db`) is a second copy of texts, notes and messages. The content store and the chat store tell `orchestrator/search.py`
  (`SearchFeeder`) of each change; deletions go to the index first; `catch_up` at each start adds and removes what was missed. App: `windows/search_window.py` (Ctrl+K);
  highlights are searched on this computer only (`utils/highlight_search.py`, same rules for words: change both).
- **Ask across documents** (D11): `core/tutor/across.py` (`LibraryTutor`, one model call), `api/library.py` (what is searched and what is not: `coverage`).
  A session's `doc_id` is then `library` or `collection:<id>`. App: `managers/library_chat.py` + `windows/ask_window.py` (Ctrl+Shift+K), with a second `ChatPanel`
  (`several=True`). What a conversation needs on both sides is in `api/conversation.py`; the reading of a model's reply in `core/tutor/written.py`.
  Papers opened page by page are searched only that far: the prompt says so (`InScope.part`), and `CoverageDialog` makes the rest searchable (`LibraryChat.process_all`, no model).
- **Compare papers** (D15): `core/synthesis` keeps cells (`synthesis.db`: document, column, entries with checked quotes); a comparison names papers and columns only.
  One request reads one paper (`POST /documents/{id}/card`), for the missing columns; what the reader wrote is never overwritten. Unread and `not_stated` are two states.
  App: `managers/comparisons.py` (the queue of papers) + `windows/compare_window.py`. Change the prompt: raise `PROMPT_VERSION`.
- **Literature review** (D16): `core/synthesis/review*.py`, `api/reviews.py`; a section is written from the cards of its papers, one request each. Texts hold `[[1]]` = first
  of the section's own sources; `check()` finds sentences without a source or with a strange number, on each reading. A text that is there is never replaced: `new_text` waits
  for the reader. Words of the reader's notes and highlights are never stored. App: `managers/review_drafts.py` (queue of requests) + `windows/review_draft_window.py`.
- **Placing a paper** (D21): `core/research/placing.py` (one request for each paper), `placements` and `relations` in `research.db`. The guess, what was found and what the reader saved are three
  separate parts; the guess is never sent to the model. An earlier work must stand in the paper's reference list. Relations ("what changed") are no prerequisites: they block and order nothing.
  Areas: `research.areas` in `backend_config.yaml` until the reader changes them. Change the prompt: raise `PROMPT_VERSION`.
  App: `managers/placements.py` + `windows/place_window.py` (nothing found is taken over without a click); the Map tab is `widgets/common/paper_map.py`, its places are worked out without Qt
  in `utils/map_layout.py`. Tabs of the Research window are counted: `MAP` is the last one that shows papers.
- **News, the bell** (D22): the APP asks Hugging Face and arXiv (`gui/utils/news_feed.py`: only days and the areas' search words leave), the service chooses, writes and keeps
  (`core/news`, `news.db`, one request for each issue). `GET /news` says what is `due`; nothing else decides that. Sentences without a paper of the list, or with a number it does not
  have, are dropped (`summary.read`). App: `managers/news.py` (every 3 hours), `windows/news_window.py`; setting `news.every: week|half|off` (YAML reads a bare off as False).
- **Quick pass** (D23): one page for one paper, then a decision. `GET /documents/{id}/glance` (`api/regions.py`: abstract, conclusion, first figure with a caption; no model). App:
  `managers/quick_pass.py` (what a button sets, and Undo for status, depth and queue order) + `windows/quick_pass_window.py`. A paper never opened gets its abstract from arXiv
  (`utils/arxiv_abstract.py`) only after the reader pressed the button for it.
- **References** (D16): `core/research/references.py` + `bibtex.py`, table `bibliography` in `research.db` (key and fields as imported). A key, once given out, never
  changes: it is in the reader's own LaTeX file. LaTeX text goes through `core/common/latex.py`.
- **Definitions on hover** (D18): `GET .../terms?upto=`; the app keeps the terms (`WindowManager.keep_terms`, further when the reader comes further), finds them with
  `gui/utils/terms.py` and shows them with `viewers/term_hover.py`. A viewer supplies `words_at(pos, then)`. Hovering makes no request and is no evidence.
  Never install a Python event filter on the `QApplication`: it crashes when a web page is opened.
- **Equations and figures** (D14): `core/document/regions.py` finds them on a page of the stored PDF by fonts and captions, never as nodes of the structure (ordinals would
  move). `core/tutor/regions.py` explains one with its picture (vision model, `ask_json(..., image=)`), checks each quote (`core/common/quotes.py`, shared with the lab) and keeps
  the answer in `regions.db`. App: frames in `pdf_viewer.py`, `sidebar/region_card.py`. Change the rules of finding: raise `VERSION`.
- **Tutor** streams plain text + a `===FOLLOW-UPS===` block (`core/tutor/splitter.py` hides the marker). `explain/summarize/ask`
  just read the stream to the end. Events: status(understanding|searching|thinking|writing|finishing), delta, done.
- **What a question is sent with** (`ask_prompt`): title, how the document begins, what is in front of the reader, similar passages, the last
  four messages of the session. "Seen" = to the end of the reader's page (`DocumentStructure.seen_from`), never later.
- **LLM client** (`orchestrator/llm_client.py`): empty/cut-off answers are retried with a BIGGER `max_tokens` (×growth up to a
  cap), never the same request. Reasoning models (ling-3.0-flash, kimi) spend tokens thinking, so 1000 was too small.
  NOTE: `BaseLLM.generate` re-raises parser errors as `RuntimeError`; use `_is_format_error` (walks `__cause__`).
- **Jobs** (`api/service.py`, `api/jobs.py`): registration is a background job on ONE worker. States
  `queued → running → succeeded | failed | cancelled`, plus `paused`. Pause/cancel stop at the next step via the progress
  callback raising `JobStopped`; a paused job keeps its files and survives a restart; resume re-runs ingest on the same doc id
  (finished knowledge steps are skipped). A job the service was stopped or killed in comes back `paused` with `interrupted`: it never starts by
  itself (it may have been what used up the memory), but opening the document resumes it if its first processing was cut short, and asking for pages
  always does. One the READER paused is not resumed by opening the document. Re-uploading a document whose graph is `failed`/`partial` resumes the SAME document.
  Cleanup never deletes a document that is already in the registry.
- **Privacy:** per-user via `X-User-Id`; optional bearer key; another user's ids look like "not found". Questions asked are
  stored only in chat sessions the reader creates; learner records keep concepts + question type, not the text.

### Frontend (`ui/src/doc_explainer_ui/`)
- `gui/windows/main_window.py` (tabs of documents, dock with the sidebar), `gui/managers/window_manager.py` (ALL service calls,
  on worker threads via `gui/utils/background.py`; results come back on the GUI thread).
- Sidebar tabs: **Ask** (chat: streaming, sessions, notes, mic, speaker), **Resources**, **Learn**, **Model** (D09). What goes with a question is in one line under it; language, background and
  auto-send open with its last button (`more_button`).
- AI features appear only when the document is ready on the server (`MainWindow._refresh_ai`); until then the document is fully
  readable and the sidebar shows progress. Right-click menu on the viewers: Copy/Select all always; Explain/Summarize/Ask greyed
  until ready. PDF pages are images: the menu acts on the clicked page's text.
- Voice: `VoiceInput` is a hidden recogniser (Whisper on faster-whisper/ctranslate2, no torch; resident, idle-unload; `speech_model.SpeechModel`
  answers as openai-whisper did and reads the WAV itself, not through PyAV; a GPU that fails on its first run falls back to the CPU); the chat panel's mic button drives it and the words go
  into the input box. `SentenceSpeaker` (Piper) announces each sentence when its sound begins, with its length (`PiperEngine.on_audio`),
  and the chat shows the words over that time (`spoken_so_far`). Speaker off: text appears as it is written.
- Level of the answers (D04): the chat's level box (`auto` = the tutor's guess), kept for each document in `recent.json`; "My background" is
  `explanation.background`. Both go with each question (`ChatBody.level`, `.background`). Feedback moves the level one step from the
  answer's own (`Sidebar._on_verdict`); a click is weak evidence of knowledge, "Check what I know" starts a quiz.
- Language of the answers (D04): `explanation.language` (`document` = nothing is added to a prompt), one for the whole app: `WindowManager.save_language`, `_in_language()` for each request
  that writes for the reader. Service: `core/common/language.py` (`is_foreign` compares words with the document), `core/tutor/translate.py` (the question for the search, one short
  call); an answer in another language gets citations without a sentence. Voices: `piper_engine.voice_for`; no voice means silence, never another language's voice.
- Tabs come back at the next start (`startup.open_last_docs`): `MainWindow.remember_tabs` notes them and each viewer's `place()` in `recent.json`
  every few seconds and on closing; `WindowManager.open_at_start` reopens them (`resume_at`, `go_to_place`), without dialogs.
- Memory (D06): `managers/viewer_lifecycle.py` keeps `documents.live_viewers` viewers (LRU); other tabs are a `SleepingTab` with a `ViewerState`, built again
  when looked at. `tabs.widget(i)` can therefore CHANGE: callbacks that live longer than a moment keep `viewer.tab` (`TabHandle`), never the viewer, and
  whatever a viewer must keep goes into `ViewerState`. PDFs draw only pages in sight (`_clean` holds the drawn ones, `_size` works for all).
- EPUB books (D19): `utils/epub_book.py` has `epub_convert.py` make a PDF copy in its own process, kept for good in `~/.doc_explainer/books/<hash>/` (highlights belong to its
  bytes; never convert again by itself, never change page size or font). `about(path)` knows a copy, `damaged(path)` one whose text the tutor cannot use: it is never registered.
- Web pages (D05): `viewers/web_viewer.py` shows the live page (Qt WebEngine) when `source.url` lies next to the saved copy; the copy is what the
  service gets, and what is shown offline. A link followed in the tab makes the new page its document (`MainWindow._follow_page`), without a
  knowledge graph. `AA_ShareOpenGLContexts` must be set before `QApplication`; a page must be deleted before the shared profile.
- Times: `time.zone` (Settings > General; `auto` = the computer's). Every time shown goes through `gui/utils/clock.py`; the service gets `time_zone` for
  what it writes itself (exported chats, reading weeks). Stored times are UTC. A document has one tab: `MainWindow._go_to_open`.
- Tour (D24): `widgets/common/tour.py` (a layer over the window and over windows a step opens; knows nothing of the app) + `windows/tour_steps.py` (texts, targets, what is pressed: it must cost nothing). First start, or Help > Take the tour;
  `startup.tour_seen` is set when it is finished or skipped. A new toolbar button needs a step (a test checks).
- Every chat message shows its time (`created_at` for stored ones) and has a copy button (the text as written, no diagram data).
- Qt gotcha: `deleteLater`'d widgets must not be reused (create placeholders fresh). Workers touch only the hub QObject.

---

## Configuration: ONE source for every default

Defaults are written once, in packaged YAML; code never repeats them (`tests/test_config_layers.py` and
`ui/tests/test_config_layers.py` check that). Order: **packaged defaults → your file (only the keys you change) → environment.**

| Config | Defaults (packaged) | Your overrides (`~/.doc_explainer/config/`) | Env |
|---|---|---|---|
| LLM | `src/doc_explainer/config/defaults/llm_config.yaml` | `llm_config.yaml` | `DOC_EXPLAINER_LLM_<KEY>` |
| Backend | `.../defaults/backend_config.yaml` | `backend_config.yaml` | `DOC_EXPLAINER_<SECTION>_<KEY>` |
| UI | `ui/src/doc_explainer_ui/defaults/ui_config.yaml` | `ui_config.yaml` | `DOC_EXPLAINER_UI_<SECTION>_<KEY>` |
| Server process | `ApiSettings` (`api/settings.py`) | — | `DOC_EXPLAINER_HOST/PORT/API_KEY/DATA_DIR/...` |

- Default provider **airouter**, model **deepseek/deepseek-v4-flash-0731**, 10 requests/min. Provider facts (model, endpoint, key
  variable) live in the `providers:` table of `llm_config.yaml`; `llm.model: null` = that provider's default.
- Secrets only from the environment / `.env` (`AIROUTER_API_KEY`, `OPENROUTER_API_KEY`, ...). `.env` is loaded in `config/layered.py`.
- User files are commented stubs, never full copies (so new defaults reach everyone). `save()` writes only differences.
- Embeddings run on onnxruntime by default (`embeddings.engine: onnx`, `core/indexing/onnx_embedder.py`: the model's ONNX export, same vectors as
  sentence-transformers, no torch imported); `torch` keeps sentence-transformers, installed only with the extra `[torch]`. Tests that load a real model ask the cache only (`local_files_only`):
  `HF_HUB_OFFLINE` is read once, at the first import of huggingface_hub (ISS-0084).
- Embedding model loads from the local cache without contacting HuggingFace (`embeddings.check_for_updates: false`); chatty
  libraries are hidden below WARNING (`logging.quiet`).
- `OpenRouterWrapper` ignores the configured endpoint and hard-codes `reasoning={"effort": "high"}` (known, left alone).

## Added 2026-11-27 (all tested offscreen/with the scripted LLM, NOT yet clicked through in the live app)
- UI: Library window (list/open/delete, build or remove a document's knowledge graph), Recent menu (`gui/utils/recent_files.py`, `recent.json` also maps doc id -> local file),
  Settings > Learning (`knowledge.build_graph: always|ask|never`), Ctrl+F find bar, drag and drop, Ctrl+wheel zoom, Progress dashboard, Export chat (.md/.pdf),
  "Save to notes / Bookmark / Highlight" in the viewer menu, Piper neural voice (`voice.output_engine`), themed QSS in `gui/styles/`.
- Backend/API/SDK: `DELETE /documents/{id}/knowledge`, `GET .../review` (spaced repetition), `GET .../history`, `GET .../sessions/{sid}/export`, re-registering a
  graph-less document builds the graph on the SAME document, deleting a document removes its stored upload, OCR for scanned PDFs (`core/document/ocr.py`, RapidOCR),
  tutor prompt asks for spoken-style prose with page citations, snake_case concept names become words.
- Known: `ui/tests/test_service_actions.py::test_a_question_streams_into_the_chat_for_the_located_section` is a timing flake when the machine is busy.
- Mic input needs sane system gain: with Mic Boost/Capture/Digital maxed the noise floor exceeds the speech trigger (the UI now warns).

## Open from a link, and processing long documents bit by bit (added 2026-12-25)
- UI "Open link" (Ctrl+L, or drag a link in): `gui/utils/url_download.py` fetches into `<cache.location>/downloads/<hash>/`
  (reused next time, never re-fetched), then opens it like a local file. arXiv ids/pages become the PDF. Web pages are cleaned
  by `web_page.py` (menus, Wikipedia citations/link lists dropped; pictures saved alongside). Pages built by JavaScript are refused.
- `register_document(..., pages=N)` processes only pages 1..N; `POST /documents/{id}/index {up_to_page}` (RPC `document.index`,
  SDK `index_pages`) extends, paying only for new pages. `Document.pages` / `indexed_pages`. The text and structure are always
  stored whole. Partly processed documents cut knowledge steps at page breaks (`by_page` in knowledge meta).
- UI `indexing.mode: ask|as_read|interactive|all` (`ask`, the default: `mode_dialog.py` on first open of a PDF/PPTX, remembered per
  file in `recent.json`; toolbar "Reading mode" changes it), `indexing.pages_step: 10`; toolbar "Process pages" for an explicit page.
  `interactive` (PDF only): page 1 is processed and shown, later pages are locked; "I finished page N" processes and unlocks
  the next. Unlocked = the server's `indexed_pages`.
- Chat: equations are LaTeX (`$..$`, `$$..$$`), typeset by `widgets/sidebar/math_render.py` (matplotlib mathtext); `visualize: true`
  makes the tutor add a ```` ```visual ```` JSON block (flow/bar/line) that `visual.py` draws (never executes anything).
- Chat `context: earlier|selection` (selection = only the reader's text: no retrieval, no section text). PDF text is
  selected by dragging (double click = paragraph). The PDF parser reads two columns left then right.

- Settings (toolbar, Ctrl+,) has a Model tab: `GET/PUT /v1/llm`, `GET /v1/llm/models` (`api/llm_settings.py`). A model is tried
  before it is used and saved to `llm_config.yaml`; keys stay in `.env`, endpoints cannot be set by clients. It is server-wide.
  `widgets/common/model_table.py` lists the models with prices for a million tokens; providers count differently, so each has a
  `listed_price_tokens` in `llm_config.yaml`. Models that cannot chat are left out.
- Snip (toolbar, menu, Ctrl+Shift+S; `widgets/common/snip.py`): a rectangle of any viewer is attached to the chat and sent with
  each typed question (`ChatBody.image`, PNG base64, not stored) until removed. It is answered by `llm.vision_model`, else the
  provider's `vision_model` (airouter: tencent/hy4-flash; the text model cannot see), else the main model.
- Highlights (`widgets/viewers/highlights.py`): five colours in every viewer, stored in `~/.doc_explainer/highlights/<content hash>.json`;
  one may hold a `note` (D20), written in a small window at its place (`note_window.py`, Ctrl+Shift+N; saved 1 s after the last key and on closing;
  a note on no words is a `point`, without a colour). PDFs show an icon, texts and web pages a dotted underline. A `bookmark` is
  the same without words and colour. A web page is asked for places and answers later; what the reader wrote is never given to it. No action may drop a note without asking or Undo (`widgets/common/undo_bar.py`);
  "Save highlighted PDF" writes a copy (real annotations for PDFs), never the original.
- Contents panel (left dock, toolbar "Contents", F9; `widgets/common/contents_panel.py`): page pictures, the table of contents, or the notes
  and highlights (`notes_list.py`; viewers supply `notes_in_order()`, `go_to_highlight()`; Markdown in `viewers/notes_text.py`).
  Viewers supply `outline()`, `place()`, `go_to_outline()`, `page_picture()`; a PDF without contents gets the server's headings.
  The AI Tutor closes with its own button, the toolbar's (right end) or Ctrl+B.
- Reasoning: `llm.reasoning_level` (null = the model's own way), set in Settings > Model for the main model only. Models that take
  fewer levels are listed in `providers.airouter.reasoning_levels`. The model table sorts by input, output or total cost.
- Research (toolbar, Ctrl+R; `windows/research_window.py`): queue (drag to order; can show one collection), all papers, collections (own order), progress. Every change goes
  through `WindowManager._research`, which reloads everything afterwards. `utils/reading_clock.py` counts reading time (app in front,
  something moved in the last 2 minutes) and saves it each minute for documents that are papers.
- Suggested papers (`utils/paper_suggestions.py`): Semantic Scholar and OpenAlex are asked by the UI, ONLY when one of the two suggest actions (behind "…", or the right mouse button) is
  pressed, with that paper's arXiv id, DOI or title and nothing else (allowed by the owner 2026-12-26 for these buttons, not for anything else).
- Groups of papers (D03 section 4): `core/research/grouping.py` compares papers that are in no collection with the local embedding model (title, abstract if
  opened); `GET /research/groups` only suggests. "Group my papers" and the bar after adding a paper save what the reader confirms (`WindowManager.save_groups`).
- Usage (D07; Settings > Usage, `windows/usage_page.py`): `core/usage` keeps `usage.db`, one line for each model request (ids, tokens, cost; no text), written by
  `LLMJsonClient` through `orchestrator/metering.py`. A new call into the model from the service needs `charged_to(user, activity, doc, session)` around it, a
  stream `within(...)`. AIRouter reports `usage.total_cost`; there is no API for the balance, so the reader types it.
- Citations (D08): `core/tutor/citations.py` numbers the passages of a prompt (`[P3, page 4]`), takes the model's markers (`[[P3]]`) out of the stream and
  finds the sentence closest to the statement (local embeddings). Sent as `ChatResult.citations`, kept in `meta.citations`; the text never has markers.
  The chat shows links; `viewer.show_passage()` marks paragraph and sentence for 10 s (`viewers/passage.py` compares letters and digits only; the
  page script in `web_viewer.py` does the same, change both).
- Sound devices: `widgets/voice/audio_devices.py`. Always go through the sound server (`pulse`), never the audio library's default
  device. `voice.input_device: auto` = the microphone of the Bluetooth headset sound plays through.
- Places and larger windows (D25, section 6): laid out by `page()` in `widgets/common/page.py` (band, page, `ActionBar` under a list); lists use `make_rows`, `cell` and the
  delegates of `widgets/common/rows.py` (`WrapCell`: several parts in one cell, pages can be pressed). What a delegate paints takes its colours from `styles.theme.now()`.
  Never build widgets anew inside `changeEvent(StyleChange)`: Qt is still going through them and crashes. Use a timer (`review_draft_window._recolour`).
- Colours: text and background both come from `gui/styles/style_sheet.py` (object names, properties). Never fix one of them in a widget.
- Places (D25): `widgets/common/places.py` holds the documents and the windows that open in their place; open one with `WindowManager.show_place(name, window)`. The left edge is `PlacesRail`,
  the bar above the document `MainToolbar`; `window.toolbar` has the actions of both. Whatever shows a document must go through `Places.read()`.
  Jobs and Settings are places too (no popups). Settings left without Save/Cancel comes back as left; after either it is made anew, and `show_place` swaps it in.
- Ribbon (D25): `widgets/common/ribbon.py`; `read_on()` is the rule of when it moves, `MainWindow._move_ribbon` looks every 5 s, `RecentFiles.read_to` keeps it. Tables get `read_to` from
  `WindowManager._with_ribbons`. It never goes to the service, and questions do not use it.
- Themes (D25): `gui/styles/theme.py` (`THEMES`, names for the reader in `LABELS`; the keys `light`, `dark`, `sepia` stay). A label says what it is (`muted`, `tone`), a test forbids colours in
  `setStyleSheet`. `ribbon` means "read to here" and nothing else. `icon()` is painted in the text colour of the moment. The typeface is in `assets/fonts` (static weights: Qt does not find the bold of a variable font).
- Microphone: `widgets/voice/speech_filter.py` drops clips without a voice before Whisper, and text Whisper doubts. Reading aloud
  uses Piper (`voice.output_engine: piper`; voices in `~/.doc_explainer/voices`); only `auto` falls back to the system voice.
- Speech online (D27, Y4/Y5): `voice.input_where|output_where: local|online`. Online, the app sends the clip / each sentence to the service
  (`api/speech.py`: `/v1/speech`, `/transcribe`, `/say`), which asks the chat model's provider (`transcription_model`, `speech_model` in its `providers:` row)
  and meters it (activity `speech`). `widgets/voice/online_speech.py` has the shapes of the Whisper cache and of Piper; no local model is used instead.
- Embeddings online (D27, Y2): `embeddings.where: local|online` (`online_provider`, `online_model`; provider default `embedding_model`). Every service holds
  `System.embedder` (`SwitchableEmbedder`) and `System.vectors` (`CurrentVectors`): `vectors/embedders.json` notes each document's embedder, and a document of
  another one is embedded again before it is searched. Switch: `PUT /v1/embeddings` (Settings > Learning), which embeds every document again on a thread.
- OCR online (D27, Y3): `ocr.where: local|online` (`backend_config.yaml`, `PUT /v1/ocr`). The PDF parser gets `System.scanned` (`ScannedPages`); online
  each scanned page is one vision request (`orchestrator/ocr_online.py`). The app asks before a new PDF with scanned pages is processed online.
- Kokoro (D28 6b): `widgets/voice/kokoro_engine.py`, optional extra `[kokoro]` (a pack in the program without Python; `engine_ready` and `_load` take it up first); `voice.kokoro_voice` with `output_engine: kokoro`. A voice for another language is
  `kokoro:<name>` or a Piper name (`voice_for`, `engine_factory`, `kokoro_engine` in `piper_engine.py`); language codes come from `voices.yaml`, never from names.
- Moonshine (D28 7a): `voice.input_engine: whisper|moonshine`, extra `[moonshine]`; `speech_model.moonshine_choice` (English only, else Whisper with a note), loaded by the
  shared cache as `moonshine:<size>`.
- Voice picker (D28): Settings > Voice lists `defaults/voices.yaml` (engine, language, accent, gender, files with size and SHA-256) and voices put
  into the folder by hand; `gui/utils/voice_catalog.py` downloads one only when Play or "Use this voice" is pressed, and keeps it only if every file
  matches (`widgets/voice/voice_picker.py`, `piper_engine.sample_speaker`).
- Web view pack (D26, X6): the program without Python has no WebEngine; `gui/utils/web_pack.py` (lists of the pack, `download` checked against the SHA-256 in
  `web_pack.json` that `scripts/build_binary.py` writes into the program, `load` before `QApplication` in `main.py`), `widgets/common/web_pack_bar.py` (the offer above
  a web page's saved copy, then Restart now). Pack folder: `addons.location`. A source install never sees any of it.
- Packs of packages (D26 X8): `PACKS` in `scripts/build_binary.py` (local OCR, Whisper, Kokoro, Moonshine: the build installs the UI with `[kokoro,moonshine]`; the app takes its own up with `web_pack.take_up`), `packs.json` in the program, `web_pack.download`/`pack_folders`; the app passes
  `DOC_EXPLAINER_PACKS` to the service it starts, `orchestrator/packs.activate` takes a downloaded pack up without a restart. `GET /v1/ocr` has `local_ready`.
- Connect a model (D29): keys the reader gives in Settings > Model go to `~/.doc_explainer/.env` (mode 600; `gui/utils/keys_file.py` writes it, only for a service on this
  computer); `config/keys.py` reads it before other `.env` files (the real environment wins) and again on `POST /v1/llm/keys/reload`. No key travels through the API.
  Without a key the service starts: `LLMJsonClient(None, missing=...)` raises `ModelNotConnected` (`model_not_connected`, 409). `WindowManager.ask_for_key` opens
  Settings > Model at start, after the tour. Tests set `DOC_EXPLAINER_KEYS_FILE` (`tests/conftest.py`), never the reader's file.
- First-use downloads (D26 X7): sizes in `ui/.../defaults/models.yaml`; `speech_model.download_note` / `downloaded` (no network call); a failed first download
  raises a message that says what to do (`ModelLoadError`, `EmbeddingModelError`).
- Splash (`widgets/common/splash.py`) is drawn in code, one branch for each start-up step; the app icon is `assets/icons/app_icon.svg`.
- No emojis in the UI: use `gui/styles/icons.py` (`icon(name)`, small inline SVGs; add a shape there for a new one).

## From a paper to a model in Modelwright (D09, added 2026-12-26)
- `core/lab`: `spec.py` reads the paper (up to its references) into a spec; every fact has a `source` whose quote is looked for in the paper
  (letters and digits only); not found = `stated: false`. What the reader changes (`update_spec`) is `by_reader`, never stated. `draft.py`
  writes MGIR graphs from the spec with Modelwright's catalog in the prompt, validates through Modelwright and repairs (`lab.repair_rounds`);
  nodes get `x-source`, the package `x-paper`. A graph still invalid is saved with `problems`. Variants change a baseline graph by an idea.
- `orchestrator/modelwright.py` (`HttpModelStudio`): Modelwright's REST API at `modelwright.url` (default port 8100: start Modelwright with
  `MW_PORT=8100`). Non-local addresses are refused unless `modelwright.allow_remote`. Missing routes become `lab_unsupported`.
- Experiments go to Modelwright's `POST /experiments` (its F2, not built yet). Tests: `tests/test_lab.py` (scripted model, fake Modelwright).
- Modelwright sign-in: the server sends `Authorization: Bearer $MODELWRIGHT_TOKEN` (variable named by `modelwright.token_env`, kept in `.env`)
  and `X-Project-Id: modelwright.project`. `modelwright.studio_url` may hold `{project}`: Studio opens a link in the project it names
  (Modelwright PR #490), else in the project the browser had open, where the graph is "not found" (ISS-0087). `lab_status` asks `GET /auth/capabilities` and says whether the token is missing, refused or
  too weak (building needs `write`, experiments `run`: role developer). One token serves every reader of this server.
- Projects (D09 §5a): each paper has a Modelwright project (`paper_projects` in `lab.db`; none chosen = the last one chosen, else
  `modelwright.project`); each model and experiment keeps the project it was made in (`""` from before = `modelwright.project`) and every
  later call goes there (`ModelStudio.within(project)`). A variant goes beside its baseline; an experiment takes models of one project.
  `lab_projects`, `lab_project`, `set_lab_project` (checked: the token must be allowed to build there). App: the Project row of the Model tab.
- App: sidebar tab "Model" (`widgets/sidebar/lab_panel.py`, calls in `WindowManager._lab_call`, which reloads spec, models and
  comparisons after each change). Modelwright's status is asked once per run and on Refresh. Page links go through `_show_citation`.
  Defaults for comparisons: `lab:` in `ui_config.yaml`.

## MCP server for a personal assistant (D10, added 2026-12-26)
- `mcp-server/` (`doc_explainer_mcp`, command `doc-explainer-mcp`, port 9102): ten tools over streamable HTTP, stateless, through the SDK's async client only.
  Its own bearer token (`DOC_EXPLAINER_MCP_TOKEN`); never call a module `mcp`. Setup and PAI: `mcp-server/README.md`.
- `section_id=0` means "where the reader is", not "everything". `ask_document` without a section asks from the LAST section.
- Each question gets a temporary chat session, deleted afterwards (only `/chat` has citations, and the app opens the session used last).
- `answers.py`: model work is a task of the process; after 20 s the caller gets an `answer_id`. The same request joins the one running.
- Tool names, parameters and results are a contract with PAI. `PlainServer` in `tools.py` keeps errors to one sentence and logs without text.
- `GET /documents/{id}/sections/{section_id}/text` (SDK `get_section_text`) was added for it.

## Where things are stored
- Server data: `~/.doc_explainer/server/` — `uploads/`, `documents.json`, `jobs.json`, and `system/` with `structure.db`,
  `content/<doc>.json`, `vectors/` (Chroma), `knowledge.db`, `learner.db`, `quiz.db`, `chat.db`, `research.db`, `usage.db`, `lab.db`, `search.db`, `regions.db`, `synthesis.db`, `news.db`. (`server/memory` is a leftover.)
- Logs: `~/.doc_explainer/logs/`. The service: `app.log` and `http_logs.log` (requests: method, path, status, ms, bytes; no bodies, headers
  or queries). The app: `ui.log` and `ui_http.log` (requests it sends); never the service's files (two processes rotating one file break it).
  `logging.rotate: size | daily` in both YAMLs (`daily`: `app.log.2026-12-29`, numbered when a day passes `max_file_size_mb`, kept `keep_days`).
  The handler is `config/log_files.py` and `gui/utils/log_files.py`, word for word (a test compares them: change both). `server.log` is the
  console of a service the app started: the app sets `DOC_EXPLAINER_LOGGING_CONSOLE_ENABLED=false`, so it holds start-up output and crashes.
- Config: `~/.doc_explainer/config/`. UI extras: `recent.json`, `cache/`.

## API surface (REST `/v1`, JSON-RPC `/rpc`; the SDK's `OPERATIONS` table drives both)
Documents, jobs (`pause|resume|cancel`), structure/knowledge/growth/concepts, learner/diagnostic/quiz/feedback/progress, the review of all documents (`/v1/review...`),
chat: `POST /documents/{id}/chat/stream` (SSE: session, status, delta, done|error), `/chat` (one piece), sessions + notes +
`/sessions/{sid}/summary`. Research: `/v1/research/...` (papers, dependencies, graph, queue, collections, progress; `api/research.py`).
JSON-RPC cannot stream: the SDK replays a non-streamed turn as events.
Add an operation in `sdk/src/doc_explainer_sdk/protocols.py` + `client.py` (sync AND async: a parity test enforces it),
`api/schemas.py`, `api/rest.py`, `api/rpc.py`, `api/service.py`, and the error table in `api/errors.py` (+ SDK `_BY_CODE`).

## Testing conventions
- Backend tests use the REAL `System` (stores, vector index, orchestration) with a scripted LLM (`tests/fakes.py`: `Brain`,
  `HashingEmbedder`). `Brain.stream_text` returns a canned reply with the follow-up block; `gate`/`stream_gate` events hold a
  step open for pause/cancel tests.
- Tests of changed behaviour should fail without the fix (several were checked that way). Don't weaken a test to pass it.
- UI tests run offscreen; WindowManager is built with `object.__new__` and fake pieces; use the `pump` fixture to process Qt events.

## State and caveats (as of 2026-11-27)
- Everything above is implemented and its suites pass; NOTHING is committed (changes are staged with `git add -A`).
- Verified live: the model streams through `LLMJsonClient.stream_text` (ling-3.0-flash); the server logs requests to `http_logs.log`;
  the embedder loads with no HuggingFace requests. NOT verified in the running app with real hardware: microphone + Whisper,
  pyttsx3 speech, the full chat/voice flow in the desktop window.
- Concept-extraction quality on a real book is untested end to end with the final settings (earlier failures were the 1000-token limit;
  re-upload resumes only the failed sections).
- DOCX/PPTX open in `OfficeViewer` (converted to HTML by `gui/utils/office_html.py`); text-like viewers find the reader's section by heading position (`section_locator.py`), PDFs by page.
- Stray junk in the repo root: a file named `=7.4.0` (from an unquoted `pip install pkg>=7.4.0`); safe to delete.
- Old `ui/src/doc_explainer_ui/widgets/` (not `gui/widgets`) looks like dead code from the monolith.
