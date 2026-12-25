# Issues

Bugs, mismatches between docs and code, missing protections and technical debt. Planned work that is not a defect goes in
[`TODO.md`](../../TODO.md).

- **IDs:** use the next free number. Never reuse one. Do not delete rows.
- **Type:** `bug` (wrong behaviour), `mismatch` (docs or settings do not match the code), `gap` (missing test, error handling or
  protection), `debt`, or `doc`.
- **Severity:** High, Medium or Low.
- **Evidence:** a failing test, a reproduced run, or a code path that was read. Do not file a guess as a `bug`.
- **Fixes:** update the row in the same branch, with the cause, the change and the test that proves it. If no test proves it, say so.
- Never put secrets, document text or personal data in a row.

| ID | Type | Severity | Module / document | Finding | Evidence | Suggested fix | Status |
|---|---|---|---|---|---|---|---|
| ISS-0001 | gap | High | repo history | An old `GOOGLE_API_KEY` is in the public GitHub history, in an `.env` that was committed on 2026-02-23. It is not the key in use now. | `git log origin/main -- .env`: `d73d260f`, `c724ba99` | Revoke the key at Google. Rewriting history alone does not make it safe | Open: owner action |
| ISS-0002 | gap | Medium | repo | 90 files of runtime output are tracked in a public repository: `data/` (PDFs, user profiles), `db/`, `output/`. | `git ls-files data db output` | Ignore and untrack them; decide separately about the history | Partly fixed 2026-12-25 on `feat/reading-tools`: ignored and untracked, local files kept. Older versions are still in the history |
| ISS-0003 | bug | High | `config/defaults/llm_config.yaml` | The default model `inclusionai/ling-3.0-flash` returns 404 on AIRouter, so chat and knowledge graphs fail with default settings, although the model is still listed. | Live request on 2026-12-25; four other models answered | Choose another default | Open: owner's choice. Another model can be picked in Settings > Model |
| ISS-0004 | bug | High | `api/llm_settings.py` | The server did not start: importing the configuration loaded `.env` too early, so an old `DOC_EXPLAINER_LLM_CONFIG` path in it was used. | Startup traceback | Import the configuration only when it is used | Fixed 2026-12-25, on `feat/reading-tools`. Test: `tests/test_llm_settings.py::test_importing_the_api_does_not_load_dotenv` |
| ISS-0005 | bug | Medium | `viewers/pdf_viewer.py` | Selecting text in a PDF was slow: every page was drawn again on each mouse move. | Measured: 107 ms per step, 1.3 ms after | Keep the drawn pages and repaint only what changed | Fixed 2026-12-25, on `feat/reading-tools`. Test: `ui/tests/test_gradual_indexing.py::test_selecting_does_not_render_the_pdf_again` |
| ISS-0006 | gap | Low | `ui/tests/test_service_actions.py` | `test_a_question_streams_into_the_chat_for_the_located_section` sometimes fails when the computer is busy. | Seen in earlier runs; passes alone | Wait for the event instead of a fixed time | Open |
| ISS-0007 | mismatch | Medium | `core/llm/wrappers/open_router.py` | The OpenRouter client always asks for high reasoning effort and ignores the `reasoning` and `base_url` settings. | `open_router.py:45`; read, not run | Use the settings | Fixed 2026-12-25, on `feat/reading-tools`: `reasoning_level` in the settings, sent by every provider's client; `tests/test_llm_settings.py` |
| ISS-0008 | gap | Medium | `core/document/parsers/pdf.py` | Equations and figures in PDFs are not recognised as such, only their text. | No `equation` or `figure` nodes in 4 stored PDFs, one with 46 pages | Detect them, or measure from the text as [D03](d03-research-design.md) does | Open |
| ISS-0009 | debt | Low | `ui/src/doc_explainer_ui/widgets`, `ui/src/doc_explainer_ui/utils/viewer_factory.py` | An older copy of the viewers and sidebar is still there next to `gui/widgets`. | Imports read; only `utils/viewer_factory.py` was seen using it | Confirm that nothing starts it, then remove both | Open |
| ISS-0010 | doc | Low | `docs/` | Older documents still mention parts of an earlier version, such as Neo4j or `core/agent`. | Text search of `docs/doc.md`, `docs/folder-structure.md`, `docs/system/`; not compared line by line | Remove them or mark them as history | Open |
| ISS-0011 | gap | Low | `.github/workflows` | Only commit messages are checked on GitHub. The test suites run only on the owner's computer. | One workflow file | Add a workflow for the three suites | Open |
| ISS-0012 | bug | Medium | `voice/voice_input.py` | Noises (typing, knocks, breathing) became invented words in the chat box: every loud clip went to Whisper and its own doubt was ignored. | Measured with synthetic noises: 9 of 9 gave words, each marked at least 0.65 "no speech"; spoken words up to 0.34 | Send only clips with a voice in them, drop doubted text | Fixed 2026-12-25, on `feat/reading-tools`; `ui/tests/test_speech_filter.py`. Not tried with a real microphone. Other people's voices and music are still picked up |
| ISS-0013 | bug | Medium | `voice/piper_engine.py` | When Piper could not start, answers were read by eSpeak without a word about it. | Code read; default was `auto` | Make Piper the default and report a failure | Fixed 2026-12-25, on `feat/reading-tools`; `ui/tests/test_speech_filter.py` |
| ISS-0014 | bug | Low | `windows/main_window.py` | Ctrl+B did nothing, "Show the tutor sidebar at start-up" was ignored and the tutor's close button was invisible. | Code read; action never added to the window | Connect them | Fixed 2026-12-25, on `feat/reading-tools`; `ui/tests/test_contents_panel.py` |
| ISS-0015 | bug | Low | `windows/main_window.py` | Ctrl+O and Ctrl+W are registered but never added to the window, so they do nothing. `_close_tab` would also receive the action's `checked` value as a tab number. | Code read, not run | Add the actions; close the current tab | Open |
