# Changelog

Versions follow [PEP 440](https://peps.python.org/pep-0440/). Dev versions (`.devN`) are previews: data formats and the API may still change.

## Unreleased

- The program without Python downloads Whisper (18 MB) only when asked (Settings > Voice); with Qt trimmed, the AppImage is 194 MB.
- The program without Python downloads local OCR (56 MB) only when asked (Settings > Learning); the AppImage is 218 MB instead of 272 MB.
- Models downloaded the first time they are needed say so, with their size; without a network the message says what to do.
- The program without Python can download the live web view (85 MB) with one button above a web page; it starts with the next start.
- Moonshine as a second engine for the microphone, English only (Settings > Voice, `pip install 'doc-explainer-ui[moonshine]'`). For other languages Whisper listens, and the app says so.
- Kokoro voices for reading aloud (46, in 8 languages; `pip install 'doc-explainer-ui[kokoro]'`). More natural than Piper, slower: the picker times it on your computer and says when answers would start late. Piper stays the default.
- Scanned pages can be read by the vision model (Settings > Learning). Before a new PDF with scanned pages is processed that way, the app says how many there are and what they cost. Service: `GET|PUT /v1/ocr`.
- Searching documents can use the provider's embedding model (Settings > Learning; asks first, with what is sent and an estimate). A switch embeds every document again; text, structure and knowledge graphs stay. Service: `GET|PUT /v1/embeddings`.
- Speech to text and reading aloud can go through the chat model's provider (Settings > Voice; asks first, with the price). Service: `/v1/speech`, `/v1/speech/transcribe`, `/v1/speech/say`.
- Settings > Voice has a voice picker: 43 Piper voices in 11 languages, by language, accent and female or male, with Play; a voice downloads when asked.
- `scripts/build_binary.py` builds a program that runs without Python (a folder and an AppImage, 276 MB, without the web view).
- torch is no longer installed by default: only `embeddings.engine: torch` needs it (`pip install 'doc-explainer[torch]'`).
- Speech recognition runs on faster-whisper (ctranslate2) instead of openai-whisper and torch; its model downloads once on first use.
- A frozen (bundled) app starts its own executable as the service (`--serve`).
- Each paper chooses its Modelwright project in the Model tab; models and comparisons stay in the project they were made in.
- "Open in Studio" links name the graph's Modelwright project (`{project}` in `modelwright.studio_url`).
- Embeddings run on onnxruntime by default, with the same vectors as before (`embeddings.engine: onnx`; `torch` keeps the old way).
  Existing indexes stay as they are.
- Logs: the app writes `ui.log` and `ui_http.log` instead of sharing the service's files, and rotates them. `logging.rotate: daily`
  gives one file a day, kept `keep_days` days. `server.log` no longer repeats the whole service log.
- The microphone's rumble filter no longer needs scipy (the same filter, applied with numpy).

## 0.1.0.dev1 (2026-12-29)

The first preview: the four packages (`doc-explainer`, `doc-explainer-sdk`, `doc-explainer-ui`, `doc-explainer-mcp`) are released together.

- Desktop app for PDF, EPUB, HTML and web pages, DOCX, PPTX, TXT and Markdown, with a chat tutor that answers only from what
  the reader has reached, with citations to the page and sentence.
- A knowledge graph for each document, a learner model, quizzes and a daily review across documents.
- Research tools: reading queue, collections, comparing papers, literature review drafts, placing a paper, a news digest, quick pass.
- Search across texts, notes and messages; highlights and notes; definitions on hover; equations and figures explained.
- Voice input (Whisper) and spoken answers (Piper).
- Backend service with REST `/v1` and JSON-RPC `/rpc`, a Python SDK, and an MCP server for a personal assistant.

Known problems are listed in [`docs/design/ISSUES.md`](docs/design/ISSUES.md).
