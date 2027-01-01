# Changelog

Versions follow [PEP 440](https://peps.python.org/pep-0440/). Dev versions (`.devN`) are previews: data formats and the API may still change.

## Unreleased

## 0.1.0.dev2 (2027-01-01)

A program that runs without Python: `DocExplainer-0.1.0.dev2-x86_64.AppImage` (194 MiB, 203 MB) for Linux, built by
`scripts/build_binary.py`. Parts it does not always need are downloaded when asked, checked against the SHA-256 the program holds:
the live web view (85 MiB, one button above a web page, used from the next start), local OCR (56 MiB, Settings > Learning) and
Whisper (18 MiB, Settings > Voice), and the Kokoro voices and Moonshine (Settings > Voice). The wheels are released as before.

Program without Python
- A frozen app starts its own executable as the service (`--serve`).
- Models downloaded the first time they are needed say so, with their size; without a network the message says what to do.
- torch is no longer installed by default: only `embeddings.engine: torch` needs it (`pip install 'doc-explainer[torch]'`).
- Embeddings run on onnxruntime by default, with the same vectors as before (`embeddings.engine: onnx`; `torch` keeps the old way).
  Existing indexes stay as they are.
- Speech recognition runs on faster-whisper (ctranslate2) instead of openai-whisper and torch; its model downloads once on first use.
- The microphone's rumble filter no longer needs scipy (the same filter, applied with numpy).

Local or online models
- Searching documents can use the provider's embedding model (Settings > Learning; asks first, with what is sent and an estimate). A switch
  embeds every document again; text, structure and knowledge graphs stay. Service: `GET|PUT /v1/embeddings`.
- Speech to text and reading aloud can go through the chat model's provider (Settings > Voice; asks first, with the price). Service:
  `/v1/speech`, `/v1/speech/transcribe`, `/v1/speech/say`.
- Scanned pages can be read by the vision model (Settings > Learning). Before a new PDF with scanned pages is processed that way, the app
  says how many there are and what they cost. Service: `GET|PUT /v1/ocr`.

Voices
- Settings > Voice has a voice picker: 43 Piper voices in 11 languages, by language, accent and female or male, with Play; a voice
  downloads when asked.
- Kokoro voices for reading aloud (46, in 8 languages; `pip install 'doc-explainer-ui[kokoro]'`). More natural than Piper, slower: the
  picker times it on your computer and says when answers would start late. Piper stays the default.
- Moonshine as a second engine for the microphone, English only (Settings > Voice, `pip install 'doc-explainer-ui[moonshine]'`). For other
  languages Whisper listens, and the app says so.

Other
- The API key is given in the app: Settings > Model, which opens by itself when the key is missing. It is kept in `~/.doc_explainer/.env`
  (readable only by you) and used at once. Without a key the service still starts; what needs the model says where to add it. Service:
  `POST /v1/llm/keys/reload`, error `model_not_connected`.
- Jobs and Settings open in the main window instead of as separate windows.
- Each paper chooses its Modelwright project in the Model tab; models and comparisons stay in the project they were made in.
- "Open in Studio" links name the graph's Modelwright project (`{project}` in `modelwright.studio_url`).
- Logs: the app writes `ui.log` and `ui_http.log` instead of sharing the service's files, and rotates them. `logging.rotate: daily`
  gives one file a day, kept `keep_days` days. `server.log` no longer repeats the whole service log.

Not yet tried by hand: the microphone with Whisper and online speech, the web view download on the AppImage, the AppImage on a second
computer.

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
