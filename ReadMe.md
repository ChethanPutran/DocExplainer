# Doc Explainer

**A personal document tutor.** Open a paper, a book or a web page, read it in a desktop app, and ask questions beside it. Answers
are pitched to what *you* already know, and each one links to the passage it rests on.

![Doc Explainer: a question about a paper, the answer with a link to its passage, the library, the reading queue, the map of papers and the daily review](docs/images/doc-explainer.gif)

<sub>The app itself, with an example text and example answers.</sub>

```
Desktop UI (PySide6)  ──►  SDK  ──REST /v1  or  JSON-RPC /rpc──►  Backend service (FastAPI)
  ui/  doc_explainer_ui      sdk/  doc_explainer_sdk              src/doc_explainer
```

The UI talks to the backend **only through the SDK**, and the backend runs on its own as a service, so you can also use
the SDK from scripts or put another front end on the same API.

---

## Contents
- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Configuration](#configuration)
- [The SDK and the API](#the-sdk-and-the-api)
- [How it works](#how-it-works)
- [Project layout](#project-layout)
- [Development and tests](#development-and-tests)
- [Troubleshooting](#troubleshooting)
- [Known limits](#known-limits)

---

## What it does

**Reading**
- Open **PDF, EPUB, Word, PowerPoint, HTML, Markdown and text** files, or a **web link or arXiv id**. You can read at once,
  while the server processes the document in the background. Scanned PDFs are read with OCR, on your computer.
- Long documents can be processed **a few pages at a time**, as you read on.
- **Highlights** in five colours, **notes** on the page and bookmarks. Your file is never changed; you can save a copy with the highlights in it.
- A **ribbon** beside the page shows how far you have read. Documents open again where you were.
- Rest the pointer on a term to see its **definition** (documents with a knowledge graph).

**Asking**
- A **chat** beside the document, with sessions, notes and export to Markdown or PDF.
- Each statement links to its **page and passage**. By default an answer uses only what you have read so far, so nothing is given away.
- Choose the **level** (or let the tutor match it to what you know) and the **language** of the answers. Tell it when an
  explanation was too hard or too easy.
- **Snip** a figure, table or equation and ask about it.
- **Ask your whole library** or one collection a question at once.
- Speak your questions (Whisper) and hear the answers (Piper). Both run on your computer.

**Learning**
- An optional **knowledge graph** of each document's concepts, and a model of what you know about them. What you learned in one
  document counts in the next.
- **Quizzes**, a **progress** page, and a **daily review** of what you are about to forget, from all your documents. Export for Anki.

**Research**
- A **reading queue** with prerequisites, time left and due dates; **collections**; and a **map** of which paper changed what.
- **Quick pass**: one page for each paper, to decide whether it deserves your time.
- **Compare papers** side by side, each cell with its page, and draft a **literature review** whose statements name their sources.
- **References** in and out as BibTeX.
- **News of your field**, once or twice a week: what was discussed, and new papers close to yours.
- From a paper to a runnable **model**, with [Modelwright](docs/design/d09-paper-to-model.md) (optional).

**Yours**
- Five themes: Cloth, Harbour, Parchment, Night and High contrast.
- Your documents, notes and learning record stay on your computer. Parts of the text go to the language model provider you
  choose; see [Privacy](#privacy).

---

## Quick start

**Requirements:** Python 3.10+ (3.12 recommended), Linux/macOS/Windows, an API key for a language model provider.

```bash
git clone https://github.com/ChethanPutran/DocExplainer.git
cd DocExplainer

# Linux only: system libraries for the microphone
sudo apt install -y portaudio19-dev python3-dev

# One virtual environment for all three packages
python -m venv .venv
.venv/bin/python -m pip install -e ./sdk -e . -e ./ui
```

Torch is not needed: embeddings run on onnxruntime and speech on faster-whisper. Only `embeddings.engine: torch` needs it, installed
with `pip install -e '.[torch]'`; on Linux plain `pip` then takes the CUDA build of torch (several GB), so add
`--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU build, or use `uv pip install` (ISS-0082).

From a release instead of a clone: download the `.whl` files from the
[releases page](https://github.com/ChethanPutran/DocExplainer/releases) and run
`pip install doc_explainer_sdk-*.whl doc_explainer-*.whl doc_explainer_ui-*.whl` in a fresh virtual environment.

Give the backend a model key (the default provider is **airouter**; others are listed in `llm_config.yaml`):

```bash
echo 'AIROUTER_API_KEY=your-key' >> .env          # or export it in your shell
```

Start the app, and the backend with it:

```bash
.venv/bin/doc-explainer --with-server                # starts the backend if none is running
.venv/bin/doc-explainer --with-server paper.pdf      # and opens a file
```

Or run the two on their own, in separate terminals:

```bash
.venv/bin/doc-explainer-server        # backend: http://127.0.0.1:8000  (REST /v1, JSON-RPC /rpc, docs at /docs)
.venv/bin/doc-explainer               # desktop app
```

At the first start a short tour shows what each button does. It is also under Help > Take the tour.

**Optional: a voice for the answers (Piper)**

```bash
mkdir -p ~/.doc_explainer/voices
.venv/bin/python -m piper.download_voices en_US-lessac-medium --download-dir ~/.doc_explainer/voices
```

To use the computer's own voice instead, set `voice.output_engine: system`. Other voices: `en_US-amy-medium`, `en_GB-alba-medium`, …
(set `voice.piper_voice` in the UI config).

**Docker:** the `Dockerfile` uses `uv`; run `uv lock` first so `uv.lock` matches `pyproject.toml`.

---

## Using the app

**The left edge** holds the places: Read, Library, Search, Research, News, Review, and below them Jobs, Settings and Theme.
**The bar above a document** holds what you can do with it: contents, snip, zoom, reading mode, quiz, progress and export.
**The AI tutor** on the right has four tabs: Ask, Resources, Learn and Model. It opens for questions once the server has processed
the document; until then you can already read.

| Keys | |
|---|---|
| `Ctrl+O` / `Ctrl+L` | Open a file / a web link or arXiv id |
| `Ctrl+K` | Search all documents, notes, highlights and conversations |
| `Ctrl+Shift+K` | Ask your whole library |
| `Ctrl+R` | Research: queue, collections, map |
| `Ctrl+F`, `F3`, `Shift+F3` | Find in the document, next, previous |
| `Ctrl+Shift+S` | Snip a figure or equation and ask about it |
| `Ctrl+Shift+N` | Write a note at the selected words |
| `F9` / `Ctrl+B` | Show or hide the contents / the tutor |
| `Ctrl` + wheel, `Ctrl+0` | Zoom, reset zoom |
| `Ctrl+W` / `Ctrl+,` | Close the tab / settings |

**Microphone:** if it seems deaf, lower the input gain in your system's sound settings. With the boost at maximum the background
noise can be louder than your speech; the app warns about this.

### Privacy
- The language model provider you choose gets your questions and the passages needed to answer them, and the text of a document
  while its knowledge graph is built. With **Ollama** the model runs on your computer.
- Embeddings, speech and OCR run on your computer. Their models are downloaded once.
- Some features ask other services, with as little as possible: arXiv and Hugging Face for the news (dates and the search words of
  your areas), arXiv for abstracts in a quick pass, and Semantic Scholar and OpenAlex when you choose "Suggest prerequisite papers" or
  "Suggest follow-up papers" (that paper's id or title). Web pages and links you open are fetched from their sites. The Resources tab only
  offers links; nothing is asked until you click one.

---

## Configuration

One source for every default: packaged YAML. **Order: packaged defaults → your file (only the keys you change) → environment.**

| Config | Your overrides (`~/.doc_explainer/config/`) | Environment |
|---|---|---|
| Language model | `llm_config.yaml` | `DOC_EXPLAINER_LLM_<KEY>` |
| Backend | `backend_config.yaml` | `DOC_EXPLAINER_<SECTION>_<KEY>` |
| UI | `ui_config.yaml` | `DOC_EXPLAINER_UI_<SECTION>_<KEY>` |
| Server process | flags | `DOC_EXPLAINER_HOST / PORT / API_KEY / DATA_DIR …` |

Create the commented override files with `doc-explainer-server --init-config` (and `doc-explainer --init-config` for the UI).
Secrets come only from the environment or `.env` (`AIROUTER_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`…).

Most of it is also in Settings (`Ctrl+,`): the model and its price, voice, theme, knowledge graph and usage. For example:

```yaml
# ui_config.yaml
theme:
  name: dark                 # light | harbour | sepia | dark | high_contrast
indexing:
  mode: ask                  # ask | as_read | interactive | all
knowledge:
  build_graph: always        # always | ask | never
explanation:
  language: document         # or e.g. German
voice:
  output_engine: piper       # piper | system | auto
```

```yaml
# llm_config.yaml
llm:
  provider: airouter         # or openrouter, openai, gemini, ollama
  requests_per_minute: 10
```

**Where things are stored:** `~/.doc_explainer/` — `server/` (uploads, documents, jobs and the `system/` databases: structure,
vectors, knowledge graph, learner, quizzes, chats, research and more), `highlights/`, `books/` (EPUB copies), `logs/`, `config/`, `voices/`,
`cache/` and `recent.json`.

---

## The SDK and the API

```python
from doc_explainer_sdk import DocExplainerClient     # AsyncDocExplainerClient is the awaitable twin

client = DocExplainerClient("http://127.0.0.1:8000")          # protocol="rest" (default) or "rpc"
doc = client.register_document("paper.pdf")                   # waits for processing; build_graph=False to skip the graph
print(client.ask(doc.doc_id, "What is the main finding?").text)

for event in client.chat_stream(doc.doc_id, "Explain the Calvin cycle"):    # streamed (REST)
    if event.type == "delta":
        print(event.text, end="")

client.get_review(doc.doc_id)          # concepts you are likely forgetting
client.export_session(doc.doc_id, session_id).markdown
client.delete_knowledge(doc.doc_id)    # drop the graph and your tracking; the document stays
```

REST lives under `/v1` and JSON-RPC at `/rpc` (one service layer behind both; interactive docs at `/docs`). Main areas:

| Area | Operations |
|---|---|
| Documents | upload, list, get, delete, structure, section lookup, context |
| Jobs | list, get, `pause` / `resume` / `cancel` (registration is a background job) |
| Knowledge | knowledge graph, growth, concepts, prerequisites, learning path, delete graph |
| Learner | learner state, diagnostic, quizzes, feedback, progress, review, history |
| Chat | streamed chat (SSE), sessions, notes, summaries, export; the same for the whole library or a collection |
| Search | texts, notes and conversations |
| Research | papers, prerequisites, queue, collections, areas, placing, references, comparisons, literature reviews, news |
| Model | the model in use, its settings, usage and cost |

Users are separated by the `X-User-Id` header; an API key (`DOC_EXPLAINER_API_KEY`) is required to listen on a
non-loopback address. The server speaks plain HTTP: put TLS in front of it.

---

## How it works

```
upload ─► parse (pdf/epub/docx/pptx/html/md/txt, OCR for scans) ─► one DocumentStructure
          (document → sections → paragraphs → sentences, tables, figures)
        ─► chunk + embed ─► vector index          (text store + structure store)
        ─► knowledge graph, one LLM call per section (optional)

question ─► where are you reading? ─► retrieve only text up to that point
         ─► what do you know?      ─► adapt depth, define new terms, skip the known
         ─► stream an answer with links to its passages, then follow-up questions
```

- **Time axis = reading order.** Retrieval is filtered to the reader's position and the graph is stamped with where each
  concept was introduced, so nothing later than the reader's position can appear in an answer.
- **Knowledge graph:** built section by section, only earlier→later prerequisites, resumable (finished steps are kept,
  failed ones retried) and loud about failures. Status: `ready | partial | failed | none`.
- **Learner model:** a belief per concept (Bayesian knowledge tracing) updated by quiz answers, question types and
  feedback. Review scheduling decays that belief over time, more slowly the more you have practised a concept.
- **Jobs:** processing runs on one background worker (`queued → running → succeeded | failed | cancelled`, plus `paused`).
  A paused job survives a restart; re-uploading a document whose graph failed or is partial resumes the same document, and
  so does asking for a graph on a document that had none.

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), the design of each feature in [`docs/design/`](docs/design/README.md), and [`CLAUDE.md`](CLAUDE.md).

---

## Project layout

```
sdk/   doc_explainer_sdk        typed client (sync + async), REST and JSON-RPC protocols; depends only on httpx, pydantic
ui/    doc_explainer_ui         PySide6 desktop app; talks to the backend only through the SDK
src/doc_explainer/
  core/common      shared types + ports (Protocols): the only thing core packages may share
  core/document    parsers → one DocumentStructure
  core/indexing    chunking, embeddings, vector index, stores
  core/knowledge   temporal knowledge graph
  core/learner     learner model, evidence, diagnostics
  core/tutor       adaptation policy, prompts, streaming, quizzes, resources
  core/chat        sessions, notes, summaries
  core/search      full-text search over texts, notes and messages
  core/research    papers, prerequisites, queue, collections, placing, references
  core/synthesis   comparisons and literature reviews
  core/news        what happened in the reader's field
  core/lab         from a paper to a model (Modelwright)
  core/usage       tokens and cost of each model request
  core/llm         provider wrappers (airouter, openrouter, openai, gemini, ollama)
  orchestrator     composition root: adapters, ingestion pipeline
  api              FastAPI service: jobs, REST, JSON-RPC, streaming
  config           layered config
mcp-server/ doc_explainer_mcp   MCP server: a personal assistant can list documents and ask about them (see its README)
tests/ sdk/tests/ ui/tests/ mcp-server/tests/
```

A core package imports only itself and `core.common`; `tests/test_core_independence.py` enforces it.

---

## Development and tests

Use the one virtual environment at the repo root. The packages are installed in editable mode, so code changes
need a restart, not a reinstall (reinstall only when dependencies or entry points change).

```bash
.venv/bin/python -m pytest tests -q                                                  # backend (~4 min), real System + scripted LLM, no network
(cd sdk && ../.venv/bin/python -m pytest tests -q)                                   # SDK
(cd ui && QT_QPA_PLATFORM=offscreen PYTHONPATH=src:../sdk/src ../.venv/bin/python -m pytest tests -q)   # UI, offscreen (~8 min)
(cd mcp-server && ../.venv/bin/python -m pytest tests -q)                            # MCP server
```

Contributing: [`AGENTS.md`](AGENTS.md) has the rules for code, tests, commits and pull requests. Planned work is in
[`TODO.md`](TODO.md), known problems in [`docs/design/ISSUES.md`](docs/design/ISSUES.md).

Adding an API operation: `sdk/.../protocols.py` + `client.py` (sync **and** async; a parity test enforces it),
`api/schemas.py`, `api/rest.py`, `api/rpc.py`, `api/service.py`, and the error table in `api/errors.py`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot reach the Doc Explainer server" | Start the app with `--with-server`, or start `doc-explainer-server`, and check the URL in Settings |
| Documents stay "processing" or the graph fails | Check the key (`AIROUTER_API_KEY`) and `~/.doc_explainer/logs/app.log` (the service; the app writes `ui.log`); re-uploading resumes only the failed sections |
| Microphone captures nothing | Lower the input gain / "Mic Boost" in system sound settings; the app warns when the noise level is too high |
| No voice, or a robotic one | Download a Piper voice (see Quick start) |
| Scanned PDF gives "no readable text" | OCR needs `rapidocr-onnxruntime` (installed with the backend); very poor scans may still fail |
| Docker build fails on `--frozen` | Run `uv lock` to refresh `uv.lock` |

---

## Known limits
- Word and PowerPoint files are shown as formatted text, not with their original layout.
- Links inside a PDF cannot be clicked yet.
- Web pages behind a login can be read in the app, but the tutor cannot use them.
- The tutor's answers, comparisons and reviews are written by a language model. The links to the pages are there so that you can check them.
- Reasoning models spend tokens thinking; if answers are cut off, raise `llm.max_tokens`.

All known problems: [`docs/design/ISSUES.md`](docs/design/ISSUES.md).

---

## License

MIT, see [`LICENSE`](LICENSE).
