# D27: Local or online models

Purpose: let the reader choose, in Settings, for each job a model does on this computer today, whether it stays on this computer or is done
by an online model of a provider they already use. A small computer, or the binary of D26, then needs to download and run nothing it does not want.

Status: proposed 2026-12-29, not built. Builds on D26 section 3 (embeddings and Whisper without torch).

## 1. The four choices
Settings gets a page "Models on this computer", one row for each job. Each row: **On this computer** (default) or **Online**, and for online a
provider and a model from a list, with the price.

| Job | On this computer (today) | Online | What leaves the computer when online | Runs in |
|---|---|---|---|---|
| Searching documents (embeddings) | `all-MiniLM-L6-v2`, ~90 MB | a provider's embedding model (OpenAI-compatible `POST /embeddings`) | every processed text, every question, the sentences of each answer (citations, D08), concept names, paper titles | service |
| Speech to text (microphone) | Whisper `base`, ~140 MB | a provider's transcription model (`POST /audio/transcriptions`) | the recorded sound of each question | app, through the service |
| Reading answers aloud | Piper voice, ~60 MB each | a provider's speech model (`POST /audio/speech`) | the text of each answer read aloud | app, through the service |
| Text of scanned pages (OCR) | RapidOCR, ~15 MB | the vision model already set (`llm.vision_model`) | the picture of each scanned page | service |

The language model and the vision model are online already (or Ollama); they stay in Settings > Model as they are.

Rules for every row:
- Choosing **Online** opens a dialog first: what is sent (the column above), an estimate of the cost, and that nothing works without a network.
  Nothing is switched without that confirmation. AGENTS.md rule 3 allows only the provider the reader chose: a row offers only providers whose
  key is set, and never a provider the reader did not pick.
- No silent fallback in either direction: online that fails says why and what to do (network, key, model gone); it never quietly runs the local
  model, and the local one never quietly goes online.
- Online requests are metered like the chat (D07): `charged_to(user, activity, doc)`, tokens or seconds and cost in `usage.db`, no text and no sound.
- A local model is downloaded only when its row is set to **On this computer** and it is first needed (D26 section 1). With every row online, the
  binary downloads no model at all.
- Keys stay in `.env`; the app never sees them. Sound and text for online speech go through the service (new operations, section 4), so the
  key stays on the server like the chat model's.

Which providers offer which endpoint is checked once with the owner's permission (rule 1 of AGENTS.md) and written into the `providers:` table
of `llm_config.yaml` (`embedding_model`, `transcription_model`, `speech_model`, their prices). A row lists only providers that have it.

### What the providers offer (checked 2026-12-29 with the owner's keys, model lists only)
| | AIRouter (`GET /v1/models`, field `type`) | OpenRouter |
|---|---|---|
| Embeddings | 28 (`type: embedding`), e.g. `openai/text-embedding-3-small` 0.02 $/M tokens, `alibaba/qwen3-embedding-0.6b` 0.01 | 42, listed apart at `GET /api/v1/embeddings/models` |
| Speech to text | 8 (`type: transcription`, priced per audio second), e.g. `openai/whisper-1`, `microsoft/mai-transcribe-2` (0.10 $ an hour) | none as an endpoint (only chat models that take audio) |
| Reading aloud | 19 (`type: speech`, priced per character), e.g. `openai/tts-1`, `mistral/voxtral-mini-tts-3`, ElevenLabs | none as an endpoint |

So the lists are read from the provider (AIRouter's `type`, OpenRouter's embeddings list), not written by hand; the `providers:` table only
says where each list is and which field tells the kind. A row without any provider that offers it shows why ("No provider with a key offers
speech to text").

## 2. Settings
Defaults written once, in the packaged YAML:

```yaml
# backend_config.yaml
embeddings:
  where: local                 # local | online
  model: all-MiniLM-L6-v2      # the local model
  online_provider: null        # null = the chat model's provider
  online_model: null           # null = that provider's embedding_model
ocr:
  where: local                 # local | online (the vision model)

# ui_config.yaml
voice:
  input_where: local           # local (Whisper) | online
  output_where: local          # local (Piper, or the system voice) | online
  online_voice: null           # a voice name of the provider's speech model; null = its default
```

Online speech is the service's work and its provider is the service's choice, but whether the app records locally or sends the sound is the
reader's, so `input_where` and `output_where` live with the other voice settings in the UI config.

## 3. Embeddings: what a switch does
Every user of the `Embedder` port shares one set of vectors: the vector index (`core/indexing`), citations (`core/tutor/citations.py`), regions
and quizzes (`core/tutor`), same concepts (`orchestrator/same_concepts.py`), groups of papers (`core/research`), news (`core/news`). Vectors of two
models cannot be compared, so:

- The vector index records, for each document, the embedder's name and dimension. A search never mixes them: a document indexed with another
  embedder is embedded again before it is searched (embedding only: the knowledge graph and the text are kept, no chat model calls).
- After a switch, the documents are re-embedded one by one as a job on the existing worker (`api/jobs.py`), pausable, with progress in the
  sidebar. A document not yet done answers like a document being processed. The dialog says how many documents and the estimated cost.
- Vectors kept elsewhere (same concepts, groups) are keyed by the embedder's name and simply made again.
- `OnlineEmbedder` lives in `orchestrator/` (it needs provider config, so not in `core/`), sends batches through the shared rate limiter of
  `LLMFactory`, and cuts texts to the model's input limit from the provider table.

The other three rows keep nothing that depends on the model: a switch takes effect with the next question, the next answer read aloud, the next
scanned page.

## 4. Speech and OCR online
- **Speech to text:** the app still records and still drops clips without a voice (`speech_filter.py`, so silence is never paid for), then sends
  the clip to a new operation `POST /v1/speech/transcribe` (WAV, at most `voice.max_seconds`). The text comes back into the input box as today.
- **Reading aloud:** `POST /v1/speech/say` returns sound for one sentence at a time; `SentenceSpeaker` plays it like Piper's, so the words still
  appear while they are spoken (`spoken_so_far`). A language without an online voice is silent, as with Piper (`voice_for`), never another
  language's voice.
- **OCR:** `core/document/ocr.py` gets a second engine behind the same function: the page picture goes to `ask_json(..., image=)` with a prompt
  that asks for the text only. Each page is one request; the dialog shows how many pages a scanned document has before it is processed.
- New operations go into REST, JSON-RPC and both SDK clients, `api/schemas.py`, `api/errors.py` (+ SDK `_BY_CODE`), as every operation does.

### Built (2026-12-29): speech online, Y4 and Y5
- `GET /v1/speech` (models and prices from the provider's list: `audio_second`, `character`), `POST /v1/speech/transcribe` (`audio_b64`: a WAV, at
  most 120 s; `language`), `POST /v1/speech/say` (`text`, at most 4000 characters; `voice`) returning `audio_b64` (WAV). RPC `speech.get|transcribe|say`,
  SDK `speech_info`, `transcribe`, `say`. Error `speech_unavailable` (503): the provider offers none, has no endpoint here, or its key is not set.
- The models are `transcription_model`, `speech_model`, `speech_voice` in the `providers:` table (AIRouter: `openai/whisper-1`, `openai/tts-1`,
  `alloy`: the OpenAI form of request). Only the chat model's provider is ever asked.
- Metered as activity `speech`, tokens 0, cost = listed price times seconds or characters.
- App: `voice.input_where` / `voice.output_where` (Settings > Voice, `widgets/voice/where_box.py`: going online asks first, with what is sent and the price).
  `OnlineModels` has the shape of the Whisper cache, so the noise filter still drops silence before anything is sent; `OnlineEngine` plays like Piper.
  The speech rate setting does not change the provider's voice.

### Built (2026-12-29): embeddings online, Y2
- `orchestrator/embedders.py`: `OnlineEmbedder` (`POST /embeddings`, batches of 64, texts cut to 8000 characters, metered: the provider's
  tokens, cost from its report or the listed price), `SwitchableEmbedder` (held by every service; a switch clears the vectors kept by same
  concepts and groups of papers), `CurrentVectors` (in front of Chroma: `embedders.json` beside it notes which embedder made each document;
  searching a document another one made embeds it again first, all vectors before the old ones are dropped, so a failure keeps them).
  Vectors from before the note count as made by the model in use (both local engines give the same vectors).
- `api/embeddings.py`: `GET /v1/embeddings` (in use, documents, characters, price, estimate, progress), `PUT /v1/embeddings` (tried with one
  short text, then used, saved to `backend_config.yaml` as `embeddings.where/online_provider/online_model`, then every document is embedded
  again on a thread). RPC `embeddings.get|set`, SDK `embeddings`, `set_embeddings`. At start, `where: online` without a key stops with a sentence.
- Live (2026-12-29): `openai/text-embedding-3-small` on AIRouter gives 1536 numbers; its answer has tokens but no cost, so the cost is the
  listed price (0.02 $ for a million tokens) times the tokens.
- Differs from section 3: no pausable job on the ingest worker; the provider's input limit is a fixed 8000 characters, not from the table.

### Built (2026-12-29): OCR online, Y3
- The PDF parser is given its page reader (`default_registry(read_scanned)`, `ocr.PageReader`); `ocr.local_reader` is RapidOCR as before.
- `orchestrator/ocr_online.py`: `VisionPageReader` sends the page at 144 dpi to `ask_json(..., image=)` and asks for `{"paragraphs": [...]}`; charged
  as activity `ocr`. A failure raises `OcrError` (the document is not registered, with the reason); RapidOCR never reads in its place.
  `ScannedPages` holds `ocr.where` and can switch while the service runs.
- `api/ocr.py`: `GET /v1/ocr` (where, vision model, rough price a page: 1500 tokens), `PUT /v1/ocr`; RPC `ocr.get|set`, SDK `ocr`, `set_ocr`.
- App: Settings > Learning "Text of scanned pages" (asks first). A PDF never processed before, with scanned pages, while they are read online: the
  app counts them itself (`utils/scanned_pages.py`) and asks with the number and the cost; a no sends nothing and the tab says why.
- Live (2026-12-29): one page, heading and two paragraphs, read word for word by `alibaba/qwen3.7-flash` in 7 s: 612 tokens in, 598 out,
  0.0001 $ (the estimate's 1500 tokens a page is about right).

## 5. Tests (no network, no real models)
- Fake HTTP endpoints for `/embeddings`, `/audio/transcriptions`, `/audio/speech`; the scripted `Brain` for OCR. Batching, metering, the body
  of each request, errors with their message.
- A document indexed with embedder A is re-embedded, not searched, after a switch to B; the knowledge graph is kept; no chat model call.
- No fallback: online failing never calls the local engine (the local engine is a fake that fails the test when called), and the reverse.
- A row set to online never loads its local model (Whisper, Piper, MiniLM, RapidOCR loaders are fakes that fail the test when called).
- `test_config_layers.py` (both): the new keys are defaults only in the YAML.
- UI: each row's dialog lists what is sent and the estimate; nothing switches when it is cancelled.

## 6. Order of work
1. Provider table: which providers offer which endpoint (with the owner's permission for the calls).
2. Embeddings (section 3): the largest, and the one that keeps data.
3. OCR online: small, uses the vision model that is already there.
4. Speech to text, then reading aloud: new operations, and both need a live try with the microphone and speakers.
5. The Settings page, with the dialogs.

## 7. Not in scope
Different choices for different documents, choosing among local models in the UI, a mix within one job (part local, part online).
