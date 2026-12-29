# D26: A program the reader can run without Python

Purpose: one download that starts the app and its service, with no Python, no `pip` and no build tools, and a download of
100 to 200 MB.

Status: proposed 2026-12-29. Built: section 3, items 1 (embeddings on onnxruntime, `embeddings.engine`) and 3 (no scipy), item 4 (one program, two roles: `scripts/frozen_entry.py`) and item 2 (faster-whisper; the app reads its WAV itself, because faster-whisper's
decoder PyAV broke between versions: `av` 19 removed an argument faster-whisper 1.2.1 passes). torch is now only the backend's extra `[torch]`. The web view is downloaded later (section 5). Planned for 0.1.0.dev2; 0.1.0.dev1 ships wheels only.

## 1. What the reader does
1. Downloads one file from the releases page: `DocExplainer-<version>-x86_64.AppImage` (Linux) first; Windows and macOS later (section 6).
2. Starts it. The app starts its own service the way `--with-server` does today, and stops it when it is gone (`api/parent.py`).
3. Gives a model key once: Settings > Model asks for it when none is set, and it is written to `~/.doc_explainer/.env` (keys still never go to the
   service's clients, and never into `llm_config.yaml`).
4. Models are downloaded the first time they are needed, unless the reader chose the online model for that job ([D27](d27-local-or-online.md)), with a progress line and a clear error when there is no network: the embedding model
   when the first document is processed, Whisper when the microphone is first pressed, a Piper voice when reading aloud is first turned on.

Data, settings and logs stay where they are (`~/.doc_explainer/`), so a source install and the binary share them.

## 2. Where the size is today
Measured in the development `.venv` (7.1 GB):

| Part | Size | Used for |
|---|---|---|
| torch + `nvidia` (CUDA build) | ~3.8 GB | the embedder (`core/indexing/embedder.py`) and Whisper (`widgets/voice/speech_model.py`); nothing else |
| PySide6 | 650 MB, of which WebEngine ~250 MB | the app; WebEngine only for the live view of web pages (D05) |
| spacy, pandas, sklearn | ~210 MB | nothing of ours: brought in by other packages |
| scipy | 94 MB | one filter in `widgets/voice/audio_devices.py` |
| cv2 | 72 MB | OCR (`rapidocr-onnxruntime`) |
| onnxruntime | 61 MB | OCR, Chroma, Piper (already needed) |
| transformers | 59 MB | sentence-transformers |

Packing tools cannot fix this: UPX breaks Qt libraries and saves little next to the compression an AppImage already has. The size has to come
from not shipping torch.

## 3. Changes to the app (each with tests, before any packaging)
1. **Embeddings without torch.** The same model, `all-MiniLM-L6-v2`, run by onnxruntime: tokenizer from `tokenizers`, mean pooling and
   normalising as sentence-transformers does. `SentenceTransformerEmbedder` gets a sibling `OnnxEmbedder` behind the same port; the setting
   `embeddings.engine: onnx | torch` (default `onnx`) chooses, so a source install can keep the GPU path.
   - Stored vectors: checked 2026-12-29 with the ONNX export of the same model (the copy Chroma caches) against sentence-transformers on the CPU,
     on seven texts from one word to one cut at 256 tokens: cosine 1.000000 for every one. Existing indexes stay; nothing is re-embedded.
   - Tests: `HashingEmbedder` stays the test embedder; a unit test checks pooling and normalising on a tiny fake model.
2. **Whisper without torch.** `faster-whisper` (ctranslate2, ~40 MB), same model sizes (`voice.whisper_model`). Only `_default_loader` and the
   one `transcribe` call in `voice_input.py` change; `WhisperModelCache` stays. GPU: ctranslate2 uses CUDA when its libraries are there,
   otherwise the CPU. Needs a live check with the microphone (never done for the current Whisper either, see CLAUDE.md).
3. **scipy out.** The rumble filter rewritten with numpy; a test compares it with the current output on a recorded-free synthetic signal.
4. **One program, two roles.** `local_server.py` starts the `doc-explainer-server` script next to Python. In a frozen app it starts the same
   executable with `--serve`. Test: the command is built correctly when `sys.frozen` is set.
5. **WebEngine downloaded later** (owner's decision, section 5). `web_viewer.py` is used only when `PySide6.QtWebEngineWidgets` imports;
   otherwise web pages open as their saved copy, as they do offline today, with a bar "Show the live page: download the web view (about 90 MB)".
   - The pack is built in the same run as the binary, for the same Qt version, and attached to the same release. Its SHA-256 is written into
     the binary at build time; a download that does not match is deleted and reported.
   - It is unpacked into `~/.doc_explainer/addons/webengine/<qt version>/` (the AppImage cannot be written to). At start, before
     `QApplication`, the app loads the pack's libraries in dependency order, sets `QTWEBENGINEPROCESS_PATH` and the resources and locales
     folders, then imports `QtWebEngineWidgets`. Qt accepts WebEngine only before the application exists, so the live view starts after a restart:
     the bar says so and offers "Restart now" (tabs come back, `startup.open_last_docs`).
   - Only the button downloads anything, and only from the release on GitHub; nothing about the reader is sent. A pack of another Qt version is ignored.
   - Tests: with the import blocked, a web page opens in the text viewer and shows the bar; a pack with a wrong checksum is refused; the start-up
     loader is given a fake pack folder and sets the variables. Loading a real pack is tried by hand on the AppImage.
6. **First-use downloads** (section 1, step 4) with a message that says what is downloaded and how large it is.

After these, torch, transformers and sentence-transformers move to an optional extra (`pip install doc-explainer[torch]`).

## 4. Packaging
- PyInstaller, one folder (`--onedir`; one-file unpacks 400 MB on every start), excluding spacy, pandas, sklearn, torch, tests and the
  Qt modules the app does not import. Then AppImage (`appimagetool`), which compresses with squashfs.
- `scripts/build_binary.py` does all of it from a clean virtual environment, so the result does not depend on the developer's `.venv`.
- Smoke test after building, without a model key: start, open a PDF from `tests/`, close; the service must stop with it.

Estimated before building: 350 to 400 MB on disk, a 130 to 160 MB download. **Measured 2026-12-29** (`scripts/build_binary.py`, PyInstaller 6,
Python 3.12, without WebEngine), each step on top of the one before:

| Build | Folder | AppImage |
|---|---|---|
| first build (only our own data collected; Chroma needed all its submodules) | 1.2 GB | |
| PyAV left out (`speech_model.without_pyav`), OpenCV headless (no Qt 5, no X11) | 978 MB | 303 MB (tar + zstd-19) |
| speech_recognition's pocketsphinx data and foreign flac programs, GTK theme libraries, uvloop, hf_xet, Chroma's tests | 896 MB | 336 MB (zstd-19, 128 KB blocks) |
| PyMuPDF's layout models and C headers (49 MB, hardly compressible); 1 MB blocks | 844 MB | **276 MB** |

Each run passed the smoke test (the bundle as the service answers and stops). By hand: the AppImage's service answered after 20 s; the frozen app
started its own service with `--serve`, which stopped 3 minutes after the app was gone (`api/parent.py`); a PDF was processed and searchable
(the embedding model was downloaded on first use). Kept although large: gRPC (Chroma's telemetry imports it at start), Qt Multimedia (lists the
sound devices). The current AppImage runtime reads only zstd, so xz (292 MB in a test) is not available.

What is left above 200 MB, compressed: local OCR (OpenCV and its libraries, ~40 MB), PySide6 (38 MB: translations and unused plugins can go),
ctranslate2 (16 MB), Chroma (12 MB). The way under 200 MB: local OCR becomes a pack downloaded on first use, as the web view is, with OCR by the
vision model (D27 Y3) as the other choice; then trim Qt. Not done yet (X8 stays open).

## 5. The live view of web pages
Decided by the owner 2026-12-29: keep it, but download it later. The binary is about 150 MB; the web view pack about 90 MB more, downloaded
only when the reader asks for it (section 3, item 5). Source installs keep WebEngine as they have it now.

Risk: loading Qt libraries that are not next to the program is the least certain part of this plan. Step 1 of section 7 tries it first; if it
cannot be made reliable, the fallback is a second AppImage with WebEngine inside (about 230 MB), and the reader chooses one to download.

## 5a. Built: the web view pack (2026-12-30, X6)
`gui/utils/web_pack.py` and `widgets/common/web_pack_bar.py`; the build writes `webengine-<qt>-x86_64.tar.xz` (85 MB; xz, as zstd needs a
package and was 97 MB) and `web_pack.json` (address, size, SHA-256) into the program. The pack also needs `libQt6PrintSupport` and
`libpyside6qml` (found on the first frozen try). Loading from outside the bundle works: the frozen folder loaded the pack and showed a live page.

## 5b. Built: first-use downloads (2026-12-30, X7)
The microphone's status says "downloading the speech model Whisper base, 148 MB, only this once" while a model is fetched (sizes in
`ui/.../defaults/models.yaml`; the cache is asked without a network call). Without a network: Whisper, Moonshine and the embedding model each
say what is missing, and to connect once or choose the online model (D27). Voices show their size in the picker (D28).

## 5c. Built: local OCR as a pack (2026-12-30, X8 step 1)
RapidOCR, OpenCV, shapely and pyclipper (only RapidOCR uses the other three) leave the program: `ocr-<version>-x86_64.tar.xz`, 56 MB,
listed in `packs.json` with its SHA-256. The app passes the pack folders to the service it starts (`DOC_EXPLAINER_PACKS`); the service
puts a downloaded pack on its import path the next time a scanned page is read (`orchestrator/packs.py`), so no restart. `GET /v1/ocr` says
`local_ready`; Settings > Learning offers the download, and opening a PDF with scanned pages asks first. The modules the pack imports from
outside (numpy.core, ...) are given to PyInstaller as hidden imports (`pack_imports`; the first frozen try failed without them).
Measured: folder 829 -> 648 MB, AppImage 272 -> 218 MB. The frozen service read a scanned page word for word with the downloaded pack.

## 5d. Built: Whisper as a pack, Qt trimmed (2026-12-30, X8 step 2)
faster-whisper and ctranslate2 are the `whisper` pack (18 MB). The app puts packs on its own import path at start and when Whisper is
loaded (`web_pack.take_up`), so a pack downloaded from Settings > Voice works at the next press of the microphone. Without it the microphone
says "Whisper is not in this program until it is downloaded once (19 MB): Settings > Voice". Qt's translations and its PDF image plugin
(with `libQt6Pdf`) are left out. `--keep-venv` now installs this repository's packages again (a kept venv had built a program with old code).
Measured (sizes in MiB, as the build prints them): folder 545 MB, **AppImage 194 MB** (203 MB decimal). Packs: web view 85, OCR 56,
Whisper 18. The frozen app loaded Whisper from the pack (on the GPU, 2.8 s). One build failed its smoke test on a single flipped bit in a
copied library (numpy's OpenBLAS); built again, it passed: if that recurs, check the computer's memory.

## 5e. Tried on a clean system (2026-12-30)
A bare `ubuntu:24.04` container, nothing installed, the AppImage run with `APPIMAGE_EXTRACT_AND_RUN=1`: the service answered its health check
(it refuses to listen on 0.0.0.0 without `DOC_EXPLAINER_API_KEY`, as it should). The app needs the desktop's own `libGL`; with
`libgl1 libegl1 libfontconfig1 libxkbcommon0 libdbus-1-3` it started (offscreen) without errors. Release notes should name these for
minimal systems.

## 6. Other systems
Windows and macOS need their own runners: a GitHub Actions workflow on a version tag builds there and attaches the files to the release.
macOS needs signing to open without warnings (Apple developer account: owner's decision). Not part of 0.1.0.dev2.

## 7. Order of work
1. Measure: build today's app with PyInstaller and CPU torch, to know where the bytes are, and confirm the estimates above. Try loading
   WebEngine from a folder outside the bundle (section 5, risk).
2. Section 3, items 1 to 6, one branch each, with tests.
3. `scripts/build_binary.py` and the AppImage; measure again and write the numbers in section 4.
4. Try the AppImage on a clean Linux machine or container (no Python packages installed), then release 0.1.0.dev2 with it attached.

## 8. Not in scope
Auto-update, an installer with a start-menu entry for Windows, bundled models, a GPU build.
