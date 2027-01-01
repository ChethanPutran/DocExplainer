#!/usr/bin/env python3
"""Build the program the reader runs without Python (D26): one folder by PyInstaller, then an AppImage.

    python3 scripts/build_binary.py                    # build/binary/: venv, dist/doc-explainer/, the AppImage
    python3 scripts/build_binary.py --out /tmp/b --no-appimage

Everything comes from a clean virtual environment made here (uv if it is there, else venv and pip), never from the developer's `.venv`,
so the result depends only on the repository. The web view (Qt WebEngine) is left out: it is a pack built here too, for the same Qt, to attach
to the same release (``webengine-<qt>-x86_64.tar.xz``); its address, size and SHA-256 go into the program (D26 section 3 item 5).
After building, the service is started from the bundle and must answer and stop again (the smoke test).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "doc-explainer"
PYTHON = "3.12"

# Modules the app never imports; PyInstaller would follow them from other packages.
EXCLUDE = [
    "torch", "tkinter", "pytest", "hypothesis",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",   # the web view pack
    "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtQuickWidgets", "PySide6.Qt3DCore", "PySide6.QtCharts", "PySide6.QtPdf",
    "av",                    # faster-whisper's decoder; the app reads its WAV itself (speech_model.without_pyav)
    "chromadb.test", "chromadb.db.impl.grpc",       # Chroma's tests and cluster client (its telemetry still imports grpc at start)
    "uvloop",                # uvicorn takes asyncio's own loop without it
    "pymupdf.layout",        # loaded only by Page.get_layout, which the parser does not call
    "hf_xet",                # huggingface_hub downloads without it
    "rapidocr_onnxruntime", "cv2", "shapely", "pyclipper",    # local OCR: a pack (D26 X8), only RapidOCR uses the other three
    "faster_whisper", "ctranslate2",                          # Whisper: a pack (D26 X8)
    "kokoro_onnx", "espeakng_loader", "phonemizer", "dlinfo",  # Kokoro voices: a pack (D28); only kokoro-onnx uses the other three
    "moonshine_voice", "google_crc32c",                       # Moonshine: a pack (D28); google-crc32c checks its downloads
]
# Packs of Python packages downloaded on request (D26 X8): the folders copied from site-packages, side by side (each finds its
# libraries in the .libs folder next to it), and the package that must be there.
PACKS = {"ocr": {"folders": ["rapidocr_onnxruntime", "cv2", "opencv_python_headless.libs", "shapely", "shapely.libs", "pyclipper"],
                 "needs": "rapidocr_onnxruntime"},
         "whisper": {"folders": ["faster_whisper", "ctranslate2", "ctranslate2.libs"], "needs": "faster_whisper"},
         "kokoro": {"folders": ["kokoro_onnx", "espeakng_loader", "phonemizer", "dlinfo"], "needs": "kokoro_onnx"},
         "moonshine": {"folders": ["moonshine_voice", "moonshine_voice.libs", "google_crc32c"], "needs": "moonshine_voice"}}
COLLECT = ["--collect-data", "doc_explainer", "--collect-data", "doc_explainer_ui", "--collect-submodules", "doc_explainer",
           "--collect-submodules", "doc_explainer_ui", "--collect-submodules", "chromadb", "--collect-data", "chromadb"]
# Files and folders taken out after PyInstaller: data of features the app does not use, and desktop libraries every Linux desktop has.
PRUNE = [
    "speech_recognition/pocketsphinx-data", "speech_recognition/flac-mac", "speech_recognition/flac-win32.exe",
    "speech_recognition/flac-linux-x86",
    "pymupdf/layout", "pymupdf/mupdf-devel",       # layout models (49 MB, hardly compressible) and C headers
    "PySide6/Qt/plugins/platformthemes/libqgtk3.so",
    "PySide6/Qt/translations",                     # Qt's own words in other languages: the app is in English and loads no translator
    "PySide6/Qt/plugins/imageformats/libqpdf.so", "PySide6/Qt/lib/libQt6Pdf.so.6",   # PDFs as Qt images: the app draws them with PyMuPDF
    "libgtk-3.so.0", "libgdk-3.so.0", "libgdk_pixbuf-2.0.so.0", "libatk-1.0.so.0", "libatk-bridge-2.0.so.0",
    "libcairo-gobject.so.2", "libcairo.so.2", "libpango-1.0.so.0", "libpangocairo-1.0.so.0", "libpangoft2-1.0.so.0",
]
RELEASES = "https://github.com/ChethanPutran/DocExplainer/releases/download"
APPIMAGETOOL = "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"


def run(*cmd: str, **kw) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def version() -> str:
    for line in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("No version in pyproject.toml")


def environment(out: Path) -> Path:
    """A fresh virtual environment with the three packages (not editable) and PyInstaller; OpenCV without its GUI parts."""
    venv = out / "venv"
    python = venv / "bin" / "python"
    shutil.rmtree(venv, ignore_errors=True)
    packages = [str(ROOT / "sdk"), str(ROOT), f"{ROOT / 'ui'}[kokoro,moonshine]", "pyinstaller"]      # the extras become packs (PACKS)
    if shutil.which("uv"):
        run("uv", "venv", "-q", str(venv), "--python", PYTHON)
        pip = ["uv", "pip", "install", "-q", "--python", str(python)]
        uninstall = ["uv", "pip", "uninstall", "-q", "--python", str(python)]
    else:
        run(sys.executable, "-m", "venv", str(venv))
        pip = [str(python), "-m", "pip", "install", "-q"]
        uninstall = [str(python), "-m", "pip", "uninstall", "-y", "-q"]
    run(*pip, *packages)
    for folder in (ROOT / "build" / "lib", ROOT / "ui" / "build", ROOT / "sdk" / "build"):      # what setuptools leaves behind
        shutil.rmtree(folder, ignore_errors=True)
    # rapidocr asks for opencv-python, which brings Qt 5 and X11 libraries for windows OCR never opens (110 MB); same cv2 without them
    cv = subprocess.run([str(python), "-c", "from importlib.metadata import version; print(version('opencv-python'))"],
                        capture_output=True, text=True, check=True).stdout.strip()
    run(*uninstall, "opencv-python")
    run(*pip, f"opencv-python-headless=={cv}")
    return python


def pack_imports(python: Path) -> list:
    """The modules outside the packs that their packages import (numpy.core, ...): the program must hold them, though it never imports
    them itself, or a pack fails to load (found on the first frozen try: No module named 'numpy.core.multiarray')."""
    own = tuple(p.split(".")[0] for pack in PACKS.values() for p in pack["folders"] if not p.endswith(".libs"))
    script = ("import sys; before = set(sys.modules)\n"
              + "".join(f"import {p}\n" for pack in PACKS.values() for p in pack["folders"] if not p.endswith(".libs"))
              + f"own = {own!r}\n"
              f"left_out = {tuple(EXCLUDE)!r}\n"
              "print('\\n'.join(sorted(m for m in set(sys.modules) - before if not m.startswith(own) "
              "and m.split('.')[0] not in left_out "
              "and getattr(sys.modules[m], '__file__', None))))")
    found = subprocess.run([str(python), "-c", script], capture_output=True, text=True, check=True, cwd=tempfile.gettempdir())
    return found.stdout.split()


def refresh(python: Path) -> None:
    """A kept environment gets this repository's three packages again (their dependencies stay): else the program would hold the code
    of the build that made the environment (found 2026-12-30: a build without the Whisper pack's changes)."""
    own = [str(ROOT / "sdk"), str(ROOT), str(ROOT / "ui")]
    if shutil.which("uv"):
        run("uv", "pip", "install", "-q", "--python", str(python), "--no-deps", "--reinstall", *own)
    else:
        run(str(python), "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *own)
    for folder in (ROOT / "build" / "lib", ROOT / "ui" / "build", ROOT / "sdk" / "build"):
        shutil.rmtree(folder, ignore_errors=True)


def freeze(python: Path, out: Path) -> Path:
    args = [str(python), "-m", "PyInstaller", "--noconfirm", "--onedir", "--name", NAME, "--distpath", str(out / "dist"),
            "--workpath", str(out / "work"), "--specpath", str(out), *COLLECT]
    for module in EXCLUDE:
        args += ["--exclude-module", module]
    for module in pack_imports(python):
        args += ["--hidden-import", module]
    run(*args, str(ROOT / "scripts" / "frozen_entry.py"))
    folder = out / "dist" / NAME
    for part in PRUNE:
        target = folder / "_internal" / part
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    return folder


def _web_pack_module():
    """The app's own lists of what the pack holds (``gui/utils/web_pack.py``), loaded without importing the app or Qt."""
    path = ROOT / "ui" / "src" / "doc_explainer_ui" / "gui" / "utils" / "web_pack.py"
    spec = importlib.util.spec_from_file_location("web_pack_lists", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def web_pack(python: Path, folder: Path, out: Path) -> Path:
    """Copy WebEngine and what only it needs out of the build venv's PySide6 into a .tar.xz, take any copy of them out of the program, and
    write the pack's address, size and SHA-256 into the program, which checks a download against them."""
    lists = _web_pack_module()
    found = subprocess.run([str(python), "-c", "import os, PySide6; from PySide6 import QtCore; "
                            "print(os.path.dirname(PySide6.__file__)); print(QtCore.qVersion())"],
                           capture_output=True, text=True, check=True).stdout.split()
    pyside, qt = Path(found[0]), found[1]
    staging = out / "webengine"
    shutil.rmtree(staging, ignore_errors=True)
    parts = [(pyside / "Qt" / "lib" / name, staging / "lib" / name) for name in lists.LIBRARIES]
    parts += [(pyside / f"{name}.abi3.so", staging / "PySide6" / f"{name}.abi3.so") for name in lists.BINDINGS]
    parts += [(found, staging / "PySide6" / found.name) for pattern in lists.HELPERS for found in sorted(pyside.glob(pattern))]
    parts += [(pyside / "Qt" / "libexec" / "QtWebEngineProcess", staging / "libexec" / "QtWebEngineProcess"),
              (pyside / "Qt" / "resources", staging / "resources"),
              (pyside / "Qt" / "translations" / "qtwebengine_locales", staging / "translations" / "qtwebengine_locales")]
    for source, target in parts:
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, target)
    bundled = folder / "_internal" / "PySide6"
    for source, _target in parts:                       # never twice: what the pack brings is not in the program
        twin = bundled / source.relative_to(pyside)
        if twin.is_dir():
            shutil.rmtree(twin)
        elif twin.exists():
            twin.unlink()
    archive = out / lists.ARCHIVE.format(qt=qt)
    _compress(staging, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    info = {"qt": qt, "url": f"{RELEASES}/v{version()}/{archive.name}", "size": archive.stat().st_size, "sha256": digest}
    target = folder / "_internal" / "doc_explainer_ui" / "gui" / "utils" / "web_pack.json"     # where the module's __file__ points
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"web view pack: {archive} ({info['size'] / 2 ** 20:.0f} MB), attach it to release v{version()}")
    return archive


def _compress(staging: Path, archive: Path) -> None:
    archive.unlink(missing_ok=True)
    print(f"compressing {archive.name}: {size(staging) / 2 ** 20:.0f} MB (xz -9e, a few minutes)", flush=True)
    with open(archive, "wb") as f:
        tar = subprocess.Popen(["tar", "-C", str(staging), "-cf", "-", "."], stdout=subprocess.PIPE)
        subprocess.run(["xz", "-9e", "-T0"], stdin=tar.stdout, stdout=f, check=True)
        if tar.wait() != 0:
            raise SystemExit(f"tar failed while packing {archive.name}")


def metadata_folders(python: Path, site: Path, modules: list) -> list:
    """The ``*.dist-info`` folders of the distributions that hold ``modules``: a package may read its own metadata (kokoro-onnx asks for its
    version when it loads; found on the released 0.1.0.dev2: "No package metadata was found for kokoro-onnx"). On the import path beside the
    package, ``importlib.metadata`` finds them."""
    script = ("import importlib.metadata as m, json, sys\n"
              "found = m.packages_distributions()\n"
              "print(json.dumps(sorted({d for mod in sys.argv[1:] for d in found.get(mod, [])})))")
    names = json.loads(subprocess.run([str(python), "-c", script, *modules], capture_output=True, text=True, check=True,
                                      cwd=tempfile.gettempdir()).stdout)
    folders = []
    for name in names:
        wanted = name.lower().replace("-", "_").replace(".", "_")
        folders += [p.name for p in site.glob("*.dist-info") if p.name.lower().split("-")[0] == wanted]
    return sorted(set(folders))


def python_packs(python: Path, folder: Path, out: Path) -> None:
    """Each pack of PACKS as ``<name>-<version>-x86_64.tar.xz``, and ``packs.json`` in the program: its address, size and SHA-256."""
    site = Path(subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                               capture_output=True, text=True, check=True).stdout.strip())
    known = {}
    for name, pack in PACKS.items():
        staging = out / f"pack-{name}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        modules = [part for part in pack["folders"] if not part.endswith(".libs")]
        for part in [*pack["folders"], *metadata_folders(python, site, modules)]:
            shutil.copytree(site / part, staging / part, symlinks=True)
            twin = folder / "_internal" / part              # never twice
            shutil.rmtree(twin, ignore_errors=True)
        archive = out / f"{name}-{version()}-x86_64.tar.xz"
        _compress(staging, archive)
        known[name] = {"name": name, "version": version(), "url": f"{RELEASES}/v{version()}/{archive.name}", "size": archive.stat().st_size,
                       "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "needs": pack["needs"]}
        print(f"pack {name}: {archive} ({known[name]['size'] / 2 ** 20:.0f} MB), attach it to release v{version()}")
    target = folder / "_internal" / "doc_explainer_ui" / "gui" / "utils" / "packs.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(known, indent=1), encoding="utf-8")


def size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def smoke_test(folder: Path) -> None:
    """The bundle as the service, in an empty home: it must answer /health, then end when told to."""
    port = free_port()
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, HOME=home, DOC_EXPLAINER_DATA_DIR=str(Path(home) / "data"))
        proc = subprocess.Popen([str(folder / NAME), "--serve", "--host", "127.0.0.1", "--port", str(port)], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise SystemExit(f"The bundled service stopped at start:\n{proc.stdout.read()[-3000:]}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=2) as answer:
                        health = json.load(answer)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise SystemExit("The bundled service did not answer within 2 minutes")
        finally:
            proc.terminate()
            proc.wait(30)
    print(f"smoke test: the bundled service {health.get('version')} answered and stopped")


def appimage(folder: Path, out: Path, tool: str) -> Path:
    appdir = out / "AppDir"
    shutil.rmtree(appdir, ignore_errors=True)
    shutil.copytree(folder, appdir / "usr" / "lib" / NAME, symlinks=True)
    (appdir / "AppRun").write_text(f'#!/bin/sh\nHERE="$(dirname "$(readlink -f "$0")")"\nexec "$HERE/usr/lib/{NAME}/{NAME}" "$@"\n')
    (appdir / "AppRun").chmod(0o755)
    shutil.copy(ROOT / "ui" / "src" / "doc_explainer_ui" / "assets" / "icons" / "app_icon.svg", appdir / f"{NAME}.svg")
    (appdir / f"{NAME}.desktop").write_text(
        f"[Desktop Entry]\nType=Application\nName=Doc Explainer\nComment=Read documents with a tutor\nExec={NAME}\nIcon={NAME}\n"
        "Categories=Education;Office;\nTerminal=false\n")
    if not Path(tool).exists():
        print(f"downloading appimagetool from {APPIMAGETOOL}")
        urllib.request.urlretrieve(APPIMAGETOOL, tool)
        Path(tool).chmod(0o755)
    target = out / f"DocExplainer-{version()}-x86_64.AppImage"
    # zstd, the only compressor of the current AppImage runtime; 1 MB blocks are 7 % smaller than its default (measured 2026-12-29).
    # APPIMAGE_EXTRACT_AND_RUN: the tool runs without FUSE
    run(tool, "--comp", "zstd", "--mksquashfs-opt", "-Xcompression-level", "--mksquashfs-opt", "19", "--mksquashfs-opt", "-b",
        "--mksquashfs-opt", "1M", str(appdir), str(target),
        env=dict(os.environ, ARCH="x86_64", APPIMAGE_EXTRACT_AND_RUN="1"))
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "binary", help="where everything goes (default: build/binary)")
    parser.add_argument("--keep-venv", action="store_true", help="reuse the virtual environment of an earlier build (its dependencies; "
                        "this repository's packages are installed again)")
    parser.add_argument("--no-appimage", action="store_true", help="stop after the folder and the smoke test")
    parser.add_argument("--no-web-pack", action="store_true", help="build no web view pack (the program then never offers one)")
    parser.add_argument("--appimagetool", default="", help="path of appimagetool (downloaded into --out when missing)")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        raise SystemExit("Only the Linux build exists so far (D26 section 6)")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    python = out / "venv" / "bin" / "python"
    if not (args.keep_venv and python.exists()):
        python = environment(out)
    else:
        refresh(python)
    folder = freeze(python, out)
    if not args.no_web_pack:
        web_pack(python, folder, out)
    python_packs(python, folder, out)
    print(f"folder: {folder} ({size(folder) / 2 ** 20:.0f} MB)")
    smoke_test(folder)
    if not args.no_appimage:
        image = appimage(folder, out, args.appimagetool or str(out / "appimagetool"))
        print(f"AppImage: {image} ({image.stat().st_size / 2 ** 20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
