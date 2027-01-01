"""The web view as a pack (D26 section 3 item 5, X6): the program is shipped without Qt WebEngine (about 90 MB compressed); the reader downloads
it with one button. The pack is built with the program, for its Qt version, and its SHA-256 is written into the program
(``web_pack.json`` next to this module, filled by ``scripts/build_binary.py``). It is unpacked into ``<addons>/webengine/<qt version>/``
and loaded at the next start, before ``QApplication`` exists, because Qt accepts WebEngine only then.

Layout of a pack (a .tar.xz of the folder: read by the standard library, and smaller than zstd here, 89 MB against 97):
    lib/          the Qt libraries the program leaves out (WebEngine and what only it needs), loaded in the order of ``LIBRARIES``
    PySide6/      the Python bindings (QtWebEngineCore, QtWebEngineWidgets, QtWebChannel, ...)
    libexec/QtWebEngineProcess
    resources/    icudtl.dat, *.pak, v8_context_snapshot.bin
    translations/qtwebengine_locales/
A source install has WebEngine in PySide6 already: nothing here is used then.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Dependency order: each needs only Qt libraries of the program or ones above it.
LIBRARIES = ("libQt6PrintSupport.so.6", "libQt6Qml.so.6", "libQt6QmlMeta.so.6", "libQt6QmlModels.so.6", "libQt6QmlWorkerScript.so.6", "libQt6Quick.so.6",
             "libQt6QuickWidgets.so.6", "libQt6Positioning.so.6", "libQt6WebChannel.so.6", "libQt6WebEngineCore.so.6",
             "libQt6WebEngineWidgets.so.6")
# The program's own Qt libraries the pack needs; loaded first, as the pack's own search path ($ORIGIN) does not reach them.
PROGRAM_LIBRARIES = ("libQt6Core.so.6", "libQt6DBus.so.6", "libQt6Gui.so.6", "libQt6Network.so.6", "libQt6OpenGL.so.6", "libQt6Widgets.so.6")
BINDINGS = ("QtPrintSupport", "QtQml", "QtQuick", "QtQuickWidgets", "QtPositioning", "QtWebChannel", "QtWebEngineCore", "QtWebEngineWidgets")
HELPERS = ("libpyside6qml.abi3.so.*",)               # PySide's own library of the QML bindings, found by them next to themselves ($ORIGIN)
INFO = Path(__file__).with_name("web_pack.json")     # {"qt": "6.11.0", "url": "...", "size": n, "sha256": "..."}; absent in a source install
ARCHIVE = "webengine-{qt}-x86_64.tar.xz"             # the release asset, built by scripts/build_binary.py
# Packs of Python packages the program leaves out (D26 X8), e.g. local OCR: {"ocr": {"name", "version", "url", "size", "sha256", "needs"}},
# "needs" = the package the pack must hold. Put on the service's import path (DOC_EXPLAINER_PACKS, ``orchestrator/packs.py``).
PACKS = Path(__file__).with_name("packs.json")
PACK_NAMES = {"ocr": "local OCR", "whisper": "Whisper", "kokoro": "Kokoro voices", "moonshine": "Moonshine"}   # what the reader is told
PACK_OFFERS = {"ocr": "Scanned pages are read on this computer after a one-time download of local OCR",
               "whisper": "Speech to text on this computer needs a one-time download of Whisper",
               "kokoro": "Kokoro voices (more natural than Piper, slower) need a one-time download",
               "moonshine": "Moonshine, a second engine for the microphone (English only), needs a one-time download"}
# said when a pack is in: what the reader does next (default: it works from now on)
PACK_READY = {"kokoro": "Kokoro voices are ready. Close Settings and open it again to find them in the list of voices.",
              "moonshine": "Moonshine is ready. Close Settings and open it again to choose it as the listening engine."}
VARIABLE = "DOC_EXPLAINER_PACKS"                      # the folders of packs, for the service and this process (orchestrator/packs.py)


def packs(path: Path = PACKS) -> dict:
    """The packs the program was built with; none in a source install."""
    return info(path) or {}


def pack_folder(addons: str, pack: dict) -> Path:
    return Path(addons).expanduser() / pack["name"] / pack["version"]


def pack_folders(addons: str, path: Path = PACKS) -> list:
    """Where the service looks for packs (whether downloaded yet or not)."""
    return [str(pack_folder(addons, pack)) for pack in packs(path).values()]


def take_up(env=os.environ, path=sys.path) -> bool:
    """This process's side of ``orchestrator/packs.activate`` (the app cannot import the service): the packs downloaded by now on the import
    path. True = one was added."""
    import importlib
    added = False
    for folder in filter(None, env.get(VARIABLE, "").split(os.pathsep)):
        if Path(folder).is_dir() and folder not in path:
            path.append(folder)
            added = True
    if added:
        importlib.invalidate_caches()
    return added


class WebPackError(RuntimeError):
    """The pack could not be downloaded, checked or unpacked; the message says what to do."""


def available() -> bool:
    """Whether the live web view can be shown in this run."""
    try:
        import PySide6.QtWebEngineWidgets  # noqa: F401
        return True
    except ImportError:
        return False


def info(path: Path = INFO) -> Optional[dict]:
    """What the program knows of its pack: none in a source install."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def folder(addons: str, qt_version: str) -> Path:
    return Path(addons).expanduser() / "webengine" / qt_version


def installed(where: Path) -> bool:
    return (where / "lib" / "libQt6WebEngineCore.so.6").exists() and (where / "PySide6").is_dir()


def load(where: Path, qt_lib: Optional[Path] = None, cdll: Callable = ctypes.CDLL, env=os.environ) -> bool:
    """Make the pack in ``where`` importable as ``PySide6.QtWebEngineWidgets``. Call before ``QApplication`` exists. False = no pack there.
    ``qt_lib``: the program's own Qt libraries, which the helper process (a program of its own) must find too."""
    if not installed(where):
        return False
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    for name in PROGRAM_LIBRARIES if qt_lib else ():
        if (qt_lib / name).exists():
            cdll(str(qt_lib / name), mode=mode)
    for name in LIBRARIES:                            # by soname, so the bindings and each other find them already loaded
        cdll(str(where / "lib" / name), mode=mode)
    import PySide6
    if str(where / "PySide6") not in PySide6.__path__:
        PySide6.__path__.append(str(where / "PySide6"))
    env["QTWEBENGINEPROCESS_PATH"] = str(where / "libexec" / "QtWebEngineProcess")
    env["QTWEBENGINE_RESOURCES_PATH"] = str(where / "resources")
    env["QTWEBENGINE_LOCALES_PATH"] = str(where / "translations" / "qtwebengine_locales")
    paths = [str(where / "lib")] + ([str(qt_lib)] if qt_lib else []) + [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(paths))
    logger.info("Web view pack loaded from %s", where)
    return True


def load_at_start(addons: str) -> bool:
    """At start, in the frozen program only: load the pack of this Qt version if it was downloaded, and note where packs of packages go
    (``take_up``). Never fails the start."""
    if PACKS.exists():
        os.environ.setdefault(VARIABLE, os.pathsep.join(pack_folders(addons)))
        take_up()
    if not getattr(sys, "frozen", False) or available():
        return False
    try:
        import PySide6
        from PySide6 import QtCore
        where = folder(addons, QtCore.qVersion())
        return load(where, Path(PySide6.__file__).parent / "Qt" / "lib")
    except Exception as e:  # noqa: BLE001 - without the web view, pages open as their saved copy
        logger.warning("The web view pack could not be loaded (%s); web pages open as their saved copy.", e)
        return False


def fetch_chunks(url: str, size: int = 1 << 20):
    """The release asset, in chunks; only the address is sent (no cookies, no reader data)."""
    import urllib.request
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "doc-explainer"}), timeout=60) as response:
        while chunk := response.read(size):
            yield chunk


def offered() -> Optional[dict]:
    """The pack to offer: only in a program built with one, while the web view is not there."""
    pack = info()
    return pack if pack and not available() else None


def download(pack: dict, addons: str, fetch: Callable = fetch_chunks, progress: Callable[[int, int], None] = lambda done, total: None,
             cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Download ``pack`` (from ``info()``), check its SHA-256 and unpack it. ``fetch(url)`` yields chunks of bytes. Only a press of the
    button calls this; nothing about the reader is sent. A pack that does not match is deleted and reported."""
    where = pack_folder(addons, pack) if "name" in pack else folder(addons, pack["qt"])
    complete = (lambda p: (p / pack["needs"]).is_dir()) if "needs" in pack else installed
    what = PACK_NAMES.get(pack.get("name", ""), "the web view")
    where.parent.mkdir(parents=True, exist_ok=True)
    part = where.parent / f"{where.name}.tar.xz.part"
    digest, done = hashlib.sha256(), 0
    try:
        with open(part, "wb") as out:
            for chunk in fetch(pack["url"]):
                if cancelled():
                    raise WebPackError(f"The download of {what} was cancelled.")
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                progress(done, int(pack.get("size", 0)))
        if digest.hexdigest() != pack["sha256"]:
            raise WebPackError(f"The downloaded {what} does not match the one built with this program, so it was deleted. Try again later.")
        unpack(part, where, complete)
        return where
    finally:
        part.unlink(missing_ok=True)


def unpack(archive: Path, where: Path, complete: Callable[[Path], bool] = installed) -> None:
    staging = where.with_name(where.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        with tarfile.open(archive, mode="r:xz") as tar:
            tar.extractall(staging, filter="data")      # no paths outside the folder, no device files
        if not complete(staging):
            raise WebPackError("The download is incomplete, so it was not kept. Try again later.")
        shutil.rmtree(where, ignore_errors=True)
        staging.rename(where)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
