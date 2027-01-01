"""The web view as a pack (D26 section 3 item 5, X6): offered only in a program built with one, downloaded only on a press, checked against
the SHA-256 written at build time, unpacked whole or not at all, and loaded before QApplication at the next start."""
import hashlib
import io
import tarfile

import pytest

from doc_explainer_ui.gui.utils import web_pack


def archive(files: dict) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:xz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return raw.getvalue()


GOOD = {"lib/libQt6WebEngineCore.so.6": b"core", "PySide6/QtWebEngineWidgets.abi3.so": b"bindings", "resources/icudtl.dat": b"icu"}


def pack_of(data: bytes, sha=None) -> dict:
    return {"qt": "6.11.0", "url": "https://example.invalid/webengine.tar.xz", "size": len(data),
            "sha256": sha or hashlib.sha256(data).hexdigest()}


def chunks(data):
    return lambda url: iter([data[:10], data[10:]])


def test_a_checked_pack_is_unpacked_where_the_next_start_looks(tmp_path):
    data = archive(GOOD)
    seen = []
    where = web_pack.download(pack_of(data), str(tmp_path), chunks(data), progress=lambda done, total: seen.append((done, total)))
    assert where == web_pack.folder(str(tmp_path), "6.11.0") and web_pack.installed(where)
    assert (where / "resources" / "icudtl.dat").read_bytes() == b"icu" and seen[-1] == (len(data), len(data))
    assert [p.name for p in where.parent.iterdir()] == ["6.11.0"]                   # no .part, no staging folder left


@pytest.mark.parametrize("files, sha, message", [
    (GOOD, "0" * 64, "does not match"),
    ({"PySide6/QtWebEngineWidgets.abi3.so": b"x"}, None, "incomplete"),
])
def test_a_wrong_or_incomplete_pack_is_refused_and_nothing_is_kept(tmp_path, files, sha, message):
    data = archive(files)
    with pytest.raises(web_pack.WebPackError, match=message):
        web_pack.download(pack_of(data, sha), str(tmp_path), chunks(data))
    assert not any((tmp_path / "webengine").iterdir())


def test_a_pack_cannot_write_outside_its_folder(tmp_path):
    data = archive({**GOOD, "../../escaped.txt": b"no"})
    with pytest.raises(Exception):
        web_pack.download(pack_of(data), str(tmp_path / "addons"), chunks(data))
    assert not (tmp_path / "escaped.txt").exists() and not (tmp_path.parent / "escaped.txt").exists()


def test_a_cancelled_download_keeps_nothing(tmp_path):
    data = archive(GOOD)
    with pytest.raises(web_pack.WebPackError, match="cancelled"):
        web_pack.download(pack_of(data), str(tmp_path), chunks(data), cancelled=lambda: True)
    assert not any((tmp_path / "webengine").iterdir())


def test_the_loader_loads_the_libraries_in_order_and_points_qt_at_the_pack(tmp_path, monkeypatch):
    import PySide6
    where, qt_lib = tmp_path / "pack", tmp_path / "program"
    for name in web_pack.LIBRARIES:
        (where / "lib").mkdir(parents=True, exist_ok=True)
        (where / "lib" / name).write_bytes(b"")
    (where / "PySide6").mkdir()
    qt_lib.mkdir()
    (qt_lib / "libQt6Network.so.6").write_bytes(b"")
    opened, env = [], {"LD_LIBRARY_PATH": "/usr/lib/x"}
    monkeypatch.setattr(PySide6, "__path__", list(PySide6.__path__))
    assert web_pack.load(where, qt_lib, cdll=lambda path, mode: opened.append(path), env=env)
    assert opened == [str(qt_lib / "libQt6Network.so.6")] + [str(where / "lib" / n) for n in web_pack.LIBRARIES]
    assert str(where / "PySide6") in PySide6.__path__
    assert env["QTWEBENGINEPROCESS_PATH"] == str(where / "libexec" / "QtWebEngineProcess")
    assert env["QTWEBENGINE_RESOURCES_PATH"] == str(where / "resources")
    assert env["LD_LIBRARY_PATH"].split(":") == [str(where / "lib"), str(qt_lib), "/usr/lib/x"]
    assert not web_pack.load(tmp_path / "nothing", qt_lib, cdll=lambda path, mode: opened.append(path), env={})


def test_a_source_install_is_never_offered_a_pack(tmp_path, monkeypatch):
    assert not web_pack.load_at_start(str(tmp_path))                                 # not frozen
    assert web_pack.info(tmp_path / "missing.json") is None
    monkeypatch.setattr(web_pack, "available", lambda: False)
    monkeypatch.setattr(web_pack, "INFO", tmp_path / "missing.json")
    assert web_pack.offered() is None


def test_without_the_web_view_a_web_page_opens_as_its_copy_with_the_offer(qapp, monkeypatch, tmp_path):
    from doc_explainer_ui.gui.factories import viewer_factory
    from doc_explainer_ui.gui.widgets.common.web_pack_bar import WebPackBar
    from doc_explainer_ui.gui.widgets.viewers import web_viewer
    from doc_explainer_ui.gui.widgets.viewers.html_viewer import HTMLViewer
    monkeypatch.setattr(viewer_factory, "source_of", lambda path: {"url": "https://example.org/a"})
    monkeypatch.setattr(web_viewer, "available", lambda: False)
    monkeypatch.setattr(web_pack, "offered", lambda: pack_of(b"x" * 96_800_000))
    viewer = viewer_factory.ViewerFactory.create_viewer(str(tmp_path / "page.html"))
    assert isinstance(viewer, HTMLViewer)
    bar = viewer.findChild(WebPackBar)
    assert bar is not None and "97 MB" in bar.button.text()
    monkeypatch.setattr(web_pack, "offered", lambda: None)                           # a source install without WebEngine: as before
    assert viewer_factory.ViewerFactory.create_viewer(str(tmp_path / "page.html")).findChild(WebPackBar) is None


def test_the_bar_downloads_on_a_press_then_offers_a_restart(qapp, pump, tmp_path):
    from doc_explainer_ui.gui.widgets.common.web_pack_bar import WebPackBar
    calls, restarted = [], []

    def download(pack, addons, progress, cancelled):
        calls.append(addons)
        progress(50_000_000, 100_000_000)
        if len(calls) == 1:
            raise web_pack.WebPackError("The downloaded web view does not match the one built with this program, so it was deleted.")

    bar = WebPackBar(pack_of(b"x"), addons=str(tmp_path), download=download, restart_now=lambda: restarted.append(1))
    assert calls == []                                                                # nothing without a press
    bar.button.click()
    assert pump(lambda: bar.button.text() == "Try again", timeout=5) and "does not match" in bar.label.text()
    bar.button.click()
    assert pump(lambda: bar.button.text() == "Restart now", timeout=5) and not restarted
    bar.button.click()
    assert restarted == [1] and calls == [str(tmp_path)] * 2


def ocr_pack(data, **kw):
    return {"name": "ocr", "version": "0.1.0", "url": "https://example.invalid/ocr.tar.xz", "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "needs": "rapidocr_onnxruntime", **kw}


def test_a_pack_of_packages_goes_into_its_own_folder_and_must_hold_its_package(tmp_path):
    data = archive({"rapidocr_onnxruntime/__init__.py": b"", "cv2/__init__.py": b""})
    where = web_pack.download(ocr_pack(data), str(tmp_path), chunks(data))
    assert where == tmp_path / "ocr" / "0.1.0" and (where / "cv2" / "__init__.py").exists()
    bad = archive({"cv2/__init__.py": b""})
    with pytest.raises(web_pack.WebPackError, match="incomplete"):
        web_pack.download(ocr_pack(bad, version="0.2"), str(tmp_path), chunks(bad))
    assert not (tmp_path / "ocr" / "0.2").exists()


def test_the_service_is_told_where_packs_go(tmp_path, monkeypatch):
    import json
    from doc_explainer_ui.gui.utils import local_server
    listed = tmp_path / "packs.json"
    listed.write_text(json.dumps({"ocr": ocr_pack(b"x")}))
    assert web_pack.pack_folders(str(tmp_path / "addons"), listed) == [str(tmp_path / "addons" / "ocr" / "0.1.0")]
    monkeypatch.setattr(web_pack, "PACKS", listed)
    assert local_server._pack_folders()[0].endswith("/ocr/0.1.0")
    monkeypatch.setattr(web_pack, "PACKS", tmp_path / "missing.json")                 # a source install
    assert local_server._pack_folders() == []


def test_the_ocr_bar_needs_no_restart(qapp, pump, tmp_path):
    from doc_explainer_ui.gui.widgets.common.web_pack_bar import WebPackBar
    restarted = []
    bar = WebPackBar(ocr_pack(b"x" * 46_000_000), addons=str(tmp_path), download=lambda *a, **k: None,
                     restart_now=lambda: restarted.append(1))
    assert bar.button.text() == "Download local OCR (46 MB)" and "Scanned pages" in bar.label.text()
    bar.button.click()
    assert pump(lambda: "is ready" in bar.label.text(), timeout=5)
    assert bar.button.isHidden() and not restarted


def test_settings_offers_the_ocr_pack_only_when_the_service_lacks_local_ocr(qapp, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from doc_explainer_ui.config import UIConfig
    from doc_explainer_ui.gui.widgets.common.web_pack_bar import WebPackBar
    from doc_explainer_ui.gui.windows.settings_window import SettingsWindow
    window = SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: []))
    monkeypatch.setattr(web_pack, "packs", lambda path=None: {"ocr": ocr_pack(b"x")})
    window._offer_ocr_pack(SimpleNamespace(local_ready=True))
    assert window.ocr_pack.findChild(WebPackBar) is None
    window._offer_ocr_pack(SimpleNamespace(local_ready=False))
    window._offer_ocr_pack(SimpleNamespace(local_ready=False))
    assert len(window.ocr_pack.findChildren(WebPackBar)) == 1


def test_a_pack_for_this_process_is_taken_up_and_whisper_says_how_to_get_it(tmp_path, monkeypatch):
    from doc_explainer_ui.gui.widgets.voice import speech_model
    folder, path = tmp_path / "whisper" / "0.1.0", []
    env = {web_pack.VARIABLE: str(folder)}
    assert not web_pack.take_up(env, path)
    folder.mkdir(parents=True)
    assert web_pack.take_up(env, path) and path == [str(folder)] and not web_pack.take_up(env, path)
    monkeypatch.setattr(web_pack, "packs", lambda path=None: {"whisper": ocr_pack(b"x" * 19_000_000, name="whisper", needs="faster_whisper")})
    monkeypatch.setattr(web_pack, "take_up", lambda: False)
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", None)              # not in this program
    monkeypatch.setattr(speech_model, "downloaded", lambda name: False)
    with pytest.raises(speech_model.WhisperMissing, match=r"downloaded once \(19 MB\): Settings > Voice"):
        speech_model._default_loader("base")


def test_settings_offers_whisper_only_when_it_is_missing(qapp, monkeypatch):
    from unittest.mock import MagicMock
    from doc_explainer_ui.config import UIConfig
    from doc_explainer_ui.gui.widgets.common.web_pack_bar import WebPackBar
    from doc_explainer_ui.gui.windows import settings_window
    monkeypatch.setattr(web_pack, "packs", lambda path=None: {"whisper": ocr_pack(b"x" * 19_000_000, name="whisper", needs="faster_whisper")})
    real = settings_window.importlib.util.find_spec
    monkeypatch.setattr(settings_window.importlib.util, "find_spec", lambda name, *a: None if name == "faster_whisper" else real(name, *a))
    bar = settings_window.SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: [])).whisper_pack.findChild(WebPackBar)
    assert bar is not None and bar.button.text() == "Download Whisper (19 MB)" and "Speech to text" in bar.label.text()
    monkeypatch.setattr(settings_window.importlib.util, "find_spec", real)
    assert settings_window.SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: [])).whisper_pack.findChild(WebPackBar) is None


@pytest.mark.parametrize("name, package, holder, words", [("kokoro", "kokoro_onnx", "kokoro_pack", "Kokoro voices"),
                                                          ("moonshine", "moonshine_voice", "moonshine_pack", "Moonshine")])
def test_settings_offers_kokoro_and_moonshine_only_when_missing_and_says_what_next(qapp, pump, monkeypatch, name, package, holder, words):
    from unittest.mock import MagicMock
    from doc_explainer_ui.config import UIConfig
    from doc_explainer_ui.gui.widgets.common.web_pack_bar import WebPackBar
    from doc_explainer_ui.gui.windows import settings_window
    monkeypatch.setattr(web_pack, "packs", lambda path=None: {name: ocr_pack(b"x" * 20_000_000, name=name, needs=package)})
    real = settings_window.importlib.util.find_spec
    monkeypatch.setattr(settings_window.importlib.util, "find_spec", lambda n, *a: None if n == package else real(n, *a))
    bar = getattr(settings_window.SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: [])), holder).findChild(WebPackBar)
    assert bar is not None and bar.button.text() == f"Download {words} (20 MB)"
    bar._download = lambda *a, **k: None
    bar.button.click()
    assert pump(lambda: "open it again" in bar.label.text(), timeout=5)            # the list is made when Settings opens
    monkeypatch.setattr(settings_window.importlib.util, "find_spec", lambda n, *a: object() if n == package else real(n, *a))   # now there
    assert getattr(settings_window.SettingsWindow(UIConfig(), MagicMock(get_theme_names=lambda: [])), holder).findChild(WebPackBar) is None


def test_kokoro_voices_appear_once_their_pack_is_downloaded(monkeypatch):
    from doc_explainer_ui.gui.utils import voice_catalog
    taken = []
    monkeypatch.setattr(web_pack, "take_up", lambda: taken.append(1) or True)
    monkeypatch.setattr(voice_catalog.importlib.util, "find_spec", lambda name, *a: object() if taken and name == "kokoro_onnx" else None)
    assert voice_catalog.engine_ready("kokoro") and taken          # the pack is put on the import path before looking


def test_a_kokoro_voice_before_its_pack_says_where_to_get_it(monkeypatch):
    from doc_explainer_ui.gui.widgets.voice import kokoro_engine
    monkeypatch.setattr(web_pack, "packs", lambda path=None: {"kokoro": ocr_pack(b"x", name="kokoro", needs="kokoro_onnx")})
    monkeypatch.setattr(web_pack, "take_up", lambda: False)
    monkeypatch.setitem(__import__("sys").modules, "kokoro_onnx", None)
    kokoro_engine._load.cache_clear()
    with pytest.raises(kokoro_engine.KokoroUnavailable, match="downloaded once: Settings > Voice"):
        kokoro_engine._load("model", "voices")
