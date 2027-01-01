"""The voices the reader can choose (D28): the list in ``defaults/voices.yaml``, what is on this computer, and downloading one.

No Qt here. A voice is downloaded only when the reader asks for it (Play or Choose), only from the address in the list, and kept only if
its SHA-256 matches; otherwise the file is removed and the reader told. Nothing about the reader is sent.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import yaml

CHUNK = 1 << 16
SAMPLE = "This is how your answers will sound."
ANY = ""                      # a filter that lets everything through


class VoiceDownloadError(RuntimeError):
    """The voice could not be downloaded or did not match its checksum; the message says which and what to do."""


class DownloadCancelled(Exception):
    pass


@dataclass(frozen=True)
class VoiceFile:
    url: str
    size: int
    sha256: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Voice:
    id: str                   # <engine>:<name>
    engine: str
    name: str
    label: str
    language: str = ""        # "" for a voice put into the folder by hand: nothing is known about it
    accent: str = ""
    gender: str = ""
    quality: str = ""
    lang: str = ""            # Kokoro's code for the language it is spoken in (en-us, fr-fr, ...); "" for Piper
    files: tuple = field(default_factory=tuple)
    model_card: str = ""

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def listed(self) -> bool:
        return bool(self.files)


def _read(data: dict) -> List[Voice]:
    out = []
    for v in data.get("voices") or []:
        out.append(Voice(id=v["id"], engine=v["engine"], name=v["name"], label=v.get("label") or v["name"], language=v.get("language", ""),
                         accent=v.get("accent", ""), gender=v.get("gender", ""), quality=v.get("quality", ""), lang=v.get("lang", ""),
                         files=tuple(VoiceFile(f["url"], int(f["size"]), f["sha256"]) for f in v.get("files") or []),
                         model_card=v.get("model_card", "")))
    return out


@lru_cache(maxsize=1)
def listed() -> tuple:
    text = files("doc_explainer_ui").joinpath("defaults/voices.yaml").read_text(encoding="utf-8")
    return tuple(_read(yaml.safe_load(text)))


def engine_ready(engine: str) -> bool:
    """Whether this app can speak with ``engine``: Kokoro needs the optional ``kokoro-onnx`` (pip install 'doc-explainer-ui[kokoro]')."""
    if engine != "kokoro":
        return True
    from . import web_pack
    web_pack.take_up()                        # the program without Python: its Kokoro pack, once downloaded (D28)
    return importlib.util.find_spec("kokoro_onnx") is not None


def installed(voice: Voice, folder: str) -> bool:
    if voice.engine not in ("piper", "kokoro"):
        return False
    base = Path(folder).expanduser()
    if not voice.listed:                      # found in the folder: there (a missing .onnx.json is reported when it speaks)
        return (base / f"{voice.name}.onnx").exists()
    return all((base / f.filename).exists() for f in voice.files)


def catalog(folder: str, voices: Optional[Iterable[Voice]] = None) -> List[Voice]:
    """The listed voices, then Piper voices put into ``folder`` by hand (without language, accent or gender)."""
    known = [v for v in (listed() if voices is None else voices) if engine_ready(v.engine)]
    names = {v.name for v in known if v.engine == "piper"}
    own = sorted(f.stem for f in Path(folder).expanduser().glob("*.onnx") if f.stem not in names)
    return known + [Voice(id=f"piper:{n}", engine="piper", name=n, label=n) for n in own]


def choices(voices: Iterable[Voice], language: str = ANY, accent: str = ANY, gender: str = ANY) -> List[Voice]:
    """Narrowed by each filter that is set. A voice put in by hand is known by nothing but its name: it always stays in sight."""
    return [v for v in voices if not v.language or ((not language or v.language == language) and (not accent or v.accent == accent)
                                                     and (not gender or v.gender == gender))]


def values(voices: Iterable[Voice], what: str) -> List[str]:
    return sorted({getattr(v, what) for v in voices} - {""})


def megabytes(size: int) -> str:
    return f"{size / 1e6:.0f} MB"


def _fetch(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "doc-explainer"}), timeout=30)


def download(voice: Voice, folder: str, progress: Callable[[int, int], None] = lambda done, total: None,
             cancelled: Callable[[], bool] = lambda: False, fetch: Callable = _fetch) -> None:
    """Every file of the voice into ``folder``, each checked against its SHA-256 before it takes its name. A file that does not match, a
    failed connection or a cancel leaves nothing behind."""
    if not voice.listed:
        raise VoiceDownloadError(f"{voice.label} is not in the list of voices, so there is nothing to download.")
    base = Path(folder).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    total, done = voice.size, 0
    finished: List[Path] = []
    try:
        for f in voice.files:
            target, part = base / f.filename, base / (f.filename + ".part")
            digest = hashlib.sha256()
            try:
                with fetch(f.url) as answer, open(part, "wb") as out:
                    while chunk := answer.read(CHUNK):
                        if cancelled():
                            raise DownloadCancelled()
                        out.write(chunk)
                        digest.update(chunk)
                        done += len(chunk)
                        progress(done, total)
            except OSError as e:
                raise VoiceDownloadError(f"Downloading {voice.label} failed ({e}). Check the network and try again.") from e
            if digest.hexdigest() != f.sha256:
                raise VoiceDownloadError(f"{f.filename} did not match its checksum, so it was removed. Try again later; if it happens "
                                         "again, the voice may have changed on its page.")
            os.replace(part, target)
            finished.append(target)
    except BaseException:
        for f in voice.files:
            (base / (f.filename + ".part")).unlink(missing_ok=True)
        for path in finished:                     # half a voice is no voice
            path.unlink(missing_ok=True)
        raise


def by_id(voices: Iterable[Voice]) -> Dict[str, Voice]:
    return {v.id: v for v in voices}
