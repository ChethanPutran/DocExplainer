"""EPUB books become PDF copies with fixed pages (docs/design/d19-epub.md)."""
import http.server
import json
import threading
import time
import zipfile
from pathlib import Path

import pymupdf
import pytest

from doc_explainer_ui.gui.utils import epub_book, epub_convert
from doc_explainer_ui.gui.utils.background import Cancelled
from doc_explainer_ui.gui.utils.epub_book import BookError, about, delete_copy, prepare

ENGLISH = "The quick brown fox jumps over the lazy dog while seven wizards mix a potion of zinc and jade. "
HINDI = "क्षेत्र में प्रकाश संश्लेषण की प्रक्रिया पौधों के लिए अत्यंत महत्वपूर्ण है और इसका अध्ययन विज्ञान में किया जाता है। "
CONTAINER = ('<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
             '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')


def make_epub(path, chapters=3, text=ENGLISH, extra="", title="A Book: of Tests", leave_out=(), more=None, mimetype=b"application/epub+zip"):
    items = "".join(f'<item id="c{i}" href="c%20{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(chapters))
    spine = "".join(f'<itemref idref="c{i}"/>' for i in range(chapters))
    opf = (f'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
           f'<dc:title>{title}</dc:title><dc:creator>Ann Lee</dc:creator><dc:identifier id="id">x</dc:identifier><dc:language>en</dc:language></metadata>'
           f'<manifest>{items}<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/></manifest><spine toc="ncx">{spine}</spine></package>')
    points = "".join(f'<navPoint id="n{i}" playOrder="{i + 1}"><navLabel><text>Chapter {i + 1}</text></navLabel><content src="c%20{i}.xhtml"/></navPoint>' for i in range(chapters))
    ncx = f'<?xml version="1.0"?><ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><head/><docTitle><text>t</text></docTitle><navMap>{points}</navMap></ncx>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", mimetype)
        files = {"META-INF/container.xml": CONTAINER, "OEBPS/content.opf": opf, "OEBPS/toc.ncx": ncx, **(more or {})}
        for i in range(chapters):
            files[f"OEBPS/c {i}.xhtml"] = (f'<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>c</title></head><body><h1>Chapter {i + 1}</h1>'
                                           + f"<p>{text * 6}</p>" * 6 + extra + "</body></html>")
        for name, data in files.items():
            if name not in leave_out:
                z.writestr(name, data, zipfile.ZIP_DEFLATED)
    return str(path)


@pytest.fixture
def books(tmp_path):
    return tmp_path / "books"


def refused(path, books, **more):
    with pytest.raises(BookError) as e:
        prepare(str(path), books, **more)
    assert not books.exists() or list(books.iterdir()) == []                  # no half-made copy
    return str(e.value)


# ----------------------------------------------------------------------------- the copy
def test_a_book_becomes_a_pdf_with_its_contents(tmp_path, books):
    book = prepare(make_epub(tmp_path / "x.epub"), books)
    with pymupdf.open(book.path) as copy:
        assert [t[:2] for t in copy.get_toc()] == [[1, "Chapter 1"], [1, "Chapter 2"], [1, "Chapter 3"]]
        assert all(f"Chapter {i}" in copy[page - 1].get_text() for i, (_, _, page) in enumerate(copy.get_toc(), 1))
        assert copy.page_count == book.pages > 3 and (copy.metadata["title"], copy.metadata["author"]) == ("A Book: of Tests", "Ann Lee")
        assert tuple(round(x) for x in copy[0].rect[2:]) == (420, 595)
    assert Path(book.path).name == "A Book of Tests.pdf" and book.new and book.lost == [] and book.formulas == 0


def test_a_book_is_converted_once_wherever_it_lies(tmp_path, books, monkeypatch):
    first = prepare(make_epub(tmp_path / "x.epub"), books)
    (tmp_path / "x.epub").rename(tmp_path / "renamed.epub")
    monkeypatch.setattr(epub_book, "_convert", lambda *a: pytest.fail("converted again"))
    again = prepare(str(tmp_path / "renamed.epub"), books)
    assert (again.path, again.pages, again.new) == (first.path, first.pages, False) and about(first.path).pages == first.pages


def test_links_to_the_web_and_inside_the_book_stay(tmp_path, books):
    book = prepare(make_epub(tmp_path / "x.epub", extra='<p><a href="https://example.org/a">web</a> <a href="c%200.xhtml">back</a> <a href="file:///etc/passwd">no</a></p>'), books)
    with pymupdf.open(book.path) as copy:
        links = [x for p in copy for x in p.get_links()]
    assert {x["uri"] for x in links if x["kind"] == pymupdf.LINK_URI} == {"https://example.org/a"}
    assert any(x["kind"] == pymupdf.LINK_GOTO and x["page"] == 0 for x in links) and not any("passwd" in str(x) for x in links)


# ----------------------------------------------------------------------------- text that is damaged
def test_a_script_that_comes_out_damaged_is_noticed(tmp_path, books):
    book = prepare(make_epub(tmp_path / "hi.epub", text=HINDI + ENGLISH), books)
    assert book.lost == ["Devanagari"] and about(book.path).lost == ["Devanagari"]


@pytest.mark.parametrize("text", ["Größe, naïveté, Łódź und Ærøskøbing sind schöne Wörter für diesen Versuch. ", "Быстрая коричневая лиса прыгает через ленивую собаку. ",
                                  "光合作用是植物利用光能把二氧化碳和水转化为有机物的过程。", "efficient office fluffy affluent waffle final flow "])
def test_text_that_survives_is_not_called_damaged(tmp_path, books, text):
    assert prepare(make_epub(tmp_path / "x.epub", text=text), books).lost == []


def test_letters_that_are_replaced_or_missing_are_counted_by_script():
    russian = "Быстрая лиса прыгает через собаку. " * 20
    assert epub_convert.lost_scripts(ENGLISH * 5 + russian, ENGLISH * 5) == ["Cyrillic"]
    assert epub_convert.lost_scripts(ENGLISH * 5 + "лиса", ENGLISH * 5) == []                       # a word is no reason to warn
    assert epub_convert.lost_scripts(ENGLISH * 5, ENGLISH.upper() * 5) == []


def test_formulas_are_counted(tmp_path, books):
    math = '<p><math xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mi>a</mi><mi>b</mi></mfrac></math></p>'
    assert prepare(make_epub(tmp_path / "x.epub", extra=math), books).formulas == 3


# ----------------------------------------------------------------------------- books that are refused
def test_copy_protection_is_refused_but_locked_fonts_are_fine(tmp_path, books):
    def locked(method):
        return {"META-INF/encryption.xml": '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" xmlns:enc="http://www.w3.org/2001/04/xmlenc#">'
                                           f'<enc:EncryptedData><enc:EncryptionMethod Algorithm="{method}"/></enc:EncryptedData></encryption>'}
    assert "copy-protected" in refused(make_epub(tmp_path / "a.epub", more=locked("http://www.w3.org/2001/04/xmlenc#aes128-cbc")), books)
    assert prepare(make_epub(tmp_path / "b.epub", more=locked("http://www.idpf.org/2008/embedding")), books).pages


def test_what_is_no_book_is_refused(tmp_path, books):
    (tmp_path / "text.epub").write_text("hello")
    assert "not an EPUB" in refused(tmp_path / "text.epub", books)
    assert "not an EPUB" in refused(make_epub(tmp_path / "zip.epub", mimetype=b"application/zip"), books)
    assert "cannot be read" in refused(tmp_path / "nothing.epub", books)
    whole = Path(make_epub(tmp_path / "whole.epub")).read_bytes()
    (tmp_path / "cut.epub").write_bytes(whole[:len(whole) // 2])
    assert "cut off" in refused(tmp_path / "cut.epub", books)
    broken = whole[:1500] + bytes(400) + whole[1900:]
    (tmp_path / "broken.epub").write_bytes(broken)
    assert "damaged" in refused(tmp_path / "broken.epub", books)


def test_a_missing_chapter_is_named(tmp_path, books):
    assert "c 1.xhtml is missing" in refused(make_epub(tmp_path / "x.epub", leave_out=["OEBPS/c 1.xhtml"]), books)


def test_a_book_that_unpacks_to_too_much_is_refused(tmp_path, monkeypatch):
    path = make_epub(tmp_path / "x.epub", more={"OEBPS/big.bin": b"0" * 3_000_000})
    monkeypatch.setattr(epub_convert, "MOST_BYTES", 2_000_000)
    with pytest.raises(epub_convert.Refused, match="too large"):
        epub_convert.look_inside(path)
    data = Path(path).read_bytes().replace((3_000_000).to_bytes(4, "little"), (10).to_bytes(4, "little"))            # the sizes in the file lie
    Path(path).write_bytes(data)
    with pytest.raises(epub_convert.Refused):
        epub_convert.look_inside(path)


def test_a_book_that_takes_too_long_and_a_reader_who_leaves(tmp_path, books, monkeypatch):
    slow = tmp_path / "slow.py"
    slow.write_text("import time; time.sleep(60)")
    monkeypatch.setattr(epub_book, "_CONVERTER", slow)
    path, start = make_epub(tmp_path / "x.epub"), time.monotonic()
    assert "longer than" in refused(path, books, seconds=0.3)
    gone = threading.Event()
    gone.set()
    with pytest.raises(Cancelled):
        prepare(path, books, gone)
    assert time.monotonic() - start < 10 and list(books.iterdir()) == []


def test_a_converter_that_crashes_is_a_clear_sentence(tmp_path, books, monkeypatch):
    crash = tmp_path / "crash.py"
    crash.write_text("import os; os.abort()")
    monkeypatch.setattr(epub_book, "_CONVERTER", crash)
    assert "could not be converted" in refused(make_epub(tmp_path / "x.epub"), books)


# ----------------------------------------------------------------------------- hostile books
def test_nothing_is_fetched_run_or_unpacked(tmp_path, books):
    asked = []

    class Web(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(404)
            self.end_headers()

        def log_message(self, *a):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Web)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    at = f"http://127.0.0.1:{server.server_port}"
    extra = (f'<img src="{at}/a.png"/><link rel="stylesheet" href="{at}/s.css"/><style>@import url({at}/i.css); p {{background: url({at}/b.png)}}</style>'
             f'<script>document.write("SCRIPT RAN"); fetch("{at}/x")</script><script src="{at}/y.js"></script>')
    book = prepare(make_epub(tmp_path / "x.epub", extra=extra, more={"../../evil.txt": "x", "json.py": "raise SystemExit"}), books)
    server.shutdown()
    with pymupdf.open(book.path) as copy:
        assert "SCRIPT RAN\n" not in "".join(p.get_text() for p in copy).replace('document.write("SCRIPT RAN', "")
    assert asked == [] and not list(tmp_path.rglob("evil.txt")) and sorted(p.name for p in Path(book.path).parent.iterdir()) == ["A Book of Tests.pdf", "book.json"]


def test_a_title_cannot_lead_out_of_the_folder(tmp_path, books):
    book = prepare(make_epub(tmp_path / "x.epub", title="../../../etc/ev:il"), books)
    assert Path(book.path).parent.parent == books and ".." not in Path(book.path).name


@pytest.mark.parametrize("title,name", [("महाभारत", "महाभारत.pdf"), ("Alice\u2019s Day: a/b", "Alice\u2019s Day a b.pdf"), ("..", "book.pdf"), ("a\u202eb\n", "a b.pdf")])
def test_the_copy_is_called_by_the_title(title, name):
    assert epub_book._file_name(title) == name and len(epub_book._file_name("महा" * 200).encode()) <= 204


# ----------------------------------------------------------------------------- deleting
def test_only_the_copy_of_a_book_is_deleted(tmp_path, books):
    book = prepare(make_epub(tmp_path / "x.epub"), books)
    own = tmp_path / "own.pdf"
    own.write_bytes(b"%PDF")
    (tmp_path / "book.json").write_text(json.dumps({"file": "other.pdf", "pages": 1, "formulas": 0, "lost": []}))
    with pytest.raises(ValueError):
        delete_copy(str(own))
    delete_copy(book.path)
    assert own.exists() and list(books.iterdir()) == [] and (tmp_path / "x.epub").exists()
