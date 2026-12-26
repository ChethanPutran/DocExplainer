"""Makes a PDF with fixed pages out of an EPUB. Run as a program of its own by ``epub_book.py``: ``epub_convert.py BOOK COPY REPORT``.

A broken or hostile book can then neither crash the app nor keep it busy. Nothing is unpacked to the disk, no script is run and nothing is fetched."""
import json
import posixpath
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import unquote
from xml.etree import ElementTree

MOST_BYTES, MOST_FILES, MOST_MEMORY = 500 * 1024 * 1024, 20_000, 4 * 1024 ** 3
PAPER, FONT_SIZE = "a5", 11             # never change them: every place in a book depends on them
LOST = 0.02                             # of the letters or words of one script
FEW = 200                               # letters of a script that are too few to judge by
_FONTS_ONLY = ("http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC")


class Refused(Exception):
    """Said to the reader as it is."""


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self._skip, self.formulas = [], 0, 0

    def handle_starttag(self, tag, attrs):
        tag = tag.rsplit(":", 1)[-1]
        self._skip += tag in ("script", "style", "head")
        self.formulas += tag == "math"
        self.parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag.rsplit(":", 1)[-1] in ("script", "style", "head"):
            self._skip = max(0, self._skip - 1)
        self.parts.append("" if tag in ("span", "b", "i", "em", "strong", "a", "sup", "sub", "small") else " ")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _xml(data, what):
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError:
        raise Refused(f"This book is damaged: {what} cannot be read.") from None


def _local(element):
    return element.tag.rsplit("}", 1)[-1]


def look_inside(path):
    """The text of the chapters in reading order, and the number of formulas. Raises ``Refused``."""
    try:
        book = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        raise Refused("This file is not an EPUB book, or it is damaged or cut off.") from None
    with book:
        entries = book.infolist()
        too_large = Refused("This book is too large: unpacked it has more than 500 MB.")
        if len(entries) > MOST_FILES or sum(e.file_size for e in entries) > MOST_BYTES:
            raise too_large
        names, left = {e.filename for e in entries}, MOST_BYTES

        def read(name):
            nonlocal left
            if name not in names:
                raise Refused(f"This book is incomplete: {posixpath.basename(name)} is missing.")
            try:
                with book.open(name) as f:
                    data = f.read(left + 1)                         # (the size in the directory can be a lie)
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, ValueError):
                raise Refused("This book is damaged.") from None
            except Exception as e:                                  # zlib.error
                raise Refused("This book is damaged.") from e
            left -= len(data)
            if left < 0:
                raise too_large
            return data
        if "mimetype" not in names or read("mimetype").strip() != b"application/epub+zip":
            raise Refused("This file is not an EPUB book.")
        if "META-INF/encryption.xml" in names:
            for data in _xml(read("META-INF/encryption.xml"), "its list of locked parts").iter():
                if _local(data) == "EncryptedData":
                    method = next((e.get("Algorithm") for e in data if _local(e) == "EncryptionMethod"), None)
                    if method not in _FONTS_ONLY:
                        raise Refused("This book is copy-protected, so the app cannot open it.")
        container = _xml(read("META-INF/container.xml"), "its table of files")
        root = next((e.get("full-path") for e in container.iter() if _local(e) == "rootfile" and e.get("full-path")), None)
        if not root:
            raise Refused("This book is damaged: it does not say what is in it.")
        package = _xml(read(root), "its table of files")
        files = {e.get("id"): e.get("href") or "" for e in package.iter() if _local(e) == "item"}
        chapters = [files.get(e.get("idref")) for e in package.iter() if _local(e) == "itemref"]
        if not chapters:
            raise Refused("This book has no chapters.")
        text, checked = _Text(), set()
        for href in chapters:
            if href is None:
                raise Refused("This book is incomplete: a chapter is missing.")
            name = posixpath.normpath(posixpath.join(posixpath.dirname(root), unquote(href.split("#")[0])))
            checked.add(name)
            text.feed(read(name).decode("utf-8", "replace"))
            text._skip = 0
            text.parts.append("\n")
        for e in entries:                                           # the rest is measured too, before MuPDF unpacks it
            if e.filename not in checked and not e.is_dir():
                read(e.filename)
        return "".join(text.parts), text.formulas


def _script(char, known={}):                                        # noqa: B006 - a cache on purpose
    if char not in known:
        known[char] = unicodedata.name(char, "?").split()[0].split("-")[0]
    return known[char]


def lost_scripts(before, after):
    """Scripts of which more than a few letters or words are missing or changed in the copy."""
    def letters(text):
        found = {}
        for c in unicodedata.normalize("NFKC", text).casefold():
            if unicodedata.category(c)[0] in "LM":
                found.setdefault(_script(c), Counter())[c] += 1
        return found

    def words(text, script):
        """Only for scripts whose letters change with their neighbours: there the letters can be there and the words not."""
        text = unicodedata.normalize("NFKC", text)
        return Counter(w for w in re.split(r"[^\w\u0300-\u036f\u0900-\u0dff\u0e00-\u0fff\u1000-\u109f\u1780-\u17ff\u200c\u200d]+", text)
                       if len(w) > 2 and all(_script(c) in (script, "ZERO") for c in w))
    first, second, lost = letters(before), letters(after), []
    for script, count in first.items():
        total = sum(count.values())
        if total < FEW or script in ("COMBINING", "MODIFIER"):
            continue
        gone = sum((count - second.get(script, Counter())).values()) / total
        if gone <= LOST and any(unicodedata.category(c)[0] == "M" for c in count):
            a, b = words(before, script), words(after, script)
            gone = sum((a - b).values()) / max(1, sum(a.values()))
            gone = 0.0 if gone <= 0.1 else gone                     # (words broken at the end of a line or page)
        if gone > LOST:
            lost.append(script.capitalize())
    return lost


def convert(source, target):
    import pymupdf
    book = pymupdf.open(source, filetype="epub")
    book.layout(rect=pymupdf.paper_rect(PAPER), fontsize=FONT_SIZE)
    if not book.page_count:
        raise Refused("This book has no pages.")
    contents, level = [], 0
    for depth, title, page, *_ in book.get_toc():
        level = max(1, min(depth, level + 1))
        contents.append([level, " ".join(title.split()) or "...", min(max(page, 1), book.page_count)])
    copy = pymupdf.open("pdf", book.convert_to_pdf())
    if contents:
        copy.set_toc(contents)
    known = {k: " ".join((book.metadata.get(k) or "").split()) for k in ("title", "author")}
    copy.set_metadata(known)
    for page in copy:                                               # a book has no business with files of the computer
        for link in page.get_links():
            if link["kind"] != pymupdf.LINK_GOTO and not (link["kind"] == pymupdf.LINK_URI and re.match(r"https?://", link.get("uri", ""))):
                page.delete_link(link)
    copy.save(target, garbage=3, deflate=True)
    return {**known, "pages": copy.page_count, "contents": len(contents)}, "\n".join(p.get_text() for p in copy)


def main(source, target, report):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MOST_MEMORY, MOST_MEMORY))
    except (ImportError, ValueError, OSError):                      # not on this system
        pass
    try:
        before, formulas = look_inside(source)
        about, after = convert(source, target)
        result = {**about, "formulas": formulas, "lost": lost_scripts(before, after)}
    except Refused as e:
        result = {"refused": str(e)}
    except MemoryError:
        result = {"refused": "This book needs too much memory to be opened."}
    with open(report, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main(*sys.argv[1:4])
