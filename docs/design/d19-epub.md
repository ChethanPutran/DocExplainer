# D19: EPUB books

Purpose: open an EPUB and use everything the app can do with a PDF, also for long books.

Status: built 2026-12-27 with the proposals of section 7, asked for by the owner. Tried with nine real books (section 9), off screen. The owner has not confirmed the
fixed pages yet, and it was not tried by hand in the running app.

## 1. The problem with pages
An EPUB has no pages; its text flows. But much of the app counts in pages: processing a book bit by bit, the interactive reading mode, what the reader has "seen",
places of citations, reading time. Chapters are no substitute: "seen to the end of the page" would then be the whole chapter, and answers would
give away what comes later in it.

## 2. Main decision: the app makes a PDF copy with fixed pages
PyMuPDF, which the app and the server already use, reads EPUB and writes PDF. The app converts the book once, when it is opened, and from then on treats it as a PDF.

Tried on 2026-12-26 with a book made for the test (30 chapters, 150 headings):
| Question | Result |
|---|---|
| Time | About 1 second for 210 pages |
| Contents | Lost in the conversion, but readable before it and put back: 30 of 30 |
| Headings found by our PDF parser | 150 of 150, in the right order |
| Paragraphs | 1380 of 1470: some are joined at page breaks |
| Accents, Chinese | Kept |
| Hindi | **Comes out damaged** as text, so search and answers would be wrong |
| A fraction in MathML | Becomes "ab": the structure is lost |
| Converted twice | Not the same bytes |

One book made for a test is not proof. Task H1 repeats this with real books before the rest is built.

**What comes for free:** both reading modes, page by page processing, citations, highlights and a highlighted copy, snip, contents panel, find, page pictures, and
[D14](d14-equations-and-figures.md) and [D18](d18-hover-definitions.md) when they are built. The server needs no change.

**What it costs:** the text does not flow again when the window changes; zoom enlarges the page. Page numbers are the app's, not those of the printed book. Both are said in
the app ("Page 12 of 210 in this copy").

## 3. Converting (`gui/utils/epub_book.py`)
1. **Checks:** a real ZIP with the right `mimetype`; at most 500 MB unpacked, by the sizes in its directory and again while reading. `META-INF/encryption.xml` with more
   than fonts in it means copy protection: refused with a clear sentence. The app does not get around it.
2. **Layout:** A5, 11 points. The size is fixed, because places in the book depend on it. `convert_to_pdf`, then title, author and contents are written into the copy.
3. **Check of the text:** letters of the EPUB and of the copy are compared by script. If more than 2% of one script are lost or replaced, the app says that text of
   this language cannot be used by the tutor, and offers to read without it. This catches Hindi and similar scripts.
4. In a **separate process** with a time limit of 2 minutes: PyMuPDF must not be used from two threads, and a broken file must not take the app down.

**Where the copy lives:** `~/.doc_explainer/books/<hash of the EPUB>/<title>.pdf`, not in the cache. Highlights belong to the content of the copy, and a second conversion
has other bytes; clearing the cache would lose them. For the same reason a copy is never made again by itself, also not after an update of PyMuPDF.

`recent.json` notes the EPUB with its copy: the Recent menu shows the book, opening the EPUB again opens the same copy, also when the file was moved or renamed. Deleting the
document in the Library asks whether to delete the copy with it, and names the number of highlights in it.

## 4. In the app
- `.epub` in the open dialogs, drag and drop, and "Open link" (`application/epub+zip`). "Preparing the book..." while it is converted.
- Then the usual question about the reading mode. For books, "as I read" is chosen beforehand: a graph of 300 pages is many paid calls.
- Links inside the book: PyMuPDF keeps what it can. A click on a link to the web opens the browser, as in a PDF.

## 5. Security
Scripts in a book are not run and pictures from the web are not fetched; a test holds both. Nothing is unpacked to the disk, so a name like `../../x` in the archive has no effect.

## 6. Tests
- A book made in the test: contents, title, pages. Opened twice: one conversion, same document. Renamed: the same.
- Copy protection, not a ZIP, a missing chapter, too large, cut off in the middle: one clear sentence each, and no half-made copy is left behind.
- A book in Hindi: the reader is warned.
- A script and a picture with a web address in the book: no request.
- By hand, before it is called done: 5 real books (novel, textbook with formulas, many pictures, another language, more than 800 pages), with contents, a citation and a highlight.

## 7. Decisions for the owner
1. Fixed pages instead of flowing text? *Proposed: yes; the price of flowing text is in section 8.*
2. Books with many formulas in MathML lose their structure. *Proposed: accept, and say so when a book has them.*
3. Other programs that use the server directly cannot send an EPUB. *Proposed: accept for now.*

## 8. Choices not taken
- **A viewer with flowing text and a parser of its own:** the better reading experience. It needs made-up pages, counted the same way in the app and the server, and its own answers for
  reading modes, highlights, places and citations. Many times the work. The copy does not stand in its way: it could come later for reading only.
- Converting on the server: the app would then need to fetch the copy to show it.
- Calibre: converts better, but is a large program that the reader would have to install.

## 9. Tried with real books, 2026-12-27
Books of Project Gutenberg and the EPUB 3 samples of the IDPF. "Contents": entries of the contents that lead to the page where their title stands.

| Book | Pages | Seconds | Contents | Noticed |
|---|---|---|---|---|
| Frankenstein (novel) | 194 | 1.3 | 32 of 32 | |
| War and Peace | 1618 | 10.5 | 385 of 385 | Opens in the viewer in 1 s once converted; the service reads the copy in 89 s |
| Pride and Prejudice | 326 | 2.8 | 63 of 63 | The service finds few chapters as headings (ISS-0066) |
| Die Verwandlung (German) | 50 | 0.6 | 5 of 5 | |
| Dream of the Red Chamber (Chinese) | 743 | 4.5 | 1 of 1 | Text correct |
| Alice, Peter Rabbit (pictures) | 125, 41 | 1.0, 0.4 | 6 of 6, 2 of 2 | 42 and 31 pictures in the copies |
| A First Course in Linear Algebra | 799 | 9.8 | 94 of 94 | 10281 formulas in MathML: brackets and signs are lost, not only fractions. The app says so and recommends a PDF |
| Mahabharata (Devanagari) | 5113 | 60 | | Text damaged; the check of section 3 notices it |

No book in another script than Devanagari was called damaged.

## 10. As built
- `gui/utils/epub_convert.py` is the separate program, `epub_book.py` starts it and keeps the copy; `book.json` next to the copy says what it is (pages, formulas, lost scripts).
  The hash of the EPUB leads to its copy, so `recent.json` needs no entry for it: Recent holds the copy, shown by the title of the book.
- Damaged text: the letters are compared first; for scripts with vowel signs also the words, because there the letters can be complete and the words wrong. Such a book opens for
  reading only and is never sent to the service, also not from Recent or at the next start.
- The converter has a limit of 4 GB of memory besides the 2 minutes (on Linux).
- Links to `http(s)` and inside the book stay in the copy; links to files of the computer are taken out. The PDF viewer of the app does not follow links yet, in any PDF (ISS-0067).
- Deleting a book in the Library asks about the copy. After a yes, the highlights go too, since they belong to its pages.

Limits: a copy that was opened for reading only is not in the Library, so it is deleted by hand (`~/.doc_explainer/books`).
