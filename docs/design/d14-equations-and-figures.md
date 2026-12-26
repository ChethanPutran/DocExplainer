# D14: Equations and figures explained

Purpose: click an equation to see what each symbol means and where the paper says so; click a figure to see what it shows.

Status: built 2026-12-26 (E1 to E3, and the app part of E4). Two equations tried with a live model in the running app 2026-12-27, figures not; section 10 says what differs.

## 1. What exists, what is missing
- Snip sends a rectangle to a model that can see, with a question. The reader draws the rectangle and gets prose without links to definitions.
- The structure has kinds for equations and figures, but the PDF parser never makes an equation, and makes a figure only for pictures stored as
  images. Figures drawn with lines, usual in papers, are missed (ISS-0008).

Measured on 6 of the owner's papers (23 to 52 pages, 236 pages in all), counting only:
| Signal | Result |
|---|---|
| Blocks of text mostly in mathematical fonts | 16 to 1105 for each paper: equations arrive in many small pieces |
| Blocks with some mathematics that end in a number like (12) | 8 to 48 for each paper |
| Captions "Figure N" with a drawing or image directly above | 36 of 56 |

So fonts find mathematics reliably, the pieces must be joined, and about a third of the figures need another rule (caption above, or a drawing further
away) or the reader's own rectangle.

## 2. Main decision: beside the structure, not in it
Making new nodes in the parser would be the obvious way, and is **not** done. Each node has a place in reading order; new ones would move all later ones.
Saved positions, passages in the index and the graph depend on it, and the graph would be built again, one paid call for each section.

Instead, regions are found when a page is looked at, from the PDF kept in `uploads/`, and stored apart. **Every document already in the library
works at once, without processing.** ISS-0008 stays open for search and time estimates, which would need the nodes.

## 3. Finding regions (`core/document/regions.py`, no model)
`find_regions(page) -> [Region(id, kind, page, bbox, text, label)]`

- **Equation:** lines with at least 40% of the characters in a mathematical font (CMMI, CMSY, CMEX, MSBM, `*Math*`, Symbol, ...), standing apart from the
  running text. Pieces that overlap in height or nearly touch in one column are joined. A number in brackets at the right edge is the label.
  Mathematics inside a sentence is not a region.
- **Figure:** a caption, and the image or group of drawings closest to it in the same column: above first, then below. Tables: the same with
  `find_tables`, below the caption first.
- `id` = kind, page and rounded corner. The file never changes, so the id does not either. A version number of the rules is stored with the result.
- Scanned pages have no fonts: no regions. The app offers Snip.

## 4. Explaining (`core/tutor/regions.py`)
One request with a picture of the region (200 dpi), its text, and passages. It goes to the vision model, as for Snip.

**Passages for an equation:** two paragraphs before it, two after ("where d_k is ..."), sections called notation or preliminaries, and up to 4 found by
search. **For a figure:** its caption and the paragraphs that mention it by number. Nothing later than the page the reader is on, except the
paragraph that an equation runs into.

**Answer (JSON):**
| Equation | Figure |
|---|---|
| `latex` | `shows`: one or two sentences |
| `in_words`: read aloud | `parts`: axes, panels, colours, each with its meaning |
| `symbols`: symbol, meaning, quote | `finding`: what the authors conclude from it, quote |
| `purpose`: what it is for in this paper | `caution`: what can be misread, or empty |

**Checked in code,** as for models of papers ([D09](d09-paper-to-model.md)): each quote is looked for in the paper. Found: the meaning gets a link to the place.
Not found: the meaning is kept and marked "usual meaning, not stated here". The model is told to write "cannot be read" for unreadable values, and never
to estimate numbers from a plot.

`Finder` and `normalize` move from `core/lab/spec.py` to `core/common/quotes.py`: core packages may not import each other, and D15 needs them too.
`JsonLLM.ask_json` gets the optional `image` that `stream_text` already has.

The result is a fact about the document, not about the reader, so it is stored (`regions.db`: document, region, version, model) and costs one call once.
Deleted with the document. "Explain more simply" and other questions go to the normal chat, with the region attached like a snip, at the reader's level.

## 5. API
| Operation | Returns |
|---|---|
| `GET /documents/{id}/regions?page=` | Regions of a page; `[]` for formats without pages |
| `POST /documents/{id}/regions/{region_id}/explain` (`again`) | The checked explanation, stored or new |

Same in JSON-RPC and both SDK clients. Usage: activity `chat`. A document whose stored file is gone gives an error that says to open it again.

## 6. App (PDF viewer)
- With the pointer over a region: a thin frame. Right click: "Explain this equation" / "Explain this figure", above the existing entries. A plain click still
  selects text.
- The answer is a card in the chat: the typeset equation (`math_render.py`), a table of symbols with links, the purpose. If the LaTeX cannot be typeset, the
  picture is shown; it is never dropped silently.
- "Copy LaTeX", and "Wrong frame? Draw it", which starts Snip.
- Locked pages have no frames. Regions are asked for page by page, on a worker thread, when a page comes into sight.
- Web pages and Word files keep Snip in the first version: their equations are often markup and need another rule.

## 7. Tests
- PDFs made in the test: an equation in pieces becomes one region with its label; a formula in a sentence is none; two columns are not joined; a figure
  of lines and one from an image, caption below and above.
- A made-up quote gets no link and is marked. A definition on a later page is not in the prompt.
- The second request makes no model call; `again` does. Deleting the document deletes the rows.
- The structure and the ordinals of a document are the same before and after.
- By hand, before it is called done: 3 papers, 20 equations and 10 figures looked at. Goal: 18 and 8 framed correctly.

## 8. Decisions for the owner
1. The picture goes to the provider of the vision model, as with Snip. *Proposed: yes; only on a click.*
2. Trying it needs live calls to a vision model, about 30. *Asked for when E3 is ready.*

## 9. Choices not taken
- A model that finds the layout (Nougat, LayoutLM and others): large, slow without a graphics card, and fonts are enough for most papers.
- Explaining all equations when a document is processed: dozens of paid calls for a paper of which the reader asks about three.
- LaTeX from arXiv's source files: exact, but only for arXiv, and another download. Possible later to replace the transcription.

## 10. As built
Looked at on 3 papers (arXiv 1706.03762, 1512.03385, 1412.6980), a selection of pages drawn with their frames: every figure on them and all but a few
equations were framed correctly. Known faults: a short sentence right under an equation can come into its frame, and fractions in dense proofs can be cut a little.
- **Regions are not stored**, only explanations: finding them takes about 30 to 45 ms for a page. The version of the rules is kept with each explanation.
- **Captions** above or below: the arrangement in which most captions of the page get something of their own is taken, instead of a fixed order.
- Equations carry the line of text above and below them, by which the paragraphs around them are found in the structure.
- "The page the reader is on" is the page of the region, so that the stored explanation is the same for all.
- Quotes are compared after NFKC, so that a "fi" that is one sign in the PDF is found. Models of papers (D09) gain from it too.
- LaTeX in JSON with single backslashes is repaired instead of asked for again.
- Tables are explained like figures.
- The card is not part of the stored conversation. Asking again shows it at once, without a call. "Ask about it" attaches the picture like a snip.
- A page that is not processed yet gives `not_processed`; a stored file that is gone gives `file_missing`.
