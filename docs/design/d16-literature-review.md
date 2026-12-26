# D16: Literature review draft, and references

Purpose: a first draft of a literature review from a collection, the reader's notes and highlights, in which each statement leads to its paper; and
references in and out as BibTeX, for Zotero and LaTeX.

Status: built 2026-12-27 with the proposals of section 8: the references first and on their own, then the draft. Tried with a live model on five papers 2026-12-27 (B4). What differs from
the plan is in sections 10 and 11.

## 1. What it is, and is not
A draft to rewrite, not a finished text. The app helps with order, coverage and references; the argument is the reader's. So there are steps with the
reader in between, not one button.

## 2. The steps
| Step | Who | Model calls |
|---|---|---|
| 1. Choose the collection, papers, question of the review, length, language | reader | 0 |
| 2. Cards of papers that have none | model, checked (D15) | 1 for each paper |
| 3. Outline: sections with a point to make and the papers for each | model | 1 |
| 4. Change the outline: rename, move, delete, add, assign papers | reader | 0 |
| 5. Write a section | model, checked | 1 for each section |
| 6. Edit, write a section again, export | reader | 0, or 1 each time |

Example: 10 papers without cards and 5 sections are 16 calls, shown before starting.

The outline must place every chosen paper or name it under "Not used", with a reason. Papers that were never opened are listed as missing: **nothing is
written about a paper without its text.**

## 3. Writing a section (`core/synthesis/review.py`)
- **It gets:** the point of the section, the cards of its papers with their quotes, the reader's notes and highlights in these papers, and the headings of the
  other sections with one line each, to avoid repetition. No whole papers: the cards were checked, and it keeps the request small.
- **Markers:** each source is numbered; the model puts `[[P3]]` behind a statement, as in [D08](d08-citations.md). `MarkerFilter` moves to `core/common`, because
  `core/synthesis` may not import `core/tutor`.
- **Checks in code:** a marker for a source that was not given is removed. A sentence that names a paper or a result but has no source is marked "no source" in
  the draft. Numbers in a sentence must occur in its sources; otherwise it is marked too. Marks are advice for the reader, and leave the export only when
  the reader has seen them.
- **The reader's own thoughts** (notes) are given as such, and come out as "a note of yours", never as a statement of a paper.

**An edited section is never overwritten.** "Write again" shows the new text beside the old one, and the reader chooses.

## 4. Notes and highlights
Notes are on the server, in the chat sessions of each document. Highlights, and with [D20](d20-notes-on-the-page.md) the notes on the page, are only on the computer with the app (`~/.doc_explainer/highlights/`). The app sends
those of the chosen papers with the request; the server uses them and does not store them. A box "Use my notes and highlights" shows how many there are,
because their text goes to the model's provider.

## 5. References (`core/research/bibtex.py`)
**Export:** a collection, a review or the whole list as `.bib`.
- Key: first author, year, first long word of the title (`vaswani2017attention`), with `a`, `b` for doubles. Once given it is stored and never changes, because
  it is then in the reader's own LaTeX file.
- Type and fields come from the imported entry if there is one. Otherwise `@misc` with `eprint` for arXiv, `@article` with a DOI, else `@misc`. **Missing fields
  (journal, pages) are left out and counted, never made up.**

**Import:** a `.bib` file, also as Zotero and Google Scholar export it.
- Shown first: new, already there (arXiv id, DOI, title, as when adding a paper), not readable with its line. Saved only on a click, into a collection if wanted.
- For a paper that is there, only empty fields are filled.
- Fields the app does not use are kept as they came and written out again.
- File paths in the entry (Zotero's `file`) are ignored: nothing is opened because a file says so.

`research.db` gets a table `bibliography` (user, paper, key, type, fields). No change to `papers`. A small reader and writer of our own: nested braces, quoted values,
`@string`, accents such as `{\"o}`. No new dependency.

There is no direct connection to Zotero: files are enough for a first version and need no key.

## 6. Storage, API, app
- `synthesis.db`: `reviews` (user, collection, question, settings, outline) and `review_sections` (text, sources, marks, `edited`, version before).
- `GET, POST /reviews`, `GET, PATCH, DELETE /reviews/{id}`, `POST /reviews/{id}/outline`, `POST /reviews/{id}/sections/{sid}/write`,
  `PATCH /reviews/{id}/sections/{sid}`, `GET /reviews/{id}/export?format=md|tex`, `POST /research/references/import` (`dry_run`), `GET /research/references/export`. Same in
  JSON-RPC and both SDK clients. Usage: activity `synthesis`. One request for each section, as for cards: progress and stopping come with it.
- Export: Markdown with `[@key]` (Pandoc) or LaTeX with `\cite{key}`, each with its `.bib`. Text is escaped for LaTeX.
- App: "Write a review" in the collection. A window with the outline on the left (drag to order), the text on the right, links to the passages, marks in the margin,
  "Import references" and "Export references" in the Research window.

## 7. Tests
- An invented marker is gone; a sentence without a source and a number that is in no source are marked.
- "Write again" on an edited section changes nothing before the reader agrees.
- An outline that forgets a paper: it appears under "Not used".
- Highlights are in the request and in no file of the server.
- BibTeX: out and in again gives the same papers and fields; keys stay when a paper with the same author and year is added; a broken entry does not stop the others;
  a second import adds nothing.
- LaTeX: `%`, `_`, `&`, `#`, `$` in titles.
- By hand, before it is called done: one review of 5 papers with a live model, every statement compared with its source.

## 8. Decisions for the owner
1. Notes and highlights in the request: ticked at first, or not? *Proposed: not ticked; it is the reader's own writing.*
2. Build references first, on their own? *Proposed: yes; small, no model calls, useful at once.*
3. The test by hand needs about 11 live calls. *Asked for when B4 is ready.*

## 9. Choices not taken
- The whole review in one request: too long for a good answer, and one change means paying for everything again.
- Whole papers for each section: better detail, but many times the tokens. A section that needs more can be written from [D11](d11-ask-across-documents.md)'s answers by hand.
- Finding further papers to cite: that is what the suggestions of [D03](d03-research-design.md) are for, and only what the reader adds is cited.

## 10. As built: references
- `core/research/bibtex.py` reads and writes, `references.py` decides what is new, `core/common/latex.py` turns LaTeX into plain text and back.
- A field is kept as it stands between its braces, `@string` names written out. Out and in again gives the same file.
- A key of an imported entry is taken over, unless another paper has it or this paper was given one before.
- An entry with the arXiv id of one paper and the DOI of another changes neither id.
- Only `http` and `https` addresses reach a paper. Zotero's `file` field is written out again, never opened.
- "Export references..." takes the selected collection if the Collections tab is in front, else all papers.

## 11. As built: the draft
- `core/synthesis/review.py` (prompts, checks), `review_service.py`, `review_store.py`; `MarkerFilter` is in `core/common/markers.py`.
- A stored text holds `[[1]]` for the first source of its section, so the reader can change the words around it. Marks are worked out on reading, never stored; what is
  stored is which ones the reader has looked at. A changed sentence is a new one to look at.
- "Write again" keeps the text that is there whether it was edited or not. The reader chooses between the two.
- A value whose quote was not found in the paper is no source. What a paper does not state is told to the model as such.
- Of a note or highlight that a text cites, only the page and its numbers are stored, not the words. The box counts the notes on the page and in conversations, and is
  unticked again for each review.
- A note is never exported as a citation of the paper.
- Sentences the reader has not looked at get a comment in the exported file (`<!-- check: ... -->`, `% check: ...`), and the app says so before.
- LaTeX comes as a document that compiles, with its `.bib`; the app asks before it replaces a `.bib` in the folder.
- An outline leaves out papers that could not be read and names them, instead of stopping.

Limits: a name or number that is in the source does not prove the statement. The checks compare words; they do not judge.
