# D20: Notes on the page

Purpose: write a note at a place in a document, see that it is there, and find it again.

Status: approved by the owner 2026-12-26, with the proposals in section 9. Built: N1 (section 3), and N2 (section 4, for PDFs and texts; `viewers/note_window.py`),
which was not tried in the running app yet. N3: the list (section 5), exports (section 6), "Ask about this note" (section 7).
N4: web pages and bookmarks (section 9). Left: trying all of it by hand (last line of section 8).

## 1. What exists, what is missing
| Today | Limit |
|---|---|
| Notes in the chat panel, "Save this selection to notes" | Belong to one conversation on the server; plain text without a link to the place |
| "Bookmark this place" | Such a note, with the page written in it; a click leads nowhere |
| Highlights in five colours, in every viewer | Know their exact place, but hold no words of the reader |
| "Save highlighted PDF" | Real annotations for PDFs; their comment is the highlighted text |

## 2. Main decision: a note is a highlight with words
Highlights already know their place in every viewer, are kept by the content of the file, work without the service and are exported. A highlight gets
four more fields: `id`, `note`, `created_at`, `changed_at` (UTC). Files from before this need no change: a highlight without `note` is only a highlight.

So notes stay on the reader's computer (`~/.doc_explainer/highlights/<hash>.json`), and the original file is never changed.

**Without selected text** (PDF): the note belongs to the paragraph under the pointer; on a figure or an empty spot, to that point (`rects` is a small square, without
colour). In other viewers text must be selected.

Notes in the chat panel stay what they are: notes about a conversation. The two are named apart: "Add note here" and "Save to conversation notes".

## 3. Notes must not get lost
Losing a colour is a nuisance; losing a written thought is not acceptable. Four things had to change first (ISS-0062; built 2026-12-26):
1. **Highlighting over a highlight** replaced it. Now the new highlight takes the note over; if there are several, their texts are put one below the other. (In a PDF
   only a highlight of exactly the same words is replaced; others lie on top of each other.)
2. **"Clear highlights"** removed everything without asking. Now it asks, keeps highlights with notes, and says how many. "Delete all notes..." is a separate entry that asks.
3. **A damaged file** counted as empty, and the next highlight wrote over it. Now it is moved to `<hash>.corrupt`, and the reader is told. A file that cannot be opened at
   all is left alone, and nothing is saved over it.
4. **Saving** wrote straight into the file and only logged a failure. Now it writes to a second file and swaps them. If that fails, the reader is told, and the note stays on
   the screen (in N2: in its window).

Deleting a single note shows "Note deleted. Undo" for 10 seconds instead of a question.

## 4. Writing and reading a note
- Select text, then "Add note here" in the menu, or Ctrl+Shift+N. A small window next to the place, with the cursor in it. No title, no form; colour is the last one used.
- It is saved one second after the last key, on leaving the window, on Esc, and when the tab or the app is closed. There is no Save button. A new note left empty is not kept.
- Plain text with line breaks. Equations between `$` are typeset when reading (`math_render.py`), as in the chat.
- Resting the pointer on a note shows it; a click opens it for writing. With [D18](d18-hover-definitions.md), a note comes before a definition.

| Viewer | How a note is shown |
|---|---|
| PDF | The highlight, and a small icon (`icons.py`) at its right end, drawn in `_paint`. A click on the icon opens the note; elsewhere a click still starts a selection |
| Text, HTML, Word, slides | The highlight with a dotted underline; a click on it opens the note |
| Web page | The same, by the page script (`paint`, `at`) |

A note is shown on locked pages only once they are unlocked, like their text.

## 5. The list
The panel on the left (F9) gets a third view, "Notes", next to pages and contents: all notes and highlights of the document in reading order, each with page, the
marked text in one line, the note and its time (`clock.py`).
- A click goes to the place and marks it for a moment. A filter for words, one for colour, and "only with notes".
- "Copy all" and "Export notes..." write Markdown: marked text as a quote, the note below, the page.

If a place is not found any more (a web page that changed), the marked text is searched with `find_passage`. If that fails too, the note stays in the list with "place not
found". It is never dropped.

## 6. In a saved PDF
- Each note becomes the comment of its highlight, so that other programs show it; a note at a point becomes a text annotation. The marked text is used only where there is
  no note, as today.
- For other formats, the PDF gets the notes as numbered pages at the end, with the numbers at their places.
- Comments that are already in a PDF, made with another program, are not read in the first version.

## 7. With other features
- [D16](d16-literature-review.md): notes on the page go into a review draft together with highlights, under the same box, and only if it is ticked.
- [D17](d17-search-everything.md): the app searches notes on the page with the highlights, on this computer.
- [D19](d19-epub.md): the question before deleting a book's copy counts notes too.
- **The tutor does not see notes by itself.** "Ask about this note" puts the marked text and the note into the question box, where the reader can change it before sending.

## 8. Tests
- A file with old highlights: read, shown, and saved again without loss.
- Highlighting over one and over two notes; "Clear highlights" with notes: every text is still there. A damaged file is kept aside. The disk is full: the text stays in the window.
- Closing the app 100 ms after the last key: the note is saved. Tab put to sleep and opened again: note and icon are there.
- PDF: a click on the icon opens the note, one beside it starts a selection; at 50% and 200% zoom, and on a turned page.
- Export opened with PyMuPDF: comments are the notes; the original has the same bytes as before.
- Without the service everything works. No request is made while writing a note.
- By hand in the running app: 10 notes in a paper with two columns; the saved PDF opened in another program.

## 9. Decisions of the owner (2026-12-26: as proposed)
1. Notes stay on this computer, not on the server? *Proposed: yes, as highlights do. Using the app on two computers would need a design for keeping both the same.*
2. "Bookmark this place" becomes a note at the place, without text, and so gets a link and a line in the list? Old bookmarks stay in the conversation notes. *Proposed: yes.*

## 10. Choices not taken
- A place for the existing notes on the server: they belong to conversations, and the same note would be missing in the next one. It would also need the service for each note.
- Writing into the reader's own PDF: the original is never changed. That is a rule of this project.
- Drawing with a pen, and answers to notes: useful with a tablet or several readers, not for one reader with a mouse.
