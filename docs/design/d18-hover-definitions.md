# D18: Definitions on hover

Purpose: rest the pointer on a term and see what it means in this document and where it was introduced.

Status: built 2026-12-26 on `feat/hover-definitions` (D1 to D3), with the proposals of section 7. Not yet tried by hand in the running app (section 6, last line).
- A term is not looked for across two blocks of a PDF page, nor across the end of a sentence.
- "As far as the reader has seen" ends before the first section that starts after the page (or the last heading) on screen; going back does not take terms away.
- Alt is asked for by a timer. A Python filter for all events of the application crashed when a web page was opened.

## 1. What exists, what is missing
- The knowledge graph has concepts with aliases, a definition from the text, and the place of both. `KnowledgeView.glossary(doc, ordinal)` gives the latest
  definition up to a position.
- `PdfViewer._word_at` knows the word under the pointer. Text viewers have a cursor for a position; the web viewer has a page script.
- Missing: finding a term of several words under the pointer, and the small window.

Measured on 2026-12-26: 2 of 9 documents have a graph, and 19 of their 34 concepts have a definition. **For most documents this shows nothing** until a graph is built.
Section 4 says what happens then.

## 2. No model call, no request on hover
When a document is ready, and again when the reader's position moves on, the app fetches the terms once and keeps them. Hovering only looks up in memory.
So it is immediate, free, and works while the model does not answer.

New: `GET /documents/{id}/terms?upto=` returns, for each concept introduced by then: name, aliases, `definition` (up to `upto`, possibly empty), page and section
where it is introduced and where it is defined, and `p_known`. Same in JSON-RPC and both SDK clients.

It is not `GET .../knowledge?upto=`, because that returns the definition even if it stands after `upto` (ISS-0061). The fix belongs there too, and both use `glossary`.

## 3. Finding the term (`gui/utils/terms.py`, no Qt)
- Names and aliases as lists of words, in lower case and without a plural ending, as `KnowledgeAdapter` compares them.
- From the word under the pointer, up to 4 words to each side. **The longest term that contains the word wins:** on "gradient" in "stochastic gradient
  descent" the whole term is shown.
- A word broken at the end of a line is joined with the next line.
- Terms of one or two letters only when written exactly the same, so that "AI" is not found in "ai".
- `_word_at` gives the *nearest* word, also from an empty margin. For hovering, the pointer must be inside the word.

## 4. What is shown
After 500 ms on a term, a small window next to it:

> **attention mask** · known
> A matrix that hides later words from the model.
> Defined on page 4 · Introduced on page 2 · *Explain*

- "Defined on page 4" goes there and marks the passage. "Explain" sends the usual request for the term to the chat; that one costs a call.
- Without a definition: "Introduced on page 2; the text gives no definition so far." Nothing is made up.
- "Known", "learning" or "new" comes from the learner model; with [D12](d12-carried-knowledge.md) also "known from *Title*".
- It goes away when the pointer leaves the term and the window, on scrolling, on a key, and while selecting. It never takes the keyboard.
- **No underlines in the text.** A page full of marked terms is hard to read. Holding Alt shows for a moment which terms on the page are known to the app.
- Without a mouse: "What is this?" in the menu of a selection opens the same window.

**No graph:** no window. Once for each document, the first rest on a word shows in the status bar: "Definitions need the knowledge graph. Build it in the Library."

Hovering is **not** recorded as evidence about the reader. A pointer resting somewhere is not a question.

## 5. Viewers
| Viewer | How |
|---|---|
| PDF | Mouse tracking on the page labels, `_page_words`. Locked pages: nothing |
| Text, HTML, Word, slides | Cursor for the position, words of its paragraph |
| Web page | The page script gets the word and its neighbours from the browser and passes them on. Built last |

`BaseDocumentViewer` gets `words_at(pos) -> (words, index, rectangle)`; the rest is shared. Setting `reading.hover_definitions: true` in `ui_config.yaml`, and a tick in
Settings.

## 6. Tests
- Longest term, plural, alias, line break, two columns; pointer in the margin: nothing.
- A definition after the reader's position is not in the response, the introduction is (fails today for `/knowledge`).
- 1000 moves of the pointer: no request. Position moves on: one request.
- Closing the document or putting it to sleep while a window is open: no error.
- By hand in the running app: 20 terms in 2 real papers; the window is never in the way of selecting text.

## 7. Decisions for the owner
1. On from the start? *Proposed: yes, after 500 ms.*
2. Is it enough for documents with a graph? *Proposed: yes for now. The other way is a model call for each word, which would send reading behaviour to the provider.*

## 8. Choices not taken
- Definitions from Wikipedia: another meaning than in the paper, and each word would go to an outside service.
- Finding definitions by patterns ("X is a ...") without a graph: many wrong ones, and a wrong definition is worse than none.
