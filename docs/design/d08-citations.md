# D08: From an answer to the passage it rests on

Purpose: a click on a source in an answer opens the document at that passage, with the paragraph highlighted and the sentence that fits best
highlighted more strongly.

Status: asked for by the owner and built 2026-12-26.

## 1. Who decides what
| What | Who | How sure |
|---|---|---|
| Which passage a statement comes from | the model, with a marker after the statement | as good as the model |
| That the passage exists and was given to the model | the service: any other marker is removed | certain |
| Which paragraph and sentence of the passage | the service: closest in meaning to the statement (local embedding model) | a best guess |
| Where it is on the page | the viewer, by comparing letters and digits only | certain, or it says that it did not find it |

The model is not asked for quotations: it would have to repeat text (more tokens) and small errors would make them impossible to find.

## 2. The service (`core/tutor/citations.py`)
- `Sources` numbers every piece of the document that goes into the prompt: how it begins, what is in front of the reader, the surrounding section,
  the similar passages. Each is written as `[P3, page 4]`.
- The model writes `[[P3]]` after a statement. The form is unlike `[3]`, which papers use for their own references.
- `MarkerFilter` takes the markers out of the stream, however it is cut into pieces, so they are never seen, spoken, copied, exported, or sent again
  with the conversation. It notes where in the text each one stood.
- `Sources.cite` turns them into `Citation(at, page, section, passage, sentence)`. `at` is a position in the text of the answer; `page` is `None`
  for documents without pages.
- They are part of the finished answer (`ChatResult.citations`) and of the stored message (`meta.citations`). The passage is stored as text, not
  as a node id: processing a document again gives new ids.
- "Only my selection" and summaries have no sources: the model gets only the text that the reader picked.
- If the sentence cannot be chosen, the citation is kept with its first paragraph. An answer is never lost because of its sources.

## 3. The app
- The links appear when the answer is complete: "p. 4", or "source" without pages. Pointing at one shows the section and the sentence. Inside an
  equation or a code block the link moves behind it.
- `show_passage(page, passage, sentence, found)` of each viewer scrolls and marks for 10 seconds. The marks are violet, which is not one of the
  reader's colours, and are not saved or exported. The reader's cursor and selection stay.
- Looking for the text (`widgets/viewers/passage.py`; the same in the page script of web pages): only letters and digits are compared, so spaces,
  hyphenation and markup do not matter. If the whole is not there (a page break in it, an equation written differently), its beginning and
  end are looked for.
- Not found (scanned page, changed web page): go to the section or page, and say so in the status bar.

## 4. Limits
- The model can name a passage that does not support the statement, or forget the marker. The highlight is there so that the reader can check.
- Conversations from before this have no links.
