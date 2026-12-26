# D15: Compare papers

Purpose: a table with one row for each paper and columns such as method, data, results and limitations, in which each cell links to its source.

Status: built 2026-12-26 with the proposals of section 8. Tried with a live model on five papers 2026-12-27 (C3). What differs from the plan is in section 10.

## 1. Main decision: one card for each paper, tables made from cards
Each paper is read once, into a **card**. A comparison only puts cards side by side.

- Adding a sixth paper costs one call, not six. The same paper in two comparisons costs nothing more.
- Each call sees one paper, so facts of one cannot end up in the row of another.
- [D16](d16-literature-review.md) writes from the same cards.

| Column | What it holds |
|---|---|
| Problem | What the paper wants to solve |
| Method | The main idea, in two sentences |
| Data | Datasets and sizes |
| Results | Metric, value, dataset, setting; several entries |
| Limitations | What the authors say themselves |
| Code | Address, if the paper gives one |

**The reader's own columns** are questions, such as "Which optimiser?" or "Tested on real robots?". A new column costs one call for each paper and is then
part of the card.

## 2. Reading a paper (`core/synthesis/cards.py`)
- Text: `PaperTextAdapter` (up to the references, with page and heading). If the paper is longer than `synthesis.max_paper_chars`, sections about method, results
  and limitations go first; the selection from `core/lab/spec.py` becomes a shared function that takes the pattern of headings.
- The whole paper is read, also what the reader has not reached: a comparison is a step outside reading in order, as in [D11](d11-ask-across-documents.md).
  The stored text is always complete, so partly processed documents work.
- Each entry is `{value, quote, page, state}`. The quote is looked for in the paper (`core/common/quotes.py`, see [D14](d14-equations-and-figures.md)):

| State | Meaning | Shown as |
|---|---|---|
| `stated` | The quote is in the paper | Link to the place |
| `unconfirmed` | There is a value, but its quote was not found | Marked, no link |
| `not_stated` | The paper does not say | "Not stated" |
| `by_reader` | The reader wrote it | Marked; never overwritten by a new reading |

"Not stated" is an answer. An empty cell means that the paper has not been read yet. The two never look alike.

**Limitations** are only those the authors name. What the model itself finds weak would look like a statement of the paper.

**Results are not ranked.** Nothing is marked as best and no averages are worked out: the same dataset with another split or budget cannot be compared.
The setting is shown with each value for that reason.

## 3. Storage (`core/synthesis`, file `synthesis.db`)
- `cards`: user, document, version of the prompt, entries, model, time. An older version is still shown, with "Read again".
- `comparisons`: user, name, optional collection, papers in order, columns in order. A comparison holds no facts, only what to show.
- Deleting a document deletes its card; the row stays with the title and "document deleted". Deleting a comparison keeps the cards.

## 4. API
| Operation | Does |
|---|---|
| `GET /documents/{id}/card`, `POST .../card` (`columns`, `again`) | The card; reads the paper if entries are missing: **one paper, one request** |
| `PATCH /documents/{id}/card` | What the reader changes |
| `GET, POST /comparisons`, `GET, PATCH, DELETE /comparisons/{id}` | Comparisons; reading one gives the table and which cards are missing |
| `GET /comparisons/{id}/export?format=md\|csv` | The table, with pages |

Same in JSON-RPC and both SDK clients. Usage: activity `synthesis`, charged to the paper.

The app asks for the missing cards one after the other. Progress, stopping and going on after an error follow from that, without a new kind of background
job (compare ISS-0053). What has been read stays.

## 5. App
- Research window, collection: "Compare papers". The reader ticks papers and columns and sees the cost before starting: "5 papers to read, 5 requests".
  When earlier cards have a recorded cost, an estimate in money is added.
- The table fills row by row. A paper that fails shows the reason and "Try again" in its row; the others go on.
- A click on a cell shows the full text, the quote and "Show in paper" (`_show_citation`, opening the document if needed). Double click edits.
- Papers that have never been opened are listed below the table with "Open". They have no text, and nothing is filled in for them from the model's memory.
- Papers as columns instead of rows: a switch, better for two or three papers.

## 6. Tests
- Three papers, one with an invented quote: its cell is `unconfirmed`, the others have the right page.
- A second comparison with the same papers: no model call. A new column: one call for each paper, asking for that column only.
- A cell the reader changed survives "Read again".
- Paper two of three fails: one and three are there; trying again reads only two.
- Text of paper A is never in the request for B. Another user's document: "not found".
- CSV: separators, quotes, line breaks, and values that start with `=`, `+`, `-` or `@`, which a spreadsheet would run as a formula.
- By hand, before it is called done: 5 papers with a live model, all cells compared with the paper.

## 7. Limits
A quote that exists can still be the wrong evidence for the value. The link makes checking quick; it does not replace it. Results that are only in a figure
are not found, and results in tables are as good as the table the parser made.

## 8. Decisions for the owner
1. Are these six columns the right start? *Proposed: yes; hiding and adding is possible.*
2. The test by hand needs about 5 live calls with whole papers. *Asked for when C2 is ready.*

## 9. Choices not taken
- All papers in one request: does not fit for long papers, mixes facts up, and is paid again at each change.
- Filling cells by search, one question for each cell: 30 calls for 5 papers and 6 columns instead of 5.
- Using the spec of [D09](d09-paper-to-model.md): it describes how to build one model, and exists only for papers that have one.

## 10. As built
- `core/synthesis`: `cards.py` (prompt and check), `service.py`, `store.py`, `export.py`. The selection of paragraphs is `core/common/passages.py`, used by the lab too.
- `synthesis.db` keeps one line for each **cell** (`cells`), not for each card: a new column, a cell of the reader and a new reading change only their own line.
  What the reader writes while the paper is being read wins.
- A column the model leaves out of its answer stays unread. Only an empty list means "not stated".
- An address in "Code" must itself be in the paper, not only its quote: an address that is nearly right leads to somebody else.
- The app chooses among the reader's papers; the API also takes documents that are not papers (`doc_id`).
- Stopping finishes the paper that is being read, because it is paid for. If the service itself is gone, the app stops instead of failing for each paper.
- "Read again" is for one cell. A paper opened from the window gets into the table with "Refresh".
