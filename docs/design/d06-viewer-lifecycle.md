# D06: Viewer lifecycle and memory

Purpose: keep the app's memory bounded however many documents are open, without the reader losing their place.

Status: asked for by the owner and built 2026-12-26.

## 1. What was wrong (measured, five documents, 100-page PDFs)
| | Five open | All closed |
|---|---|---|
| PDF, app without documents 115 MB | 1840 MB | 1538 MB |

- A PDF drew every page when it was opened and kept all the pictures: about 3.5 MB a page at 100 %, four times that on a HiDPI screen.
- All tabs were complete viewers, also those reopened at start-up and never looked at.
- After closing, the freed pictures stayed with the process: the C library does not give such memory back by itself.
- A viewer closed while its document was processed was kept in memory by the callbacks until the job ended.

## 2. States of a tab
| State | What exists | When |
|---|---|---|
| Active | the viewer | the tab in front |
| Suspended | the viewer, its timers stopped, only the pages in sight drawn, a web page frozen | the most recently used others, up to `documents.live_viewers` with the active one |
| Evicted | `SleepingTab`: an empty widget and a `ViewerState` | all others, and tabs reopened at start-up |

`ViewerState` (well under 1 kB): path, document id, place, page, text position, zoom, unlocked pages, web address, processing state and note. Highlights
are not in it: they are saved in their file at each change.

## 3. Parts
- `gui/managers/viewer_lifecycle.py`: `ViewerLifecycle` owns the order of use (LRU), suspends, evicts and wakes. `TabHandle` is what callbacks
  keep instead of a viewer: `handle.widget` is whatever the tab shows now, or None when it was closed.
- `widgets/viewers/sleeping_tab.py`: `SleepingTab`, a `BaseDocumentViewer` without a document, so that code which only asks a tab for its id,
  path or place needs no special case.
- `BaseDocumentViewer`: `state()`, `restore(state)`, `suspend()`, `resume()`, `busy`, `clear()`. Each viewer adds what only it has.
- Closing and evicting use the same `dispose`: stop timers, close the file, drop pictures and caches, delete the widget, and hand the freed
  memory back (`malloc_trim`, Linux only).

## 4. Rules
- The tab in front is never evicted. Neither is a `busy` one: a web page whose new address is not saved yet.
- Eviction happens shortly after a tab change, not during it. Waking happens during it: the reader sees the document, not an empty tab.
- If waking fails (the file is gone), the tab stays asleep and says why; choosing it again tries again.
- Processing by the service does not depend on the viewer. Its result reaches a sleeping tab too.

## 5. Inside a PDF
Every page has a frame of its real size, so scrolling, places and links work without pictures. Pages in sight are drawn first, then one page
before and after. Pages out of sight are kept while they fit in `documents.page_memory_mb`, the least recently seen go first. Text, search and
highlights use the PDF itself.

## 6. Settings
`documents.live_viewers: 3` (Settings > General, "Documents kept in memory"), `documents.page_memory_mb: 64` for each viewer.

## 7. Not kept
The selection, find marks, a web page's typed text and its Back history. Keeping them would need the page itself.

## 8. Choices not taken
- Only a memory limit instead of a number: the memory of one viewer cannot be measured reliably (web pages run in other processes).
- A permanent host widget in each tab: cleaner, but every use of `tabs.widget(i)` would change.

## 9. Testing
Order of use, eviction, restoring for each kind of viewer, busy tabs, failures, callbacks to a sleeping tab, destroyed widgets, and that a long PDF
draws a bounded number of pages. The measuring script's results are in section 10.

## 10. Results (same script, five documents, three viewers in memory)
| MB | Before, open | Before, closed | Now, open | Now, closed |
|---|---|---|---|---|
| PDF, 100 pages each | 1840 | 1538 | 161 to 209 | 140 to 174 |
| Web page, with the browser engine's processes | 497 | 261 | 513 to 590 | 355 to 364 |

The web page figures are not comparable one to one: the app itself started 40 MB larger in the second run, and the engine keeps about 150 MB once it
was used. What is new there is the limit: more tabs do not add more pages. Opening a 100-page PDF takes 0.07 s instead of 0.74 s. In 45 opens and
closes the memory after closing stayed the same for PDF, text and HTML, and grew by about 0.7 MB for each web page (inside the engine).
