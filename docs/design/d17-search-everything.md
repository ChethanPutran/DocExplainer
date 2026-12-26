# D17: Search everything

Purpose: one box that finds words in documents, notes, highlights and old conversations, and goes to the place.

Status: built 2026-12-26 on `feat/search` (S1, S2), with the proposals of section 8. Not yet tried in the running app. Different from the plan:
- Titles are looked up as they are at the moment of the search, not kept in the index: they are few and they change.
- One letter alone does not match as a beginning (it begins almost everything, and took 260 ms).
- "Ask my library" comes with [D11](d11-ask-across-documents.md).
- The request has one more field, `interactive`: the documents read page by page, because only the app knows the reading mode.

## 1. What exists, what is missing
| What | Where it is | Searchable today |
|---|---|---|
| Text of documents | Server, `content/<doc>.json` (6.5 MB for 9 documents) | Ctrl+F in the open one; by meaning only as part of a question |
| Notes and messages | Server, `chat.db` | No |
| Titles, authors | Server, registry and `research.db` | Filter in their own windows |
| Highlights | Only the computer with the app, `~/.doc_explainer/highlights/<hash>.json`, with their text | No |

## 2. Main decision: words, not meaning, and no model
The reader remembers a word or a name and wants the place. SQLite's full-text search (FTS5) is part of the SQLite in use (3.45), needs no new
dependency, answers while typing and costs nothing. Questions by meaning are what [D11](d11-ask-across-documents.md) is for; when nothing is found, the box
offers "Ask my library" with the same words.

## 3. The index (`core/search`, file `search.db`)
- One FTS5 table with the text and `user_id`, `doc_id`, `kind`, `ref`, `page`, `section`, `at`. Kinds: `title`, `text`, `note`, `question`, `answer`.
- Documents are cut into paragraphs, tables and captions, not into the chunks of the vector index: a hit should be one paragraph.
- Tokenizer `unicode61` without accents: "Schrodinger" finds "Schrödinger". The last word matches by its beginning. `"exact words"` works; anything else the
  reader types is escaped, so that a hyphen or a bracket is never read as an operator.
- **Written** when a document has been stored, and when a note or message is added, changed or deleted. The text of a document is stored whole at once, so
  pages not processed yet are found too.
- **Deleted** with the document, the session or the note, in the same operation. This index is a second copy of the reader's text: a forgotten row would be a
  leak.
- **First start:** existing documents and conversations are added in the background. The index holds nothing that is not elsewhere, so a damaged
  one is deleted and made again.

`core/search` knows only rows. `orchestrator` feeds it from the content store and the chat service, because core packages may not import each other.

## 4. Highlights stay on the reader's computer
With [D20](d20-notes-on-the-page.md) this includes the notes written on the page. The app searches them itself, on a worker thread, and shows them as a group of their own. They are not sent to the server. A highlight file does not name
its document, only the hash of its content; the app works out the hashes of the files it knows (`recent.json`) and keeps them with date and size. A
file that has been moved away is shown as "document not found on this computer", with the text of the highlight.

## 5. Results
- **Groups, not one mixed list:** Documents, In the text, Notes, Highlights, Conversations. A rank from SQLite and one from the app cannot be compared. Five in each
  group, with "Show all".
- Within a group: `bm25`, with titles above text. At most 3 hits of one document before the others have had a turn.
- Each hit: a piece of the sentence with the words marked, document, page, date for conversations.
- Filters: kind, collection, this document only.

**Hits after the reader's position** are shown: whoever searches wants to find. In the interactive reading mode, a hit on a locked page says "on a page you
have not unlocked" and shows neither text nor link.

## 6. API and app
- `GET /v1/search?q=&kinds=&doc_id=&collection_id=&limit=` returns groups with hits; the same in JSON-RPC and both SDK clients. An empty `q` is refused.
  The words searched for are never logged: `http_logs.log` has no queries already.
- Ctrl+K and a toolbar button open the box over the window. Results come 200 ms after the last key; an older answer never replaces a newer one. Arrow
  keys and Enter; Esc closes.
- A click opens the document if needed and calls `show_passage`. A message opens its conversation at that message; a note opens its session.
- With the service down, highlights are still searched, and the box says why the rest is missing.

## 7. Tests
- Accents, beginnings of words, quotes, and input such as `"`, `*`, `a-b`, `NEAR(`: never an error.
- Two users with the same word: each finds only their own. Deleted document, session and note: no row is left in `search.db`.
- A document stored before this feature is found after the first start. A damaged file is made again.
- Locked page: its text is not in the response. A slow old answer does not replace a new one.
- Time with 200 documents made in the test: below 100 ms.

## 8. Decisions for the owner
1. Ctrl+K for the box? It is free. *Proposed: yes.*
2. The index is another copy of the text on this computer, as readable as `content/`. *Proposed: accept.*

## 9. Choices not taken
- Searching by meaning in the same list: slower, and hits without the word look like mistakes. Can be added as a button.
- Sending highlights to the server: they would then have to be kept the same in two places. Worth a design of its own if the app is used on two computers.
- Whoosh, Tantivy and others: a dependency for what SQLite does.
