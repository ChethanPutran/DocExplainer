# D13: Daily review

Purpose: one short session a day with what the reader is about to forget, from all documents, and an export for Anki.

Status: built 2026-12-26, asked for by the owner; not tried in the running app, nor in Anki. The proposals of section 8 were followed; the owner can still change them.

## 1. What existed, what was missing
- `GET /documents/{id}/review` lists the concepts of one document with their `retention` and whether they are due. "Practise" in Progress starts a quiz.
- `QuizService` writes questions, keeps the answer on the server and records graded answers.
- Missing: a list over all documents, questions about exactly the concepts that are due, a session, an export.

**The present calculation of what is due needs replacing** (ISS-0059):
- Each piece of evidence doubles the time until review, also weak evidence. Asking "what is X?" twice makes X due *later*, although it shows that the
  reader does not know it.
- Forgetting is applied twice: `beliefs()` fades the value, then `retention()` halves it again over the same days.

## 2. When a concept is due
Only graded answers move the schedule. It is worked out from the `events` that are already stored, when it is read, so there is no new table, no
migration, and nothing that can go stale.

| Correct answers in a row | 0 | 1 | 2 | 3 | 4 | 5 or more |
|---|---|---|---|---|---|---|
| Next review after (days) | 1 | 3 | 7 | 16 | 35 | 60 |

- A wrong answer goes back to 0. Several correct answers on one day count as one: repeating it at once says little about memory.
- An answer counts for the concepts it was about, not for those it only spread to in the graph.
- A concept with other evidence but no graded answer is due one day after it was first met. Concepts that were only read past are not in the review:
  that would be hundreds.
- A reader who never marked a section as read is taken to be at the end of the section that introduces the concept.
- `retention = 0.6 ^ (days since / interval)`: exactly 0.6 on the day it is due. The field and its limit keep their meaning for the app, the SDK and
  the MCP server.

The function is pure (`core/learner/schedule.py`) and used by the review of one document too, so both always agree. The day changes at midnight in
`time_zone`, like reading weeks.

## 3. The session
1. Collect what is due in all documents of the reader that have a graph.
2. The same concept in several documents ([D12](d12-carried-knowledge.md)) is asked once, from the document with the most evidence. Without D12 each
   document counts for itself.
3. Order: longest overdue compared with its interval first; then mixed, so that two concepts of one document do not follow each other if possible.
4. At most `review.daily_limit` (15). The rest waits; the reader sees "15 of 42 due". No growing debt, no streak to lose.
5. Questions are written five at a time, in **one call for five, also when they come from different documents**. The next five are asked for while the
   reader answers, so 15 questions are 3 calls. Stopping early saves the rest.

Rules that stay: a question uses only passages up to the reader's position in that document; the answer stays on the server until the reader answers;
each question counts once. `quiz_prompt` tells concepts apart by `c3`, which is not unique over documents, so the request uses its own numbers and maps
them back.

Questions the reader did not get to are kept and used next time.

A question that was answered wrongly is shown again at the next review as it is. It costs nothing, and it is the one that needs repeating.

After an answer: right or wrong, the explanation, and "Show me where", which opens the passage. With D12, the result is also recorded for the
same concept in the other documents where it already has evidence, marked `linked`, so that it is not due there tomorrow.

## 4. API
| Operation | Returns |
|---|---|
| `GET /v1/review?time_zone=` | `due`, `today` (after the limit), items with document, concept, `due_at`, `retention` |
| `POST /v1/review/questions` (`count`, at most 5; `have`: ids the reader still has to answer; `anyway`: also when nothing is due) | The next questions, each with its `doc_id`, title and page |
| `POST /documents/{id}/quiz/{question_id}/answer` | As before, and the `page` and `passage` the question comes from |
| `GET /v1/review/export?format=anki&doc_id=` | A text file, see section 6 |

Same in JSON-RPC and both SDK clients. `GET /documents/{id}/review` keeps its shape and gets `due_at`. Usage: activity `quiz`, charged for each request
to the document with most of its questions.

## 5. App
- Toolbar button "Review" with the number for today, also on the icon, since a narrow window has no room for names. The number is the only reminder: no dialog, no notification.
- One window: one question at a time, keys 1 to 4 and Enter, a bar, "Stop". At the end: how many were right, and when the next are due.
- Nothing due: the date of the next one, and "Practise anyway" for the weakest concepts.
- A document that has been deleted or whose graph is gone has no items.

## 6. Anki
A text file with tabs, which Anki imports by itself: front = the concept, back = its definition with title and page, a tag for each document, and a fixed
id for each card so that a second import updates instead of doubling. No model call, no new dependency.
- Concepts without a definition in the text are left out, and the number is shown.
- Anki keeps its own schedule; results do not come back.
- The file contains text of the reader's documents. The save dialog says so.

## 7. Tests
- The table: right, right, wrong; three right on one day; an answer that only reached the concept through the graph.
- Asking "what is X?" does not move X's date (fails today).
- Review of one document and of all agree about the same concept.
- Fifteen due from three documents: three calls, right documents, no two in a row where avoidable. A mapped-back id never lands in another document.
- Nothing later than the position in any prompt. Two users: separate lists.
- Export: tabs, quotes and line breaks inside a definition; ids the same on a second export.

## 8. Decisions for the owner
1. 15 questions a day as a start? *Proposed: yes; it is a setting.*
2. Changing the schedule makes some concepts due earlier or later than the app says today. *Proposed: accept; today's dates are wrong.*

## 9. Choices not taken
- FSRS or SM-2: better with thousands of answers. There are 13 so far, and a table can be explained in one sentence. The function can be replaced alone.
- Free-text answers graded by the model: more to learn from, but a call for each answer. Fits "Explain it back", which is not planned yet.
- `.apkg` files: need `genanki`, for no gain over the text file.
