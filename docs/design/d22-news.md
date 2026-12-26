# D22: What happened in my field (the bell)

Purpose: once or twice a week, a page that can be read in two minutes: how much each area grew, which paper was discussed most, and what of it matters to the reader.

Status: asked for by the owner 2026-12-27, who left the decisions to the proposals below. Built (W1, W2) and tried in the app off screen on 2026-12-27 with the
real issue of 14 to 20 December 2026: its counts and votes were the same as those of arXiv and Hugging Face asked by hand.

## 1. The problem is too much input
A feed would add to it. So an issue has an end: **at most five papers**, one short summary, one line for each area. Weeks that were missed are not made up for: only the
last complete period gets an issue. There is no sound, no window that opens by itself and nothing is added to the reader's list without a click.

## 2. An issue
| Part | From | Model? |
|---|---|---|
| **Growth**: new papers of each area, and how that compares with the four weeks before | Counts of arXiv | no |
| **Most discussed**: the paper with the most votes and comments | Hugging Face Daily Papers | no |
| **Close to your papers**: up to four more, with the paper of the reader they are close to | The same list, compared on this computer with the embedding model | no |
| **Summary**: three or four sentences on what moved, and one sentence for each chosen paper | Titles and abstracts of the period's most discussed papers | one request |
| **Your week**: minutes read, papers finished and placed, and the next paper of the queue | `research.db` | no |

Votes measure attention, not quality; the page says so once. A count says how much was written under some words, not how much was found out.

**Period:** a week (Monday to Sunday), or two parts of it (Monday to Wednesday, Thursday to Sunday). What comes in on a weekend is listed by arXiv in the night to Tuesday, so an issue is due two days
after its last day. Days that were in an issue do not come again, also when the setting changes or the issue was deleted.
Growth compares with the same days of the four weeks before, because few papers come in on a weekend. It is called "more" or "fewer" only when the difference is larger
than chance would make (twice the spread of such a count); otherwise it is "about as many as usual".

**Numbers are worked out in code.** A number in the summary that is not in what the model was given takes the sentence out.
A paper the model names must be one it was given.

## 3. Who asks whom
The app asks the two public services, as it does for suggested papers (D03, section 10); the service stays without outside calls except to the model.

1. At start, and every few hours while it runs, the app asks the service whether an issue is due (`GET /news`).
2. If so, a worker thread gets the lists: one request for each day from Hugging Face, two for each area from arXiv (computer science,
   machine learning and signal processing only), three seconds apart as arXiv asks. This takes about a minute and a half.
3. `POST /news` with what was found. The service chooses, asks the model, stores the issue.
4. The bell shows how many issues are unread.

**What leaves the computer:** dates to Hugging Face; the search words of the areas and dates to arXiv; public titles and abstracts to the model provider.
The reader's papers, notes and questions do not. Search words the reader writes for an area are sent to arXiv, and the field says so.

If a service does not answer, the issue is made without that part and says which one is missing. If both fail, there is no issue and the app tries again later. If the model
fails, the rest is shown with "Write the summary".

## 4. Areas get search words
The areas of [D21](d21-place-papers.md) get one more field, `search`: words for the arXiv search, such as `"state space model" OR "attention mechanism"`. An area without them has no line for
growth. Words can overlap, so the lines are not added up.

## 5. Storage and API
`core/news`, file `news.db`: `issues` (user, id, start, end, content, read, created). Counts and chosen papers are kept, not the whole list.

| Operation | Does |
|---|---|
| `GET /news?every=week\|half&time_zone=` | Issues, newest first, how many are unread, and what is `due` (dates and searches) or nothing |
| `POST /news` | Makes the issue of a period from what the app found. The same period again gives the issue that is there |
| `POST /news/{id}/summary` | Writes a missing summary |
| `PATCH /news/{id}` (`read`), `DELETE /news/{id}` | |

Usage: activity `news`. Settings of the app: `news.every: week | half | off` (default `week`), in Settings > General.

## 6. App
- Toolbar: a bell with the number of unread issues. Reading an issue clears it.
- The window has the issues on the left and one issue on the right: summary, most discussed, close, growth, the reader's days. "Abstract" shows the authors' own words
  beside the sentence of the model. Each paper has "Open", "Add to my papers" and its page on arXiv.
- "Make the new issue" makes the one that is due: after a failure, or when the setting is `off`.

## 7. Tests
- Periods: a week, both halves, the change of year, the day of waiting, time zones. An old missed period is not due.
- Growth with no papers before, with a part that failed; days of different number.
- A paper that is in the reader's list already is not offered as new, but may be the most discussed one.
- Invented papers and numbers do not get into the summary. The reader's titles are not in the request to the model.
- The same period posted twice: one issue, one request. Another user's issue: "not found".
- App: nothing is asked when the setting is `off`; an outside failure is no dialog; the number goes away after reading.
- By hand: one real issue, its counts compared with arXiv's website and its papers with those of Hugging Face.

## 8. Choices not taken
- A notification of the desktop: interrupts, which is what the reader wants less of.
- One issue a day: seven times the input for the same decisions.
- Citations or conferences as the measure: they come months later.
- Letting the model choose the papers: it cannot say how much a paper was discussed, and the choice could not be checked.
