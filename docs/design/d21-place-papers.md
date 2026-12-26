# D21: Place a paper, and the map of what changed

Purpose: know within minutes where a new paper belongs, what in it is new and which earlier paper it changes; see all placed papers on one map.

Status: approved by the owner 2026-12-27 with the proposals of section 9. Built: J1 and J2 (service, API, SDK), tried with seven real papers. J3 and J4 (app), tried in the app off screen on 2026-12-27: five of these papers went from a
guess to the map, with one request each.

## 1. What exists, what is missing
| Today | Limit |
|---|---|
| Collections and suggested groups ([D03](d03-research-design.md)) | Say which papers go together, not what kind of work each one is |
| Prerequisite links | Say what to read first, not what a paper changed |
| Cards ([D15](d15-compare-papers.md)): problem, method, data, results, limitations, code | Repeat what the authors say; nothing about what is new compared with earlier work |
| `GET /research/graph` | No screen shows it (T11) |

**The main decision: the reader thinks first.** The aim is a picture in the reader's head, not a full database. So the reader writes a guess, and only
then sees what was found in the paper. "Skip, show me" is always there.

## 2. What a placement holds
| Field | Reader's guess | Found in the paper |
|---|---|---|
| Areas | One to three, the first is the main one | The same, from the reader's own list only |
| Kind of contribution | One | One, with a reason. A judgement, so shown as "suggested", never as stated |
| What is new | One or two sentences | The idea without the names the paper invented, with a quote |
| Key equation | - | LaTeX, what it does in one sentence, and the quoted sentence that introduces it |
| What it changes | Earlier papers from the reader's list, and how | Up to five earlier works: title, relation, what changed, quote |

Problem, results and limitations are not asked for again: if the paper has a card, they are shown from it.

**Areas** (editable; each has a name and the question it asks):

| Area | Question |
|---|---|
| Architectures | How is information represented and computed? |
| Learning and training | How do models acquire knowledge and skills? |
| Post-training and reasoning | How do pretrained models become useful, aligned and able to reason? |
| Generative modelling | How is new data generated? |
| Multimodal AI | How are vision, language, sound and video understood together? |
| Physical AI | How do models perceive, predict and act in the physical world? |
| Inference and systems | How do models become fast and cheap to run? |
| Evaluation and reliability | How do we know that a model works? |

**Kinds of contribution:** new architecture, change to an existing architecture, training objective, optimisation method, combination of known techniques,
engineering improvement, benchmark or evaluation method, theory or analysis, survey.

**Relations to an earlier work:** `improves` (same idea, a weakness removed), `replaces` (another idea for the same task), `combines`, `applies` (known method, new
task), `analyses`. Each has "what changed" in at most 120 characters, such as "linear instead of quadratic in length".

### Changed is not the same as "read first"
Mamba answers the weaknesses of Transformers, but S4 is what one should read before it. Relations therefore have their own table. They never block a paper, never change
the reading order, and are never made from prerequisite links or turned into them.

## 3. Steps for the reader
1. "Place this paper" in the Research window, for the selected paper and in its right-click menu. A document that is not in the list of papers is added there first, as today.
2. The form shows title and abstract, and asks for the guess. Every field may stay empty.
3. "Compare with the paper" keeps the guess and starts **one model request**; "Skip, show me" starts the same request without a guess.
   Nothing is requested before that, and the button says that it is one request.
4. Both stand side by side, field by field: "Keep mine", "Take this", or edit. Differences are named, not graded: no score, no right or wrong. Quotes lead to their page.
5. Earlier works are ticked one by one. One that is in the reader's list is linked; another is offered as "Add to my papers and link", unticked.
6. "Save" makes the placement. Later the form opens with the saved one; the guess can still be read, but not changed.

A paper that was never opened can be placed by the reader alone. Comparing needs its text: "Open the paper to compare".

## 4. The request (`core/research/placing.py`)
- One paper, one request. The text comes from `PaperTextAdapter`, shortened by `common/passages.py` with abstract, introduction, related work, method and conclusion first.
- **The guess is not sent.** A model that sees it tends to agree with it. The titles in the reader's list are not sent either; matching happens here.
- Checks in code:

| Part | Check | If it fails |
|---|---|---|
| Areas, kind, relation | In the list that was given | Dropped |
| Quotes | `common/quotes.py`, as in cards | `unconfirmed`, no link |
| Earlier work that is a benchmark or dataset (by its title) | Only if this paper is one too, a survey or an analysis | Dropped: it was used, not changed |
| Title of an earlier work | Occurs in the paper's reference list (letters and digits only) | Dropped: it may be invented |
| What is new | Does not contain a name the model listed as invented by the paper | Shown with the note "uses the paper's own name" |
| Equation | Its sentence is found | Shown as "compare with the page"; the LaTeX itself cannot be checked |

- The reference list is sent as plain text after the paper, up to its own limit. The model copies a title from it, so the parser for references (T4) is not needed.
  Without a reference list, earlier works are left out and the form says why.
- Matching to the reader's papers: title, by the rules of `title_key`. No outside service is asked.
- An empty or unusable answer is an error with "Try again". The guess is already saved by then.

## 5. Storage (`research.db`, new tables only; nothing is migrated)
- `areas`: user, id, name, question, search words (for [D22](d22-news.md)), position. Defaults are in `backend_config.yaml` (`research.areas`); rows exist only after the reader changes something.
- `placements`: user, paper, `guess`, `found` (with version of the prompt, model, time), `final`. Three separate parts, so a new reading never touches the guess or
  what was saved.
- `relations`: user, paper, earlier paper, relation, what changed, quote, page, source (`user` or `ai`). Only what the reader ticked or wrote gets here.

| What happens | Effect |
|---|---|
| Document deleted | `found` and all quotes are deleted; the guess, the saved placement and the relations stay with the paper |
| Paper deleted | Its placement and relations are deleted, in both directions |
| Area deleted | Asks first and names how many papers use it; they move to another area or stay without one |

A paper cannot change itself. Circles are allowed: papers of the same year do refer to each other, and nothing is computed from an order.

## 6. API (REST, JSON-RPC, both SDK clients)
| Operation | Does |
|---|---|
| `GET, PUT /research/areas` | The list; an empty list is refused |
| `GET /research/papers/{id}/placement` | State `none`, `guessed`, `found` or `placed`, and the parts there are |
| `POST /research/papers/{id}/placement/compare` (`guess` or `skip: true`, `again`) | Saves the guess, then reads. Neither of the two: refused. Found already: no request unless `again` |
| `PUT /research/papers/{id}/placement` | What the reader saves, with the relations, in one transaction |
| `GET /research/graph` | Gets `relations` as well, and `area` and `kind` for each paper; existing fields stay as they are |

Usage: activity `placement`, charged to the document.

## 7. The map (tab "Map" in the Research window; this is also T11)
One tab with a switch between two views of the same papers. A filter for one collection works in both.

| | What changed | Read first |
|---|---|---|
| Lines | Relations, pointing from the earlier to the later paper | Prerequisites |
| From left to right | Year | Depth: what comes first stands left |
| Rows | Main area; papers not placed yet are in a last row with their number | None |
| Text on a line | What changed | Strength |
| Editing | Add, change, remove a relation | Add, change, remove a link; a circle is refused and explained |

- Status and readiness are written on each paper, not shown by colour alone.
- With many lines, only those of the selected paper have their text. Papers without a year have a column of their own.
- A click shows the placement beside the map; a double click opens the paper.
- The map holds only papers from the reader's list. The model never adds a paper, and never draws the field from what it knows.
- An empty map says what to do: "Place your first paper".

## 8. Tests
- Neither guess nor skip: refused, no model call. The guess is not in the request (looked for in what the scripted model received).
- An invented earlier work is dropped; an invented quote has no link; an area that is not in the list is dropped.
- "Read again" changes neither the guess nor the saved placement. A failed request keeps the guess.
- A relation does not change readiness, reading order or the queue. A prerequisite circle is still refused.
- Deleting a document, a paper or an area does what section 5 says. Another user's paper: "not found".
- Map: papers without a year, without an area, with two relations between the same rows; 200 papers stay usable.
- By hand, with the owner's permission: five real papers with a live model, each field compared with the paper.

**Before the code of J2:** try the comparison of D15 on the same five papers (C3). It uses the same way of reading and checking, and has not met a live model yet.

## 9. Decisions of the owner (2026-12-27)
1. "Theory or analysis" and "survey" are added to the kinds of contribution, because such papers fit nowhere else. *Yes.*
2. Up to three areas for a paper, one of them the main area, which gives its row on the map. *Yes.*
3. The live test costs about ten requests with whole papers: five for C3 and five here. *Allowed, within 300 calls for the whole session; C3 goes first.*

**Result of the live test (2026-12-27):** HiPPO, LSSL, S4, S4D, S5, Mamba and Mamba-2, 14 requests in three rounds, 5 to 23 seconds each. The chain
HiPPO → LSSL → S4 → S4D and S5 → Mamba → Mamba-2 came out by itself, each step linked to the reader's paper; nearly all quotes were found. "What is new" was written for specialists at
first; a sentence of another paper as an example of the style helped. The kind is the weakest part: the model likes "new architecture". That is what the reader's own judgement is for.

## 10. Choices not taken
- New columns of the card instead of a placement: a card has one text for each cell and no guess, areas or links. Placing also needs the reference list.
- Placing each paper by itself when it is opened: costs a request for papers that are only glanced at, and takes the thinking away from the reader.
- Prerequisite links with a "changed" type: they decide what is blocked and may not form a circle; relations do neither.
- Earlier works from Semantic Scholar or OpenAlex: they know that a paper is cited, not what was changed. The suggest buttons (T17) stay for that.
- Grading the guess, or counting it as evidence in the learner model: many kinds are a matter of opinion.

## 11. Later, each with its own design
- **Quick pass:** [D23](d23-quick-pass.md).
- **Weekly page and new papers:** [D22](d22-news.md).
- Time for each area against a target.
