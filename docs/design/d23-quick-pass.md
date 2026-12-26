# D23: Quick pass

Purpose: decide in five to ten minutes whether a paper deserves more time.

Status: built 2026-12-27 and tried off screen in the real app with a copy of the owner's queue. What differs from the first proposal is in section 7.

## 1. What exists, what is missing
"Quick" only changes the estimated time. Most papers of a long queue should be looked at once and let go, but nothing helps with letting go.

## 2. One page for one paper
| Part | From |
|---|---|
| Abstract | The document |
| Main figure | The first figure with a caption, as a picture of its page region ([D14](d14-equations-and-figures.md)); left out if none is found |
| Problem, idea, results, limits | The card of the paper ([D15](d15-compare-papers.md)), with links to the page. One request if it was not read yet, none otherwise |
| Conclusion | The document |

Then one question: **what now?**

| Button | Does |
|---|---|
| Let it go | Status "skipped": out of the queue, kept in the list |
| Understand it | Depth "normal", in the queue |
| Study it deeply | Depth "deep", in the queue |
| Decide later | Nothing |

Each decision can be taken back ("Undo": status, depth and place in the queue), and the status can be changed at any time. A finished paper cannot be let go.

## 3. Way there
"Quick pass" in the Research window: for the selected paper, or through the queue one by one ("Next"), with the number that is left. The text parts are there at once; the card is
asked for only with "Read the main points (one request)". A paper that was never opened offers "Open the paper", and "Get abstracts from arXiv" when it has an arXiv id.

## 4. API
`GET /documents/{id}/glance` (REST, JSON-RPC, SDK): abstract, conclusion with its page, and the main figure (page, caption, PNG). No model. The rest exists already.

## 5. Tests
- Abstract and conclusion of papers with numbered headings, without a conclusion, without an abstract. "Conclusion and future work" counts; the reference list never gets in.
- No request without the button. Each button sets exactly the status, depth and queue of section 2; "Undo" restores all three.
- "Next" goes on from the paper decided on, also when that one left the queue.

## 6. Choices not taken
- A field for the reason: papers have no notes, and a field nobody reads later is work without use.
- A verdict of the model ("worth reading"): it does not know what the reader works on, and the choice is the part that teaches.
- Deciding for many papers at once from titles: fast, but that is guessing from titles.

## 7. What was learned by trying it
- Most papers of a real queue were never opened, so a pass had nothing to show for them. Their abstract can now come from arXiv: only after the reader pressed the button, for that
  pass, and with nothing but the arXiv id.
- The picture is part of the answer instead of its page and frame: the app may not have the file at hand.
- Of seven real papers all have an abstract and a figure, and six have a conclusion or a discussion (which counts when there is no conclusion). The seventh (S5) is
  read by the parser without its headings.
- The bar with "Undo" stood on the buttons of the next decision. It now stands above them.
