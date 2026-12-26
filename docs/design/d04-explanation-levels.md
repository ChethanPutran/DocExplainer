# D04: Explanation levels, the reader's background, and feedback

Purpose: how the reader chooses the level of the answers, and what feedback on an answer does.
Status: built 2026-12-27.

## Problem
- The server took a level with each question, but the app never sent one: the reader could not choose it (ISS-0025).
- A chosen level only changed the style. The terms were still picked from the guess about the reader, so "expert" could be told that the
  reader does not know the basics (ISS-0026).
- "Too hard / Just right / Too easy" was greyed out unless the answer was linked to a concept of the knowledge graph, and had no visible
  effect (ISS-0027).

## Design
**Level** (chat tab): `auto` (match what I know, as before), or one of

| Level | The reader | The answer |
|---|---|---|
| beginner | new to the topic | everyday words, an analogy, every term defined |
| intermediate | knows the basics | clear and direct, new terms defined |
| advanced | studies or works in the field | technical terms, reasoning instead of basics |
| expert | does research in it | terse, subtleties and edge cases |

- Kept for each document (`recent.json`, `levels`), because what you know depends on the topic. New documents start with `explanation.level`.
- For a chosen level, concepts we have no evidence about count as known as they usually are at that level (`LEVEL_PRIORS`). Real evidence
  (quiz answers) still wins.

**Background**: free text about the reader (at most 500 characters, `explanation.background`), sent with each question to the tutor's
model as `ChatBody.background`. Not stored by the server.

**Feedback** works for every answer, and has two uses that are kept apart:
1. *How to explain next time.* "Too hard" chooses the level below the one the answer was given at, "Too easy" the one above; the choice is
   shown at once and can be changed back. "Explain again" asks for the same thing at the new level; at either end it still asks for a
   simpler or deeper answer.
2. *What the reader knows.* An answer can be too hard because of its wording, so the click alone is only weak evidence about the concepts of
   the answer, as before. "Check what I know" starts a short quiz, whose graded answers are strong evidence. Offered when the answer was
   about concepts of the knowledge graph (a quiz needs them).

The level of an answer is stored with it, so feedback also works on a conversation opened later.

## Alternatives not chosen
- Levels with names of the reader's own: the background text says the same with less to set up.
- Feedback only moving the hidden estimate: too weak to notice, and nothing to undo.
