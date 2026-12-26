# D12: Knowledge that carries over between documents

Purpose: what the reader showed to know in one document counts in the next one, so that it is not explained from scratch again.

Status: built 2026-12-26, asked for by the owner; not tried in the running app yet. The proposals of section 9 were followed; the owner can still change them.

## 1. What exists, what is missing
- Beliefs are kept for (user, document, concept). A concept without evidence starts from the document's prior, whatever was learned elsewhere.
- Concept ids (`c1`, `c2`, ...) are numbers inside one document. The same idea in two documents has two unrelated ids.
- `normalize_name` already makes "The Transformers" and "transformer" one name, inside a document.

Measured on 2026-12-26: 2 of 9 processed documents have a graph, with 34 concepts and **no name in common**. Two consequences:
- The benefit appears only once several documents of one field have graphs. This is an investment, not something the reader sees on the first day.
- The limits below cannot be tuned on real data yet. Task K1 makes a labelled set first; no number in section 3 is final before that.

## 2. The idea: a better starting point, not a second set of beliefs
Beliefs stay where the evidence is. Only the starting point changes, for a concept **without evidence of its own**:

```
start = prior + trust x (p_elsewhere - prior)
```
`p_elsewhere` is the belief about the same concept in another document, faded to today. `trust` says how sure we are that it is the same concept.

- With several other documents, the one with the most evidence counts. They are not added up: B may have started from A, and adding both would count
  one quiz answer twice.
- Only direct evidence is passed on, never a starting point that was itself carried over.
- It works in both directions: not knowing something also carries over.
- As soon as there is evidence in the document itself, it starts from there and goes its own way.

There is one place to change, `LearnerTracker.beliefs()`, in the branch for concepts without a stored belief. Policy, quiz and diagnostic read beliefs
through it and need no change. Nothing is stored, so nothing can go stale, and the audit trail stays as it is.

## 3. When are two concepts the same?
Joining two different ideas is worse than missing a pair: the reader would be told nothing about something they do not know.

| Match | Trust |
|---|---|
| Same normalised name, and definitions that agree | 0.8 |
| Same name, one or both without a definition | 0.5 |
| Name of one is an alias of the other, definitions agree | 0.6 |
| Same name, definitions that disagree ("kernel" in two fields) | not the same |
| Short forms of up to 4 letters ("RL", "SE") without agreeing definitions | not the same |
| Only similar in meaning | not the same |

- "Agree" = similarity of the two definitions with the local embedding model, of 0.40 or more (K1, below).
- Across documents, hyphens count as spaces: today "self-attention" and "self attention" are different names. The rule inside a document is not
  changed, because that would change graphs that exist.
- **Measured** (`scripts/measure_same_concepts.py`, `tests/data_same_concepts.tsv`: 50 pairs that are the same, 70 that are not, all with equal names;
  all-MiniLM-L6-v2): at 0.40, 80 % of the same pairs are found and 0 of 70 different ones joined; at 0.35, 90 % and 1 %; at 0.30, 94 % and 6 %. The pairs were
  written for this test, not taken from a library, and 0 of 70 does not prove that fewer than 1 in 50 are wrong. The trust values are judgement, not measured.
- **The reader has the last word.** "Not the same" on a carried concept is remembered for that pair.

## 4. Where it lives
- `core/learner/carry.py`: pure functions for `start` and for choosing the source.
- A new Protocol of the learner, `SameConcept.elsewhere(user_id, doc_id, concept_id) -> [(doc_id, concept_id, trust)]`. `orchestrator/same_concepts.py` supplies it
  from the knowledge store, **limited to documents of that user**: names of concepts in somebody else's documents must not show through.
- An index of normalised names for each user, in memory, made again when a graph changes. Definitions are compared only for pairs that share a name.
- `learner.db` gets the table `not_same` (user, two concepts by document and name). `Belief` gets `carried_from` (a document id, or empty).
- Setting `learner.carry_over: true` in `backend_config.yaml`. Off = exactly today's behaviour.

`TutorService._with_beliefs` uses the level the reader chose for concepts without evidence. A carried belief is evidence, so it wins over that level.

## 5. What the reader sees
- The tutor's prompt says at most twice: "The reader met *softmax* in *Attention Is All You Need*; you may refer to it." The answer can connect to it.
- Progress and "What you know" mark such a concept: "from *Title*", with "Not the same" and "I don't know this".
- After opening a document whose graph is ready: "You already know 9 of the 40 concepts in this document." No dialog.

## 6. Two defects that come first
- **ISS-0060:** when a graph is built again, `c17` can be another concept, and the old belief stays attached to the number. Inside one document this is
  a wrong level; with carrying over it would spread. Fix: before a graph is dropped, note id and name; afterwards move beliefs and events to the
  concept with the same name, and drop the rest.
- **ISS-0058:** deleting a document does not delete the reader's learner records and quiz questions. Then a deleted document would go on deciding
  what the reader knows.

## 7. API
`LearnerOut.concepts[]` and `GET .../context` get `carried_from` (`doc_id`, `title`). New: `POST /documents/{id}/concepts/{name}/not-same`
(`other_doc_id`) and `POST .../concepts/{name}/known` (`known`: true or false). `LearnerOut` says how many concepts there are (`total`) and how many of
them are known from other documents (`known_before`). Same in JSON-RPC and both SDK clients.

## 8. Tests
- Quiz answered in A, same concept in B: B starts higher, by the formula. Own evidence in B: A no longer matters.
- A to B to C: C gets A's evidence once.
- Same name with different definitions: nothing carried. "Not the same": nothing carried, also after a restart.
- Two users with the same file: nothing crosses.
- Graph of A built again with other numbers: beliefs follow the names. A deleted: B is back at its prior.
- Setting off: results equal to today's.

## 9. Decisions for the owner
1. When a document is deleted, does what was learned from it go too? *Proposed: yes; private by default, and "delete" should mean it. The other way is a
   box "Keep what I learned from it" in the question before deleting.*
2. Is it acceptable that the benefit depends on building graphs, which costs one model call for each section? *Proposed: yes; the graph is optional already.*

## 10. Choices not taken
- One belief for each concept for the whole library: needs certain matches, and a wrong one could not be undone.
- Asking the language model whether two concepts are the same: a call for each pair, and an answer that can change. Possible later for doubtful pairs.
- Joining the knowledge graphs: order of prerequisites is a fact about one document ([D03](d03-research-design.md), section 10).
