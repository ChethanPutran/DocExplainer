# D01: Research journey, requirements

Purpose: list what the research journey feature must do (R1 to R15).

Status: agreed reading of the owner's notes; not built.

Source: `.idea/todo.md` (letters in brackets are its sections). Goal: open a paper, see what it builds on, queue papers in a
workable order, track progress per topic, and be told what to read next. An addition to the viewer, not a redesign.

| ID | Capability |
|---|---|
| R1 | [A] Find a paper's prerequisite papers: title, link, why, what it teaches, Required/Recommended/Optional, confidence, evidence |
| R2 | [A] Quiet recommendation while reading: view, read in sequence, add all/some to queue, mark as read, carry on |
| R3 | [B] Paper dependency graph: many-to-many, three strengths, validation, cycle detection, topological order |
| R4 | [B] Readiness (READY, BLOCKED, IN_PROGRESS, COMPLETED); only Required blocks; prerequisites can be waived |
| R5 | [B] Manual editing of dependencies; AI suggestions can be corrected |
| R6 | [B, UI4] Interactive visual graph |
| R7 | [C] Collections: description, objective, papers, sequence, progress, times, target date; a paper is unique across them |
| R8 | [D] Queue: priority, 9 statuses, durations, deadline, readiness, filters, drag ordering that does not alter dependencies |
| R9 | [D] Reading sessions: start, pause, resume, actual time |
| R10 | [E] Completing a paper: record, recompute, find unlocked papers, recommend the next ones with reasons |
| R11 | [F] Collection and overall analytics, weekly activity, projected completion, no double counting |
| R12 | [G] Time estimates by length, difficulty, depth (Quick/Normal/Deep) and own reading speed |
| R13 | [H] Concept prerequisites kept separate from papers; mark as known; suggest where to learn them |
| R14 | [4] AI roadmap suggestion for a collection |
| R15 | [4] Consistent updates, backward compatibility, tests, documentation |

Non-goals (from the notes): redesigning the app or viewer, a separate todo app, a graph database, duplicate AI or document processing.

## Places where the notes disagree or leave a choice (reading taken)
1. D says unlocked papers are added to the queue automatically; E says ask. **Ask by default**, with a setting to add automatically.
2. "Blocked" could mean the paper cannot be opened. **It is advice**: a blocked paper sorts lower and is labelled, but always opens.
3. "Completed" is not defined for the 9 statuses. **READ, UNDERSTOOD and REPRODUCED complete a paper.** SKIMMED and SKIPPED do not
   unlock dependents; the reader can waive a prerequisite instead.
4. Next-paper recommendations are listed under AI. **Ranking is computed**, so it is instant, free and repeatable; the reasons reuse
   the AI's explanation stored with each dependency. AI is used for prerequisites and the roadmap.
