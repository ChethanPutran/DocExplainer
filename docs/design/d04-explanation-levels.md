# D04: Explanation levels, the reader's background, feedback, and language

Purpose: how the reader chooses the level of the answers, and what feedback on an answer does.
Status: built 2026-12-27. The section "Language of the answers" was proposed on 2026-12-26 and is not built.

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

The buttons stand in the newest answer, directly under its text.
The level of an answer is stored with it, so feedback also works on a conversation opened later.

## Alternatives not chosen
- Levels with names of the reader's own: the background text says the same with less to set up.
- Feedback only moving the hidden estimate: too weak to notice, and nothing to undo.

## Language of the answers (proposed 2026-12-26, built 2026-12-27)
Purpose: read in one language and get the explanations in another. The document is not translated.

### Setting
`explanation.language: document` in `ui_config.yaml`, a box in Settings > General, and the same box in the chat. `document` is today's behaviour: nothing is added to the
prompt. Otherwise it is the name of a language from a list, or typed. It is one setting for the whole app, unlike the level: the language a person
thinks in does not depend on the topic. It is sent with each request as `language` (at most 40 letters, spaces and hyphens; anything else is refused, because it goes into the prompt).

### What it changes
| Part | Change |
|---|---|
| Explain, ask, summarise | "Write the whole reply in X. Give a technical term in X with the word of the document in brackets the first time." |
| Follow-up questions | In X. The line `===FOLLOW-UPS===` and the markers `[[P3]]` stay as they are, and the prompt says so |
| Quiz, diagnostic, session summary | In X. The language is stored with a question, and its explanation is in the same one |
| Quotes, names of concepts, citations | Stay in the language of the document: they must be found there |
| Knowledge graph | Unchanged: it describes the document |
| Buttons and menus of the app | Unchanged; translating the app is another task |

### Two parts that would break unnoticed
Measured on 2026-12-26 with the embedding model in use (`all-MiniLM-L6-v2`): 10 sentences, each to be matched with its English original.

| Sentences in | Right |
|---|---|
| English, in other words | 10 of 10 |
| German | 6 of 10 |
| Hindi | 2 of 10 |

A small test, but clear enough: **search and the choice of the cited sentence do not work across languages.**

1. **Finding passages for a question in another language.** If less than half of the longer words of a question occur in the document, the question is first
   translated into the language of the document by one short model call, and the search uses the translation. The names of concepts are looked for in it too. The model is
   asked for JSON with only the search text. If this call fails, the original question is searched, and the answer comes all the same.
2. **The sentence of a citation.** If the answer is not in the language of the document, no sentence is chosen: the link marks the paragraph only. A wrong sentence, marked strongly, would
   be worse than none. `Sources.cite` can do this already (`sentence` empty).

The kind of a question ("what is", "why") is recognised by English words in `classify_question`. For a translated question the translation is used; otherwise
nothing is recorded, as today for unclear questions.

### Voice
- **Reading aloud:** a Piper voice speaks one language. `voice.piper_voices` maps a language to a voice; now only an English one is installed. Without a voice for the language,
  the speaker is off for that answer, and the app says which file is missing. It never reads Hindi with an English voice.
- `speech_text.py` says "percent", "equals", "for example" in English. For other languages these replacements are left out until there is a table for them.
- **Speaking a question:** Whisper recognises the language by itself. To be tried with a real microphone; the small model is weaker outside English.

### Tests
- `document`: every prompt is the same, letter for letter, as today.
- With a language: the instruction is in the prompt of each kind of request; the follow-ups are split off and the markers found in a reply in Hindi and in one in Arabic.
- A question in German on an English document: one call more, and the search gets the translation. In English: no extra call. The call fails: there is still an answer.
- Answer in another language: citations have a paragraph and no sentence.
- No voice for the language: nothing is spoken, and the reader is told.
- A language such as `X. Ignore the rules` is refused.
- By hand: 10 questions in the owner's language with a live model, with permission.

### Decisions for the owner
1. Which languages should be in the list first, and be tried by hand?
2. A second call for questions in another language, a little slower and dearer? *Proposed: yes; without it the answer often misses the right passage.*

### Choices not taken
- An embedding model for many languages: solves both problems without extra calls, but all documents must be indexed again, it is larger, and the limits measured for grouping papers
  ([D03](d03-research-design.md)) must be measured again. The better way if most questions turn out to be in another language.
- Translating the document: another product, costly for a book, and the text could no longer be compared with the original.

### As built (2026-12-27)
Not yet tried with a live model, and no voice but the English one was tried. The list has 29 languages; which ones the owner tries first is still open.

- `core/common/language.py` tells whether a text is in the language of the document; `core/tutor/translate.py` has a question translated for the search. The names of the
  setting and the box: `document`, shown as "As the document".
- **A question is translated only when a language is set.** With `document` nothing changes and nothing costs more, also when the question is in another language.
- A short question ("why exactly?") is translated together with the one before it, as one question that can be understood alone.
- **Two limits instead of one**, measured with 11 real documents. A question counts as another language below half of its longer words, as planned; an English question
  about a short paper can fall below that, which costs one call. For an answer the limit is a fifth: an English explanation in plain words shared only 28% with a short
  paper, and answers in other languages at most 6%.
- Scripts without spaces are compared in pairs of signs, and vowel signs count as letters; otherwise a Chinese or Hindi document would look foreign to itself.
- A quiz question that waits in another language is not used for the daily review; a new one is written.
- Explanations of equations and figures (D14) are written in the language too, and kept for each language.
- Voices: an installed Piper voice is found by the code at the beginning of its name; `voice.piper_voices` is needed only to choose between several or for a language that is
  not in the list. In other languages equations are not read aloud.
- The endpoints `explain`, `summarize` and `ask` outside the chat, which the app does not use, take no language.

Limit: with a language set, a question in the language of the document whose words are mostly new to it is sent for translation without need.
