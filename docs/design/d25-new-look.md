# D25: A new look

Purpose: one quiet place to read, where every screen is found in the same way and the reader always sees how far they have come.

Status: in progress since 2026-12-27. Built parts are ticked in [`TODO.md`](../../TODO.md).
The screens were drawn before the code; the figures and names in them are examples.

## 1. What is wrong today
- The toolbar has 20 buttons with the same weight. Under about 1500 pixels their names disappear.
- Library, Research, Review, News and the others are windows of their own that cover the document.
- Above the first message, the chat has four rows of choices that are seldom changed.
- Almost every button is filled, so nothing says which one is meant.
- Some colours are written in the widgets and are hard to read in the dark theme. "Font size" in the settings changes nothing.

## 2. The idea
A reader wants to know at a glance where they are in a paper and in their pile of papers: **a ribbon, as in a book, always means "read to here"**. It lies beside the
page, in the Library and in the reading queue. Its colour is used for nothing else, except for links to a passage. Other bars (known, searched, processed) have another colour.

- It is known for documents with pages (PDF, and books, which are shown as PDF), on this computer only: `read` in `recent.json`, beside the open tabs.
- It moves when the reader stays about five seconds on the next page, with the app in front. Looking something up, further back or far ahead, does not move it.
- The reader can put it on any page: "I have read to page N" in the menu of the right mouse button.
- It is what the reader has read, not what a question is answered from: that is still the page in front, as before.

## 3. Themes
| Name in the app | Key in the settings | Ground, accent, ribbon |
|---|---|---|
| Cloth | `light` | Cool grey-green, bottle green, crimson |
| Harbour | `harbour` | Pale blue, navy, burnt orange |
| Parchment | `sepia` | Warm paper, brown, blue |
| Night | `dark` | Dark green, mint, pink |
| High contrast | `high_contrast` | Black, yellow, orange |

The keys of the older themes stay, so settings files keep working. Rules: text has a contrast of 4.5:1 or more on each ground of its theme (tested); a widget has no colour of its
own, it says what it is (`muted`, `tone="good|warn|bad"`) and the style sheet colours it; icons are drawn in the colour of the text when they are shown.
The Theme button goes between Night and the last light theme; its menu has all of them. The typeface is Atkinson Hyperlegible Next, made for easy reading, and comes with the app (OFL).

## 4. Places instead of windows
| Where | What |
|---|---|
| Left edge, always there | Read, Library, Search, Research, News, Review; below: Jobs, Settings, Theme |
| Above the document | Only what concerns this document: contents, snip, zoom, reading mode, pages, quiz, progress, export, tutor |
| Right | The tutor, as before |

Library, Research, Review, News, Jobs and Settings open in the main window, in place of the document; Read, Close and Escape lead back to it. Shortcuts stay as they are.

- The contents and the tutor belong to the document: they leave with it and come back as they were.
- Opening a document from anywhere leads to Read. A document that comes back by itself at the start does not.
- A place never makes the window wider; a wide table is scrolled.
- Open is at the start of the document's bar; its menu has "Open link" and the recent files.
- Search, Ask, Compare and Quick pass stay windows: they are used beside a document or for a moment. Jobs and Settings were windows too, until the owner
  asked for no popups (2026-12-31). Settings keeps Save and Cancel; leaving it with Read or another place keeps what was typed, unsaved, until it is
  opened again; Close or Escape is Cancel.

While no document is open, Read shows a start page: open a file or a link, or go on with one of the five documents read last, each with its ribbon.

## 5. The tutor
Level, what is sent, diagrams, language and voice move to one line under the question, where they are used. The conversation starts at the top.

## 6. Inside the places and larger windows
All are laid out in the same way (`widgets/common/page.py`), so that the reader looks for things in the same corner:

- **A band** with the name of the place, its main actions, Refresh and Close. Tabs stand in the band.
- **The page.** Lists have rows of two lines (`widgets/common/rows.py`): the title, and below it what tells it apart. A state stands in a small box, a share is a bar with its number.
- **A bar under each list** with the name of the selected row and what can be done with it. What cannot be done with this row is not shown, or grey if it can be done soon.
- One filled button for each step. Seldom wanted ones have no border. A link to a passage has the colour of the ribbon.
- **Two columns** where the reader compares: their own answer beside what was found, a text beside its sources, points beside the figure. Lines of text stay under about 760 pixels.
- What could not be confirmed is said in words in a yellow box ("Quote not found", "Not confirmed"), never by colour alone.

What a widget paints itself takes its colours from the theme in use (`styles/theme.py`, `now()`); everything else from the style sheet.

## 7. Not planned
Animations, shadows and gradients: Qt style sheets draw them badly. Page colours are not changed by a theme: a document looks as its author made it.
