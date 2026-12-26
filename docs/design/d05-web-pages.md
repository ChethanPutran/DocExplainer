# D05: Web pages as in a browser

Purpose: show an opened link as the browser shows it, and follow its links inside the app.
Status: built 2026-12-27.

## Problem
A page opened with "Open link" was cleaned and drawn by `QTextBrowser`, which knows no layout, boxes, tabs or code colours (ISS-0030). Its
links opened in the system's browser (ISS-0031).

## Design
- `WebViewer` shows the live page in Qt WebEngine (part of PySide6). The cleaned copy that `url_download` makes stays the document: it is
  what the service processes, and what is shown without a connection. `source.url` next to the copy says where it came from; an HTML file
  without it (the reader's own file) opens in `HTMLViewer` as before.
- **Links** open in the same tab, with Back, Forward and "Open in browser". When a page has been on screen for a moment, its copy is
  fetched and processed, and the tab becomes that document: its chats, level and highlights. Going back returns to the earlier document.
  - Followed pages never build a knowledge graph by themselves (each one costs model calls); the Library builds it on request.
  - Links to PDFs and other files, and links meant for a new window, open in a new tab.
- What the app needs from the page (headings, position, selection, highlights) is read by small scripts in a separate world, which the page's
  own scripts cannot see. The answers are kept, because the viewer interface is synchronous.
- Highlights are kept as the words with what stands before them, and painted with the CSS highlight API, so the page is not changed.
- **Privacy:** a private profile for each run of the app: no cookies or history are kept. Camera, microphone, location and
  notifications are refused. The site sees a visit, as it does from a browser.

## Limits
- Pages that need a login, or whose text is only built by JavaScript, can be read but not explained: the copy is fetched without a browser.
- A page that scrolls an inner box instead of itself has no reading position.
