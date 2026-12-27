# D24: Tour of the app

Purpose: show a new reader where the main features are, once, in about five minutes.

Status: built 2026-12-27. What was tried is in section 5.

## 1. What the reader sees
A welcome screen, then the buttons above the document and at the left edge one by one, then a last screen that says how to begin. A card says what the button is for; the button has a
frame and the rest is dimmed. "Show me", or a click on the button, presses it, and the next card explains what opened. The tour closes it again.

| Pressed, and what opens is explained | Explained only | Why not pressed |
|---|---|---|
| Contents, AI Tutor, Quiz me (panels); Review, Library, Research, News (places in the main window, D25); Reading mode, Search, Job status, Settings (windows); Theme | Open, Open link, Recent, Read, Help | The system's file dialog, a question or a menu: nothing can be shown over them. Read only leads back to the documents |
| Progress, when the document in front is ready | Zoom, Snip, Process pages, Export chat | They act on a document, and there is none at the first start |

Buttons of the card: Next, Previous, Skip tour. Esc skips. Closing an opened window goes on with the next step.

## 2. When it appears
- At the first start, after the documents of last time are open. Finishing and skipping both set `startup.tour_seen: true` in `ui_config.yaml`, at once.
- Closing the app in the middle sets nothing: the tour comes again at the next start.
- Any time with Help > Take the tour, in a menu bar above the toolbar.
- Readers from before the tour see it once too: they have no `tour_seen`.

## 3. How it works
- `widgets/common/tour.py`: `Tour`, a widget over the whole window, and `TourStep`. It knows nothing about this app.
- `windows/tour_steps.py`: the texts, and what each one points at.
- While it is shown, clicks and keyboard shortcuts do not reach the app, so a step cannot lose what it points at.
- `TourStep.show` does what the button does and returns the window that opened; `undo` puts back what was there: panels, the tab of the tutor, the theme (never saved).
- The card lies inside an opened window, as a window of its own could not be placed on Wayland. A place opens in the main window: it is framed like a panel, and the card stays
  on the layer over the window. Inside the place it would lie under that layer, out of reach of the mouse.
- Pressing costs nothing. The windows load their lists from the service, as always. News is opened with `make=False`: an issue that is due is not made, which
  would ask Hugging Face and arXiv and use a model request. Reading mode shows its question about no document in particular.
- A part that is not on screen (a button that does not fit a very narrow window) gets its card in the middle, without a frame.

## 4. Choices not taken
- A sample document, so that every button has something to work on: processing it costs model requests the reader did not ask for.
- Counting everybody with recent files as "not new": the tour would then never appear for readers who do not know Help.
- A file of its own for one yes or no: the settings file exists, and holds only what differs from the defaults.
- Help as a button of the toolbar: at 700 px its last buttons would no longer fit, and at 2000 px the names would be gone.

## 5. Tests
Welcome, steps, completion; Previous; skipping and finishing are kept, closing is not; restart from Help; shortcuts blocked; panels, tabs and theme as before;
each window opens with its card and is closed again, also by the reader; the mouse reaches the buttons of every card; News makes nothing; the frame follows the window; every step finds its widgets; every
button of the toolbar has a step. Tried in the real app without a service, light and dark.
