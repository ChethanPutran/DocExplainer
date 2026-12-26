# D07: What the language model costs

Purpose: show the reader what was spent, in total and by document, conversation, activity, model and day.

Status: asked for by the owner and built 2026-12-26.

## 1. Where the figures come from
AIRouter's documentation (read 2026-12-26):
- Every chat reply carries `usage.total_cost`, the exact amount in US dollars taken from the balance, next to the token counts.
- There is **no public API for the balance or for past spending**. `GET /v1/logs` exists, but the documentation calls it a console endpoint
  outside the public API, so it is not used. The balance and older spending are on the website (credits page and logs page), to which the app links.

So the server keeps its own ledger. AIRouter could not say which document or conversation a request was for anyway. It starts when this
feature is installed; earlier spending cannot be divided up afterwards.

## 2. Recording
- `core/usage`: `UsageLedger` (file `usage.db`): user, time, document, conversation, activity, provider, model, tokens in and out, cost.
  **No text of questions or answers, and no titles.**
- `LLMJsonClient` is the one place every request passes, so it writes the ledger: also for replies that were empty or not valid JSON and were asked
  for again, because those were paid for too. A ledger that cannot be written is logged and never stops an answer.
- Who a request is for is set where it enters the service (`charged_to(...)`), not passed through every core package. A streamed answer is produced
  on several threads in turn; `within(...)` keeps the setting for the whole stream.
- langchain drops `total_cost` from streamed replies. The AIRouter wrapper keeps it, and asks for the usage to be sent with a stream.

## 3. When the cost is not reported
Tokens times the provider's listed price, marked as an estimate. A stream that was broken off reports nothing: its tokens are guessed from the
length of the text (four characters each). Without a listed price, only the tokens are shown. Models on this computer cost nothing.

## 4. Showing it
`GET /v1/usage?days=&time_zone=` (JSON-RPC `usage.get`, SDK `usage`). Settings > Usage: period, total, a bar for each day, and what it was
spent on. Documents open into their conversations. Deleted documents and conversations stay in the total, without their names.

**What is left** (asked for 2026-12-26): the reader types the balance from the website; `PUT /v1/usage/balance` keeps it with the time.
- Left = that amount without everything recorded for the provider since, by all users of this server: the account is one.
- Days left = left / average a day over the last 14 days, only once 3 days are recorded. Questions left = left / average of the last 50 questions.
- Giving a balance again corrects the figure. What is missing between two balances beyond the ledger was spent outside the app with the same
  account, and is shown. If there is more than expected, credits were bought, and nothing is said.
- It is a calculation, not the account: it does not see top-ups or other programs until a new balance is given.

## 5. Choices not taken
- Reading AIRouter's console endpoint or website with the reader's login: not public, may change, and needs more than the API key.
- Working out every cost from the price list: the reported figure is exact, also with cached input.
- A spending limit in the app: AIRouter has one for each key, which also holds when something goes wrong here.
