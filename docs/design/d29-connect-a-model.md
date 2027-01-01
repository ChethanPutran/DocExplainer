# D29: Connect a model

Purpose: a reader who installed the AppImage (or the wheels) gives the model's API key inside the app, never by finding a `.env`.

Status: proposed and built 2027-01-01, for 0.1.0.dev2.

## 1. What was wrong
- The service read keys only from the environment and from a `.env` next to the project or in the working folder. An AppImage started by a
  double click has neither, so no key was found.
- Without the chosen provider's key the service did not start at all (`LLMConfig.validate` at start), so the app could not even show Settings.
- Settings > Model said "add AIROUTER_API_KEY to the server's .env, then restart the server", which a reader of the AppImage cannot act on.

## 2. What the reader sees
1. First start without a key: the app opens Settings > Model by itself, once each run, with a line that says what is missing. Skipping is fine:
   documents open and read; what needs the model says "not connected" and where to add the key.
2. Settings > Model, row "API key": a password field with Save key and Remove. Saved, the key is used at once (no restart); "Test and apply"
   then sends one very short request to the model, as it always did, to prove the key works (a fraction of a cent).
3. The row says where a key came from: this app (`~/.doc_explainer/.env`), the environment (the app cannot change it: it wins), or another
   `.env` file.
4. When the app talks to a service on another computer, the row only says the key is set there: the app never sends a key.

## 3. Where the key is kept
- `~/.doc_explainer/.env`, mode 600, one `NAME=value` line for each key, other lines kept as they are. The app writes it; the service reads it.
- Order: the real environment wins over this file, this file wins over other `.env` files (what the reader saved in the app is what they
  expect to be used). `config/keys.py` reads it before `layered.py` loads the other `.env` files.
- Only variable names the service names itself (`api_key_env` of its providers) are written by the app.

## 4. Service
- The service starts without a key. `LLMJsonClient` then has no model and raises `ModelNotConnected` on each call: error code
  `model_not_connected` (409), "The model is not connected: AIROUTER_API_KEY is missing. Add your key in Settings > Model."
- `GET /v1/llm` gains `keys_file` (the file the service reads) and, for each provider, `key_source`: `environment | app | dotenv | ""`.
- `POST /v1/llm/keys/reload` (RPC `llm.reload_keys`, SDK `reload_keys`) reads the file again and, when the provider in use has a key now,
  builds its model (no request is sent). No key travels through the API: the request has no body.

## 5. Not done
- The system keyring (GNOME Keyring, KWallet): safer than a file, but one more dependency that does not work on every desktop. Later, with the
  file as the fallback.
- The Modelwright token in the same row: later.
