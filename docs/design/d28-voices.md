# D28: Voices

Purpose: let the reader choose how answers are read aloud (the voice engine, and a voice by language, accent and male or female, heard before
it is chosen), and which model hears the microphone.

Status: proposed 2026-12-29. Built: the picker with Piper voices (Z2: `defaults/voices.yaml` with 43 voices in 11 languages,
`gui/utils/voice_catalog.py`, `widgets/voice/voice_picker.py`). Lessac is a woman's voice (the table said male before). Kokoro was tried (section 6a): Piper stays the default. Works with D26 (models downloaded on first use) and D27 (online speech).

## 1. What the reader sees
Settings > Voice, part "Reading aloud":

1. **Engine:** Kokoro (new, the most natural), Piper (today's), the system voice, or Online (D27, only when a provider with speech is set up).
2. **Voice picker:** a list filtered by **language**, **accent** and **male / female**, each row with its name, accent, size to download, and a
   **Play** button that says a fixed sample sentence ("This is how your answers will sound."). A voice not yet on the computer is downloaded
   when Play or Choose is pressed, with its size shown first.
3. **Speed:** as today (`voice.output_rate`).
4. **Voices for other languages:** today's `piper_voices` table becomes "a voice for each language", picked with the same list. An answer in a
   language without a voice is still silent, never read by another language's voice (CLAUDE.md, D04).

What the picker offers (Kokoro v1.0 and the Piper voices we list; the full list is data, section 3):

| Language, accent | Female | Male | Engine |
|---|---|---|---|
| English, American | `af_heart`, `af_bella`, `af_nicole`, `af_sarah`, `af_sky`, `af_nova`, ... | `am_michael`, `am_adam`, `am_eric`, `am_liam`, `am_onyx`, `am_fenrir`, `am_puck`, `am_echo` | Kokoro |
| English, British | `bf_emma`, `bf_isabella`, `bf_alice`, `bf_lily` | `bm_george`, `bm_fable`, `bm_lewis`, `bm_daniel` | Kokoro |
| English, American / British | `en_US-amy-medium`, `en_US-lessac-medium`, `en_GB-alba-medium` | `en_US-ryan-medium`, `en_GB-alan-medium` | Piper |
| Spanish, French, Hindi, Italian, Japanese, Portuguese, Chinese | Kokoro voices whose names begin with `e`, `f`, `h`, `i`, `j`, `p`, `z` | | Kokoro |
| German, Dutch, Russian, others | Piper voices of that language | | Piper |

(`am_santa` is a novelty voice and is left out of the list.) The two engines together cover more languages than either alone, which is why a
language can have a voice of the other engine (section 2).

## 2. Settings
Defaults in `ui_config.yaml`, written once:

```yaml
voice:
  output_engine: kokoro          # kokoro | piper | system | online | auto  (auto: kokoro, else piper, else the system voice)
  voice: kokoro:af_heart         # <engine>:<voice name>
  voices: {}                     # a voice for each other language, e.g. {German: "piper:de_DE-thorsten-medium", French: "kokoro:ff_siwis"}
  voices_dir: "~/.doc_explainer/voices"
```

`piper_voice` and `piper_voices` keep working: they are read as `piper:<name>` when `voice` is not set, so nobody's setting is lost. The default
changes from Piper to Kokoro only for readers who have not chosen a voice. Whether to make Kokoro the default at all is decided after the live
try (section 6).

## 3. The list of voices is data
`ui/src/doc_explainer_ui/defaults/voices.yaml`: for each voice its engine, name, language, accent, gender, licence, download address, size and
SHA-256. Kokoro names already encode accent and gender (first letter the language or accent, second `f` or `m`), but the file says it plainly
so the code never parses names. Piper voices that are not in the file can still be put into `voices_dir` by hand: they appear as
"Piper: <name>", without accent or gender.

Downloads come only from the addresses in the file (the model's own release pages), are checked against the SHA-256, and only after the reader
pressed Play or Choose. Nothing about the reader is sent.

## 4. Engine
- `KokoroEngine` beside `PiperEngine` in `widgets/voice/`, with the same face (`say / runAndWait / stop / setProperty`, `on_audio`), so
  `SentenceSpeaker`, the words shown while spoken (`spoken_so_far`) and the sound devices (`audio_devices.py`, always through `pulse`) need no change.
- `kokoro-onnx` on onnxruntime (already a dependency). The model is `kokoro-v1.0.onnx` (int8 version, about 90 MB) and `voices-v1.0.bin`
  (about 27 MB, all voices in one file), downloaded once into `voices_dir`. 24 kHz sound.
- It needs a phonemizer (espeak-ng data, shipped by its wheel). Its size is measured for D26 before Kokoro is added to the binary.
- The model is kept in memory like Piper's (`_load` with a small cache) and freed with the app.
- `voice_for(voice, language)` becomes engine-neutral: it returns `(engine, name)` or why there is none, with the same rule: no voice, no sound.

## 5. Tests (no downloads, no real models)
- `voices.yaml`: every entry has engine, language, accent, gender, address, size, SHA-256; names are unique.
- Picker filters: language, accent and gender narrow the list; "not installed" is shown with the size.
- `voice_for`: a language with a voice of the other engine gets it; a language without one gets silence and the message; old `piper_voice`
  settings are read as `piper:<name>`.
- `KokoroEngine` with a fake model: `on_audio` gets the sound's length; `stop` stops; speed sets the speed.
- Download: a wrong SHA-256 is refused and the file removed; nothing is downloaded without a press.
- `test_config_layers.py`: the new keys are defaults only in the YAML.

## 6. Order of work
1. Try Kokoro live on this computer: sound, speed on the CPU (a sentence must be ready before the last one ends), espeak-ng size. Try Moonshine
   v2 tiny beside Whisper on the same recordings (section 7).
2. `voices.yaml` and the picker with Play, over today's Piper voices.
3. `KokoroEngine`, then `voice_for` for both engines.
4. Decide the default engine with the owner, after hearing both.

## 6a. Kokoro tried (2026-12-29, Z1)
On the owner's computer (8 cores, AVX-512 VNNI, CPU only), `kokoro-onnx` 0.7.0, voice `af_heart`, after a warm-up:

| Engine | Speed (seconds of sound per second of work) | Wait before a 7 s sentence starts |
|---|---|---|
| Piper `en_US-lessac-medium` | 6.6x (3.1x for a one-word answer) | about 0.9 s |
| Kokoro int8 (92 MB) | 1.0 to 1.1x (0.7x for one word) | about 6.5 s |
| Kokoro fp32 (326 MB) | 0.9x (0.5x for one word) | about 7.6 s |

Loading takes 2 s. espeak-ng (the phonemizer) is 21 MB. Kokoro sounds clearly more natural, but here it only just keeps pace and the first
words of an answer come 6 to 7 s late; with the computer busy (processing a document) it falls behind. So:
- **Piper stays the default.** `output_engine: auto` does not pick Kokoro.
- Kokoro is offered in the picker, int8 only (fp32 is larger and not faster here). The first time it is chosen, the app times one sentence;
  below 1.5x it says "This computer makes Kokoro's speech only just in time: answers will start late. Piper is faster." and lets the reader keep it.
- To start sooner, Kokoro is given pieces of a sentence (at commas, at most about 12 words) instead of whole sentences. `spoken_so_far`
  already works with any piece.

## 6b. Built: Kokoro (2026-12-29, Z3)
- `widgets/voice/kokoro_engine.py` (`KokoroEngine`, a `SoundPlayer` like Piper's; model kept loaded; `speed()`), extra `[kokoro]` (`kokoro-onnx`,
  which brings espeak-ng; no torch). Without the package, Kokoro voices are not offered (`voice_catalog.engine_ready`).
- `voices.yaml`: 46 Kokoro voices (English American and British, Spanish, French, Hindi, Italian, Portuguese, Chinese), each with `lang`, its
  language code. All share the two files (int8 model 92 MB, voices 28 MB, SHA-256 computed 2026-12-29), so one download installs them all.
  Left out: `*_santa` and the Japanese voices (espeak-ng reads Japanese badly).
- Settings: `voice.kokoro_voice` (default `af_heart`) with `output_engine: kokoro`; `piper_voice` is untouched, so going back to Piper finds it.
  A voice for another language may be `kokoro:<name>` in `voice.piper_voices`; a plain name stays a Piper voice (old settings work).
- `voice_for` is engine-neutral: the language's chosen voice, else the engine's own voice when it speaks that language, else a Piper voice of the
  language, else a Kokoro one; none = silence and the message. The factory makes the engine a name asks for.
- The picker times a Kokoro voice when it is chosen; below 1.5x it shows the warning of section 6a. On this computer: 0.57x.
- Not yet: pieces of a sentence for Kokoro (section 6a); heard through the speakers by the owner.

## 7. Speech to text: Whisper or Moonshine
Settings > Voice, part "Microphone", gets an engine next to the model size:

| Engine | Models | Languages | Notes |
|---|---|---|---|
| Whisper (faster-whisper, D26) | tiny, base (default), small, medium | about 100 | today's; the only choice for most languages |
| Moonshine v2 (Moonshine Streaming, moonshine-ai, MIT) | `moonshine-streaming-tiny` (default of this engine), `-small`, `-medium` | English; separate tiny models for Japanese, Chinese, Arabic | made for small computers: much less work per second of speech than Whisper `base`; runs without torch (`moonshine-voice`) |
| Online (D27) | the provider's transcription model | the model's | |

- Setting `voice.input_engine: whisper | moonshine | online` (default `whisper` until the live try, then decided with the owner), and
  `voice.moonshine_model: moonshine-streaming-tiny`. Defaults only in `ui_config.yaml`.
- The language rule stays: Moonshine is offered for a language only if a model of it exists; for questions in another language the app says
  so and uses Whisper, which the reader sees in the settings ("English: Moonshine; other languages: Whisper"), never silently.
- `WhisperModelCache` becomes a cache of "the speech model", the loader chosen by the engine; `speech_filter.py` (no voice, no clip) stays in
  front of every engine. Moonshine can stream (words while speaking); the first version transcribes the clip at the end like Whisper, and
  streaming is a later step.
- Tests: the engine setting picks the loader (fakes, no models); a language without a Moonshine model uses Whisper and says so.
- Live try (with Z1): the same ten spoken questions through Whisper `base` and Moonshine tiny: words right, time on this CPU, memory.

## 7a. Built: Moonshine (2026-12-29, Z5)
- `voice.input_engine: whisper | moonshine` (default whisper), `voice.moonshine_model: tiny | small | medium` (the v2 streaming models of
  English). Extra `[moonshine]` (`moonshine-voice`, its own runtime, 22 MB, no torch); the model downloads on first use into Moonshine's
  cache, each file checked by the package (CRC32C).
- English only: the other languages' models are under the non-commercial Moonshine Community License, so they are not offered.
  `speech_model.moonshine_choice`: when answers are asked in another language, or the package is missing, Whisper listens and the status
  line says why.
- Loaded through the same cache as Whisper (`moonshine:<size>` as the model name), behind the same noise filter; the clip is transcribed at the
  end (`transcribe_without_streaming`), streaming is a later step.
- Settings > Voice: "Listening engine" beside "Whisper model".
- Tried on the package's 10 s sample: Moonshine tiny and Whisper base both word for word, 0.50 s and 0.43 s on this 8-core computer. Not yet
  with the microphone; the default is decided with the owner (Z4).

## 8. Not in scope
Cloning a voice, mixing voices, voices for the microphone side, changing the pitch.

## 8. In the program without Python (added 2027-01-01)
Kokoro and Moonshine are packs, as Whisper is (D26 X8): the build installs the UI with `[kokoro,moonshine]` and moves `kokoro_onnx`, `espeakng_loader`,
`phonemizer`, `dlinfo` (pack `kokoro`) and `moonshine_voice`, `moonshine_voice.libs`, `google_crc32c` (pack `moonshine`, with `google_crc32c.libs`: without it the checksums of its downloads fall back to slow Python) out of the program. Settings > Voice
offers each while it is missing; after the download Settings is opened again to list the Kokoro voices or Moonshine (the lists are made when it opens).
The defaults stay Piper and Whisper (Z4).
