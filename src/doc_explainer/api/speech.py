"""Speech through the provider (D27 section 4): the recorded sound of a question becomes text, a sentence of an answer becomes sound.

The app sends the sound or text here, so the key stays on the server like the chat model's. The provider is the one chosen for the chat
(AGENTS.md rule 3: no other one is ever asked); its ``transcription_model`` / ``speech_model`` in ``llm_config.yaml`` name the models. Both
speak the OpenAI form (``POST /audio/transcriptions``, ``POST /audio/speech``). Each request is metered (D07) without text or sound; the
cost is worked out from the provider's price list (per second of sound, per character). A failure says why; nothing falls back to a model
on this computer.
"""
from __future__ import annotations

import io
import logging
import os
import wave
from typing import Any, Callable, Optional

import httpx

from ..core.usage import Charge
from .errors import ServiceError

logger = logging.getLogger(__name__)
MAX_SECONDS = 120                  # one question; a longer clip is a recording left running
MAX_CHARACTERS = 4000              # one sentence, or a few; the app sends a sentence at a time
_TIMEOUT = 60.0


def wav_seconds(data: bytes) -> float:
    """Counted from the sound that is there: a streamed WAV (as providers send it) has 0xFFFFFFFF in its header instead of a length."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            frame = w.getsampwidth() * w.getnchannels()
            return len(w.readframes(w.getnframes())) / float(frame * w.getframerate())
    except (wave.Error, EOFError, ZeroDivisionError) as e:
        raise ServiceError("invalid_params", f"The sound is not a WAV file ({e}).") from e


class OnlineSpeech:
    def __init__(self, system: Any, llm: Any, post: Callable[..., Any] = httpx.post):
        """``llm``: the ``LlmSettings`` (provider table, prices); ``post``: httpx.post, a fake in tests."""
        self._sys, self._llm, self._post = system, llm, post

    # ------------------------------------------------------------------ what the provider offers
    def _where(self, job: str) -> tuple:
        """(provider, model, base url, profile) for ``job`` (transcription | speech), or a ServiceError that says what is missing."""
        cfg = self._llm._config()
        profile = cfg.providers.get(cfg.provider.lower()) or {}
        model = profile.get(f"{job}_model")
        what = "speech to text" if job == "transcription" else "reading aloud"
        if not model:
            raise ServiceError("speech_unavailable", f"{cfg.provider} offers no {what} in llm_config.yaml ({job}_model). Use the model on "
                                                     "this computer, or choose a provider that has one in Settings > Model.")
        base = profile.get("base_url")
        if not base:
            raise ServiceError("speech_unavailable", f"{cfg.provider} has no endpoint for {what} here; use the model on this computer.")
        key = os.getenv(profile.get("api_key_env") or "")
        if profile.get("api_key_env") and not key:
            raise ServiceError("speech_unavailable", f"{profile['api_key_env']} is not set on the server, so {what} online cannot be used.")
        return cfg.provider, model, base.rstrip("/"), profile, key

    def describe(self) -> dict:
        """What the Settings page shows before the reader switches: provider, models and their prices (None = not offered or not known)."""
        cfg = self._llm._config()
        profile = cfg.providers.get(cfg.provider.lower()) or {}
        out = {"provider": cfg.provider, "transcription_model": profile.get("transcription_model"), "speech_model": profile.get("speech_model"),
               "voice": profile.get("speech_voice"), "price_per_hour": None, "price_per_million_characters": None}
        for job, unit, field, scale in (("transcription", "audio_second", "price_per_hour", 3600), ("speech", "character",
                                                                                                 "price_per_million_characters", 1e6)):
            model = out[f"{job}_model"]
            if model:
                price = self._unit_price(cfg.provider, model, unit)
                out[field] = None if price is None else round(price * scale, 4)
        return out

    def _unit_price(self, provider: str, model: str, unit: str) -> Optional[float]:
        try:
            listed = self._llm.listing(provider)
        except ServiceError:
            return None
        try:
            return float(((listed.get(model) or {}).get("pricing") or {})[unit])
        except (KeyError, TypeError, ValueError):
            return None

    # ------------------------------------------------------------------ the two operations
    def transcribe(self, user_id: str, audio: bytes, language: Optional[str] = None) -> str:
        seconds = wav_seconds(audio)
        if seconds > MAX_SECONDS:
            raise ServiceError("invalid_params", f"The recording is {seconds:.0f} s long; at most {MAX_SECONDS} s are sent.")
        provider, model, base, _profile, key = self._where("transcription")
        data = {"model": model, "response_format": "json"}
        if language:
            data["language"] = language
        answer = self._send(f"{base}/audio/transcriptions", key, "speech to text", files={"file": ("question.wav", audio, "audio/wav")},
                            data=data)
        try:
            text = str(answer.json()["text"]).strip()
        except (ValueError, KeyError, TypeError) as e:
            raise ServiceError("processing_failed", f"{provider} answered speech to text with something that is not a transcript.") from e
        self._meter(user_id, "speech", provider, model, self._cost(provider, model, "audio_second", seconds))
        return text

    def say(self, user_id: str, text: str, voice: Optional[str] = None) -> bytes:
        text = text.strip()
        if not text:
            raise ServiceError("invalid_params", "There is nothing to read aloud.")
        if len(text) > MAX_CHARACTERS:
            raise ServiceError("invalid_params", f"At most {MAX_CHARACTERS} characters are read aloud at a time.")
        provider, model, base, profile, key = self._where("speech")
        answer = self._send(f"{base}/audio/speech", key, "reading aloud",
                            json={"model": model, "input": text, "voice": voice or profile.get("speech_voice") or "alloy",
                                  "response_format": "wav"})
        sound = answer.content
        if not sound:
            raise ServiceError("processing_failed", f"{provider} sent no sound back.")
        wav_seconds(sound)                       # what the app plays must be a WAV
        self._meter(user_id, "speech", provider, model, self._cost(provider, model, "character", len(text)))
        return sound

    # ------------------------------------------------------------------ helpers
    def _send(self, url: str, key: str, what: str, **body: Any) -> Any:
        try:
            answer = self._post(url, headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=_TIMEOUT, **body)
        except httpx.HTTPError as e:
            raise ServiceError("processing_failed", f"The provider could not be reached for {what} ({type(e).__name__}). "
                                                    "Check the network, or use the model on this computer.") from e
        if answer.status_code >= 400:
            detail = answer.text[:200].replace("\n", " ")
            raise ServiceError("processing_failed", f"The provider refused {what} ({answer.status_code}: {detail}).")
        return answer

    def _cost(self, provider: str, model: str, unit: str, amount: float) -> Optional[float]:
        price = self._unit_price(provider, model, unit)
        return None if price is None else round(price * amount, 8)

    def _meter(self, user_id: str, activity: str, provider: str, model: str, cost: Optional[float]) -> None:
        try:
            self._sys.usage.record(Charge(user_id, activity), provider, model, 0, 0, cost)
        except Exception:  # noqa: BLE001 - the answer matters more than its price
            logger.exception("The usage of a speech request could not be saved")
