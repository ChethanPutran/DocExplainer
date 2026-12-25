"""Tells speech from noise, before a clip goes to the speech model and in what the model makes of it.

The microphone starts recording whenever it gets louder than the room, so typing, knocks, fans and breathing are captured
too, and Whisper invents words for them ("Thank you.") instead of saying it heard nothing.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

RATE = 8000                     # enough for the pitch of a voice
FRAME, HOP = 320, 160           # 40 ms, every 20 ms
PITCH = (70, 400)               # Hz
PERIODIC = 0.55                 # how alike two neighbouring periods are: vowels 0.6-0.95, noise below 0.4
LOUDER = 2.0                    # than the quietest part of the clip: a steady hum is periodic too, but never stops
MIN_VOICED = 0.08               # seconds. Measured: a spoken "stop" has 0.13, typing 0.00, breathing 0.02 (a thump can have 0.24)
NO_SPEECH = 0.5                 # Whisper's own doubt. Measured: invented words 0.65-0.78, spoken ones up to 0.34


def _samples(data: bytes, rate: int) -> np.ndarray:
    x = np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16).astype(np.float64)
    step = max(1, round(rate / RATE))
    x = x[: len(x) // step * step].reshape(-1, step).mean(axis=1)       # (the average is the low-pass filter)
    return x


def voiced_seconds(data: bytes, rate: int) -> float:
    """How long somebody's voice sounds in a 16-bit mono clip: the frames that repeat at the pitch of a voice."""
    x = _samples(data, rate)
    rate = rate / max(1, round(rate / RATE))
    if len(x) < FRAME * 2:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    level = np.sqrt((frames ** 2).mean(axis=1))
    loud = level > max(LOUDER * np.percentile(level, 10), 1.0)
    low, high = int(rate / PITCH[1]), int(rate / PITCH[0])
    best = np.zeros(len(frames))
    for lag in range(low, high + 1):
        a, b = frames[:, :-lag], frames[:, lag:]
        power = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
        best = np.maximum(best, (a * b).sum(axis=1) / np.maximum(power, 1e-9))
    return float((loud & (best > PERIODIC)).sum() * HOP / rate)


def spoken_text(result: dict) -> str:
    """What Whisper heard, without the parts it doubts were speech at all."""
    segments = result.get("segments")
    if not segments:
        return result.get("text", "").strip()
    kept = [s for s in segments if s.get("no_speech_prob", 0.0) <= NO_SPEECH]
    if len(kept) < len(segments):
        logger.info("Ignored %d part(s) that were probably noise", len(segments) - len(kept))
    return "".join(s["text"] for s in kept).strip()
