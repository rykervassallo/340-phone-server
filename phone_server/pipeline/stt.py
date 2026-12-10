"""Stage 1: speech to text.

`Transcriber` is the interface; anything with a `transcribe(samples) -> str`
method fits. `WhisperTranscriber` runs Whisper on this machine (no account,
no per-minute cost; audio never leaves the Mac). Swap in a hosted service by
writing another class with the same method.
"""

from __future__ import annotations

import logging
from typing import Protocol

from ..audio import SAMPLE_RATE

log = logging.getLogger("phone.stt")


class Transcriber(Protocol):
    def transcribe(self, samples: list[int]) -> str:
        """16 kHz mono samples -> what was said ('' if nothing intelligible)."""
        ...


class WhisperTranscriber:
    """Whisper through faster-whisper (CTranslate2), on the CPU.

    `model` is a Whisper size: tiny.en, base.en, small.en, ... Bigger is more
    accurate and slower; base.en transcribes a 5 s utterance in well under a
    second on an Apple-silicon Mac. The model (about 150 MB for base.en) is
    downloaded from Hugging Face the first time and cached.
    """

    def __init__(self, model: str = "base.en") -> None:
        from faster_whisper import WhisperModel    # slow import; keep it out of module load

        log.info("loading Whisper model %s", model)
        self._model = WhisperModel(model, device="cpu", compute_type="int8")
        self._english_only = model.endswith(".en")
        # The first transcription is several times slower than the rest
        # (lazy initialisation, the voice-activity model). Pay for that now
        # and not on the first button press.
        self.transcribe([0] * SAMPLE_RATE)

    def transcribe(self, samples: list[int]) -> str:
        import numpy

        if len(samples) < SAMPLE_RATE // 5:         # under 0.2 s: a button bounce, not speech
            return ""
        audio = numpy.asarray(samples, dtype=numpy.float32) / 32768.0
        segments, _info = self._model.transcribe(
            audio,
            language="en" if self._english_only else None,
            beam_size=5,
            # Whisper invents text for silence ("Thank you.", "you"). The
            # voice-activity filter removes non-speech before it gets the chance.
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
