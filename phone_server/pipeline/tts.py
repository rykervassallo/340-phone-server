"""Stage 3: text to speech.

`Synthesizer` is the interface. `SayTTS` uses the `say` command that ships
with macOS: no account, no cost, and it writes the phone's exact audio
format directly. It only exists on a Mac; on a Linux server, write another
class with the same method.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from typing import Protocol

from ..audio import SAMPLE_RATE, read_wav


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> list[int]:
        """Text -> 16 kHz mono samples."""
        ...


def speakable(text: str) -> str:
    """Remove what a speech engine would read aloud or stumble on.

    The agent is told to write plain spoken text; this catches the stray
    asterisk or backtick that gets through anyway.
    """
    text = re.sub(r"[*_`#]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


class SayTTS:
    """macOS `say`. `voice` is a name from `say -v '?'`; None = system default."""

    def __init__(self, voice: str | None = None, words_per_minute: int | None = None) -> None:
        self._voice = voice
        self._rate = words_per_minute

    def synthesize(self, text: str) -> list[int]:
        text = speakable(text)
        if not text:
            return []
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "speech.wav")
            command = ["say", "-o", path, "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}"]
            if self._voice:
                command += ["-v", self._voice]
            if self._rate:
                command += ["-r", str(self._rate)]
            # "--" so that text starting with a dash is not taken as an option.
            subprocess.run(command + ["--", text], check=True, capture_output=True, timeout=60)
            return read_wav(path)
