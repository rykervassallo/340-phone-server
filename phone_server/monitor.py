"""Hear, on this Mac, what the phone sent (and what was sent back).

For bring-up: the Pi may have no speaker yet, and a transcript alone does
not say whether a bad result is the microphone, the gain, the codec or the
link. Listening to the recording does.

    --play            play every recording that arrives, then the reply
    --save-dir DIR    keep them as WAV files (heard-001.wav, reply-001.wav)

Playing uses `afplay`, which ships with macOS. Sounds are queued and played
one after another by a single background thread, so the server never waits
for the speaker and a reply never talks over the recording before it.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading

from . import audio

log = logging.getLogger("phone.monitor")


def levels(samples: list[int]) -> tuple[int, int]:
    """(peak, rms) of 16-bit samples. Full scale is 32767."""
    if not samples:
        return 0, 0
    peak = max(abs(sample) for sample in samples)
    rms = int((sum(sample * sample for sample in samples) / len(samples)) ** 0.5)
    return peak, rms


class Monitor:
    def __init__(self, play: bool = False, save_dir: str | None = None) -> None:
        self._play = play and shutil.which("afplay") is not None
        if play and not self._play:
            log.warning("--play needs afplay (macOS); recordings will not be played")
        self._keep = save_dir is not None
        self._folder = save_dir or tempfile.mkdtemp(prefix="phone-monitor-")
        os.makedirs(self._folder, exist_ok=True)
        self._count = 0
        self._queue: queue.Queue[str] = queue.Queue()
        if self._play:
            threading.Thread(target=self._player, daemon=True).start()

    def heard(self, device_id: str, samples: list[int]) -> None:
        """A recording arrived from the device."""
        self._count += 1
        peak, rms = levels(samples)
        # Speech at a sensible gain peaks somewhere in 3000..25000. A peak of
        # 32767 is clipping; a few hundred is a mic that is too quiet (raise
        # MIC_GAIN_SHIFT on the Pi) or on the other I2S slot (MIC_CHANNEL).
        log.info("%s: recording %d: %.1f s, peak %d, rms %d (full scale 32767)",
                 device_id, self._count, audio.duration_s(samples), peak, rms)
        self._emit("heard", samples)

    def reply(self, samples: list[int]) -> None:
        """The spoken reply about to be sent to the device."""
        if samples:
            self._emit("reply", samples)

    def _emit(self, what: str, samples: list[int]) -> None:
        if not samples or not (self._play or self._keep):
            return
        path = os.path.join(self._folder, f"{what}-{self._count:03d}.wav")
        audio.write_wav(path, samples)
        if self._keep:
            log.info("saved %s", path)
        if self._play:
            self._queue.put(path)

    def _player(self) -> None:
        while True:
            path = self._queue.get()
            try:
                subprocess.run(["afplay", path], check=False, timeout=120)
            except (OSError, subprocess.TimeoutExpired) as error:
                log.warning("could not play %s: %s", path, error)
            if not self._keep:
                try:
                    os.remove(path)
                except OSError:
                    pass
