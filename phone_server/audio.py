"""Audio as the phone sees it: 16 kHz, mono, signed 16-bit samples.

Samples are lists of ints everywhere in this package. This module converts
between that and the two places audio comes from or goes to: the wire
(AUDIO_CHUNK / PLAY_AUDIO payloads) and WAV files.
"""

from __future__ import annotations

import array
import sys
import wave

from . import frame
from .adpcm import Adpcm

SAMPLE_RATE = 16_000

# Codec byte in AUDIO_CHUNK / PLAY_AUDIO payloads.
CODEC_PCM16 = 0
CODEC_ADPCM = 1

# 100 ms per frame, like the Pi. 800 code bytes + headers fits one modem send.
SAMPLES_PER_FRAME = 1600


def duration_s(samples: list[int]) -> float:
    return len(samples) / SAMPLE_RATE


# ---- wire -------------------------------------------------------------------

def audio_payload(sequence: int, samples: list[int], coder: Adpcm) -> bytes:
    """Payload of one AUDIO_CHUNK or PLAY_AUDIO frame: seq u16 LE, codec, chunk."""
    return (sequence & 0xFFFF).to_bytes(2, "little") + bytes([CODEC_ADPCM]) + coder.encode_chunk(samples)


def decode_audio_payload(payload: bytes) -> tuple[int, list[int]]:
    """(sequence number, samples) from an AUDIO_CHUNK or PLAY_AUDIO payload.

    Raises ValueError on a payload too short or of an unknown codec.
    """
    if len(payload) < 3:
        raise ValueError("audio payload shorter than its header")
    sequence = int.from_bytes(payload[0:2], "little")
    codec, body = payload[2], payload[3:]
    if codec == CODEC_ADPCM:
        return sequence, Adpcm().decode_chunk(body)
    if codec == CODEC_PCM16:
        return sequence, pcm_from_bytes(body[: len(body) & ~1])
    raise ValueError(f"unknown codec {codec}")


def play_audio_frames(samples: list[int]) -> list[bytes]:
    """Split a whole reply into encoded PLAY_AUDIO frames of 100 ms each."""
    coder = Adpcm()
    frames = []
    for sequence, start in enumerate(range(0, len(samples), SAMPLES_PER_FRAME)):
        piece = samples[start:start + SAMPLES_PER_FRAME]
        if len(piece) % 2:
            piece = piece + [piece[-1]]     # the codec works in pairs
        frames.append(frame.encode(frame.PLAY_AUDIO, audio_payload(sequence, piece, coder)))
    return frames


# ---- bytes and files --------------------------------------------------------

def pcm_from_bytes(data: bytes) -> list[int]:
    """Little-endian 16-bit bytes -> samples."""
    samples = array.array("h")
    samples.frombytes(data)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tolist()


def pcm_to_bytes(samples: list[int]) -> bytes:
    data = array.array("h", samples)
    if sys.byteorder == "big":
        data.byteswap()
    return data.tobytes()


def read_wav(path: str) -> list[int]:
    """Read a 16 kHz mono 16-bit WAV. Anything else is an error, not a resample."""
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(
                f"{path}: need 16 kHz mono 16-bit, got {wav.getframerate()} Hz, "
                f"{wav.getnchannels()} channel(s), {8 * wav.getsampwidth()}-bit"
            )
        return pcm_from_bytes(wav.readframes(wav.getnframes()))


def write_wav(path: str, samples: list[int]) -> None:
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm_to_bytes(samples))
