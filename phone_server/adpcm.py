"""IMA ADPCM, bit for bit the same as rusty/src/phone/codec/adpcm.rs.

16-bit samples become 4-bit codes (16 kHz mono = 8 KB/s). Audio travels in
self-contained chunks:

    predictor i16 LE | step index u8 | 0 | codes, two per byte, first sample low nibble

The 4-byte state header lets any chunk be decoded without the ones before it.
`tests/test_adpcm.py` and the Pi's host tests assert the same golden bytes,
so the two implementations cannot drift apart silently.

Samples are plain lists of ints. Pure Python manages about a million samples
a second, which is 60 times faster than real time.
"""

from __future__ import annotations

STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
    253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
    3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
    11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
)

# How the step index moves for each 3-bit magnitude.
INDEX_TABLE = (-1, -1, -1, -1, 2, 4, 6, 8)

CHUNK_HEADER_BYTES = 4


class Adpcm:
    """Encoder or decoder state: the predicted next sample and the step index."""

    def __init__(self) -> None:
        self.predictor = 0
        self.index = 0

    def _step(self, code: int) -> int:
        """Apply one 4-bit code; shared by encoder and decoder."""
        step = STEP_TABLE[self.index]

        # difference = (magnitude + 0.5) * step / 4, built from shifts
        difference = step >> 3
        if code & 4:
            difference += step
        if code & 2:
            difference += step >> 1
        if code & 1:
            difference += step >> 2

        predictor = self.predictor - difference if code & 8 else self.predictor + difference
        self.predictor = max(-32768, min(32767, predictor))
        self.index = max(0, min(88, self.index + INDEX_TABLE[code & 7]))
        return self.predictor

    def _encode_sample(self, sample: int) -> int:
        step = STEP_TABLE[self.index]
        difference = sample - self.predictor
        code = 0
        if difference < 0:
            code = 8
            difference = -difference
        if difference >= step:
            code |= 4
            difference -= step
        if difference >= step >> 1:
            code |= 2
            difference -= step >> 1
        if difference >= step >> 2:
            code |= 1
        self._step(code)
        return code

    def encode_chunk(self, samples: list[int]) -> bytes:
        """One self-contained chunk. An odd trailing sample is dropped."""
        out = bytearray(self.predictor.to_bytes(2, "little", signed=True))
        out += bytes([self.index, 0])
        for pair in range(len(samples) // 2):
            low = self._encode_sample(samples[2 * pair])
            high = self._encode_sample(samples[2 * pair + 1])
            out.append(low | (high << 4))
        return bytes(out)

    def decode_chunk(self, chunk: bytes) -> list[int]:
        """Decode one chunk, taking the state from its header.

        Raises ValueError if the header is missing or invalid.
        """
        if len(chunk) < CHUNK_HEADER_BYTES or chunk[2] > 88:
            raise ValueError("bad ADPCM chunk header")
        self.predictor = int.from_bytes(chunk[0:2], "little", signed=True)
        self.index = chunk[2]
        samples: list[int] = []
        for byte in chunk[CHUNK_HEADER_BYTES:]:
            samples.append(self._step(byte & 0x0F))
            samples.append(self._step(byte >> 4))
        return samples
