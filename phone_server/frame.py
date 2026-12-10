"""Wire framing. Must match rusty/src/phone/proto/frame.rs byte for byte.

    0xA5 | type u8 | len u16 LE | payload | crc16 LE

crc = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over type, len, payload.
The full frame-type table and payload layouts are in
rusty/src/voice-phone/PROJECT.md, section "Protocol".
"""

from __future__ import annotations

from dataclasses import dataclass

SYNC = 0xA5
MAX_PAYLOAD = 2000
OVERHEAD = 6

# device -> server
HELLO = 0x01
UTTERANCE_START = 0x02
AUDIO_CHUNK = 0x03
UTTERANCE_END = 0x04
EVENT = 0x05
PING = 0x06
# server -> device
HELLO_ACK = 0x10
PLAY_AUDIO = 0x11
CONTROL = 0x12
PONG = 0x13
DISPLAY = 0x14     # [first page][128 bytes per page]: a picture for the OLED
UPDATE_DATA = 0x15 # [offset u32 LE][bytes]: part of a new program for the device

NAMES = {
    HELLO: "HELLO", UTTERANCE_START: "UTTERANCE_START", AUDIO_CHUNK: "AUDIO_CHUNK",
    UTTERANCE_END: "UTTERANCE_END", EVENT: "EVENT", PING: "PING",
    HELLO_ACK: "HELLO_ACK", PLAY_AUDIO: "PLAY_AUDIO", CONTROL: "CONTROL", PONG: "PONG",
}


def crc16(data: bytes, seed: int = 0xFFFF) -> int:
    crc = seed
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def encode(frame_type: int, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload too long: {len(payload)} > {MAX_PAYLOAD}")
    body = bytes([frame_type]) + len(payload).to_bytes(2, "little") + payload
    return bytes([SYNC]) + body + crc16(body).to_bytes(2, "little")


@dataclass(frozen=True)
class Frame:
    type: int
    payload: bytes

    @property
    def name(self) -> str:
        return NAMES.get(self.type, f"0x{self.type:02x}")


class Decoder:
    """Feed it bytes in any size pieces; it returns the complete valid frames.

    A frame with a bad length or CRC is dropped and the decoder goes back to
    hunting for a sync byte, same as the Pi side.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.errors = 0     # frames dropped
        self.skipped = 0    # bytes discarded while hunting for sync

    def feed(self, data: bytes) -> list[Frame]:
        self._buffer += data
        frames: list[Frame] = []
        buffer = self._buffer
        while True:
            start = buffer.find(SYNC)
            if start < 0:
                self.skipped += len(buffer)
                buffer.clear()
                break
            if start:
                self.skipped += start
                del buffer[:start]
            if len(buffer) < 4:
                break
            length = int.from_bytes(buffer[2:4], "little")
            if length > MAX_PAYLOAD:
                # Matches the Pi: the sync, type and both length bytes are consumed.
                self.errors += 1
                del buffer[:4]
                continue
            total = OVERHEAD + length
            if len(buffer) < total:
                break
            body = bytes(buffer[1:4 + length])
            received = int.from_bytes(buffer[4 + length:total], "little")
            if crc16(body) == received:
                frames.append(Frame(body[0], body[3:]))
            else:
                self.errors += 1
            del buffer[:total]
        return frames
