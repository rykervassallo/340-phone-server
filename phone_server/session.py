"""One device connection, with no I/O in it.

`Session.receive(bytes)` takes whatever arrived and returns the bytes to send
back. The TCP/TLS listener and the serial-cable driver in server.py are thin
loops around that, and the tests drive it directly.

It does authentication, ping, and collecting audio: the chunks between
UTTERANCE_START and UTTERANCE_END are decoded and gathered into one
`Utterance`, which the driver picks up with `take_utterances()` and hands to
the STT -> agent -> TTS pipeline. `utterance_starts` counts button presses,
so the driver can stop a reply the person has just talked over.

It also keeps track of the phone's native calls from the EVENT frames the
device sends (ring, caller, call_begin, call_end, result): `call` is what is
known right now, and `take_events()` hands each event to the driver once.
"""

from __future__ import annotations

import hmac
import json
import logging
import time
from dataclasses import dataclass

from . import audio, frame
from .frame import Frame
from .pipeline import Utterance

# Longest recording accepted, in seconds. A stuck button must not be able to
# grow memory (or the transcription bill) without bound.
MAX_UTTERANCE_S = 60

# The modem repeats RING every few seconds while a call is coming in and says
# nothing reliable when the caller gives up. So "ringing" means "a RING was
# seen this recently".
RINGING_FOR_S = 8.0


@dataclass
class CallState:
    """The phone's native call, as far as the server can tell."""

    active: bool = False                # connected, people are talking
    last_ring: float | None = None      # time.monotonic() of the latest RING
    caller: str | None = None           # number of the call that is ringing / was answered

    @property
    def ringing(self) -> bool:
        return (not self.active and self.last_ring is not None
                and time.monotonic() - self.last_ring < RINGING_FOR_S)

log = logging.getLogger("phone.session")


class Session:
    def __init__(self, token: str, peer: str = "?") -> None:
        self._token = token
        self.peer = peer
        self._decoder = frame.Decoder()
        self.authenticated = False
        self.device: str | None = None
        self.closed = False         # set when the transport should hang up
        self.pings = 0

        self.utterance_starts = 0               # button presses seen
        self._header: dict | None = None        # UTTERANCE_START JSON while recording
        self._samples: list[int] = []
        self._chunks = 0
        self._next_sequence = 0
        self._finished: list[Utterance] = []

        self.call = CallState()
        self._events: list[dict] = []

    def receive(self, data: bytes) -> bytes:
        out = bytearray()
        for received in self._decoder.feed(data):
            if self.closed:
                break
            out += self._on_frame(received)
        return bytes(out)

    def take_utterances(self) -> list[Utterance]:
        """Recordings completed since the last call."""
        finished, self._finished = self._finished, []
        return finished

    def take_events(self) -> list[dict]:
        """EVENT frames received since the last call, oldest first."""
        events, self._events = self._events, []
        return events

    @property
    def decode_errors(self) -> tuple[int, int]:
        return self._decoder.errors, self._decoder.skipped

    def _on_frame(self, received: Frame) -> bytes:
        if received.type == frame.HELLO:
            return self._on_hello(received.payload)

        # Nothing is honoured before a valid Hello: not even a ping, so an
        # unauthenticated peer learns nothing and costs nothing.
        if not self.authenticated:
            log.warning("%s: %s before Hello, closing", self.peer, received.name)
            self.closed = True
            return b""

        if received.type == frame.PING:
            self.pings += 1
            nonce = int.from_bytes(received.payload[:4], "little")
            log.info("%s: ping %d (nonce %d)", self.device, self.pings, nonce)
            return frame.encode(frame.PONG, received.payload)

        if received.type == frame.UTTERANCE_START:
            self._on_utterance_start(received.payload)
        elif received.type == frame.AUDIO_CHUNK:
            self._on_audio_chunk(received.payload)
        elif received.type == frame.UTTERANCE_END:
            self._on_utterance_end(received.payload)
        elif received.type == frame.EVENT:
            self._on_event(received.payload)
        else:
            log.info("%s: %s, %d bytes (not handled yet)", self.device, received.name, len(received.payload))
        return b""

    def _on_utterance_start(self, payload: bytes) -> None:
        try:
            header = json.loads(payload)
            if not isinstance(header, dict):
                raise ValueError
        except ValueError:
            log.warning("%s: malformed UTTERANCE_START, recording anyway", self.device)
            header = {}
        self.utterance_starts += 1
        self._header = header
        self._samples = []
        self._chunks = 0
        self._next_sequence = 0
        log.info("%s: utterance %s started (device was %s)", self.device,
                 header.get("session", "?"), header.get("state", "?"))

    def _on_audio_chunk(self, payload: bytes) -> None:
        if self._header is None:
            return      # no recording open: a stray chunk, or the tail of one we dropped
        try:
            sequence, samples = audio.decode_audio_payload(payload)
        except ValueError as error:
            log.warning("%s: bad audio chunk: %s", self.device, error)
            return
        if sequence != self._next_sequence:
            # Each chunk carries its own codec state, so a gap costs only the
            # missing audio, not what follows it.
            log.warning("%s: audio chunk %d arrived, expected %d", self.device, sequence, self._next_sequence)
        self._next_sequence = (sequence + 1) & 0xFFFF
        self._chunks += 1
        if len(self._samples) < MAX_UTTERANCE_S * audio.SAMPLE_RATE:
            self._samples += samples

    def _on_utterance_end(self, payload: bytes) -> None:
        if self._header is None:
            return
        sent = int.from_bytes(payload[:2], "little") if len(payload) >= 2 else self._chunks
        if sent != self._chunks:
            log.warning("%s: device sent %d chunks, %d arrived", self.device, sent, self._chunks)
        log.info("%s: utterance %s ended: %d chunks, %.1f s", self.device,
                 self._header.get("session", "?"), self._chunks, audio.duration_s(self._samples))
        # What the agent should know about calls, next to what the device
        # put in the header itself. The device's own "in_call" wins if set.
        self._header.setdefault("in_call", self.call.active)
        self._header["ringing"] = self.call.ringing
        self._header["caller"] = self.call.caller if (self.call.ringing or self.call.active) else None
        self._finished.append(Utterance(samples=self._samples, device=self._header))
        self._header = None
        self._samples = []

    def _on_event(self, payload: bytes) -> None:
        try:
            event = json.loads(payload)
            if not isinstance(event, dict) or not isinstance(event.get("event"), str):
                raise ValueError
        except ValueError:
            log.warning("%s: malformed EVENT, ignored", self.device)
            return

        name = event["event"]
        call = self.call
        if name == "ring":
            call.last_ring = time.monotonic()
        elif name == "caller":
            call.last_ring = time.monotonic()
            call.caller = str(event.get("number") or "") or None
        elif name == "call_begin":
            call.active, call.last_ring = True, None
        elif name == "call_end":
            self.call = CallState()
        log.info("%s: event %s", self.device, {key: value for key, value in event.items() if key != "text"})
        self._events.append(event)

    def _on_hello(self, payload: bytes) -> bytes:
        try:
            hello = json.loads(payload)
            token = str(hello["token"])
            device = str(hello["device"])
        except (ValueError, KeyError, TypeError):
            log.warning("%s: malformed Hello, closing", self.peer)
            self.closed = True
            return b""

        if not hmac.compare_digest(token.encode(), self._token.encode()):
            log.warning("%s: bad token from device %r, closing", self.peer, device)
            self.closed = True
            return b""

        self.authenticated = True
        self.device = device
        log.info("%s: hello from %r (fw %s, proto %s)", self.peer, device, hello.get("fw"), hello.get("proto"))
        return frame.encode(frame.HELLO_ACK)
