"""The voice pipeline: audio sample -> text -> action -> audio.

    utterance (samples) --stt--> transcript --agent--> reply text + device commands --tts--> samples

Three stages behind three small interfaces (stt.Transcriber, agent.Agent,
tts.Synthesizer), kept separate on purpose: the transcript and the reply are
both plain text that gets logged, so when the phone does something odd it is
clear which stage went wrong.

`Pipeline.respond` is blocking and takes seconds. The server runs it in a
worker thread; nothing in here knows about sockets or frames.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from ..audio import duration_s
from .agent import Agent, Turn
from .stt import Transcriber
from .tts import Synthesizer

log = logging.getLogger("phone.pipeline")

# A pause this long starts a fresh conversation: "what about tomorrow?" five
# minutes later is a follow-up, the next morning it is not. Also bounds how
# much history (and cost) one device can accumulate.
CONVERSATION_IDLE_S = 300


@dataclass
class Utterance:
    """One press of the button, as the server received it."""

    samples: list[int]
    # The JSON the device sent in UTTERANCE_START.
    device: dict = field(default_factory=dict)


@dataclass
class Reply:
    transcript: str = ""
    text: str = ""
    samples: list[int] = field(default_factory=list)
    # CONTROL commands for the device, to be sent before the audio.
    controls: list[dict] = field(default_factory=list)
    # Seconds spent in each stage.
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Conversation:
    """What the agent remembers for one device."""

    history: list[dict] = field(default_factory=list)
    last_used: float = 0.0


class Pipeline:
    def __init__(self, transcriber: Transcriber, agent: Agent, synthesizer: Synthesizer) -> None:
        self._transcriber = transcriber
        self._agent = agent
        self._synthesizer = synthesizer
        self._conversations: dict[str, Conversation] = {}
        # One utterance at a time: the Whisper model is not safe to share
        # between threads, and one phone does not need more.
        self._lock = threading.Lock()

    def _conversation(self, device_id: str) -> Conversation:
        now = time.monotonic()
        conversation = self._conversations.get(device_id)
        if conversation is None or now - conversation.last_used > CONVERSATION_IDLE_S:
            conversation = self._conversations[device_id] = Conversation()
        conversation.last_used = now
        return conversation

    def respond(self, device_id: str, utterance: Utterance) -> Reply:
        with self._lock:
            return self._respond(device_id, utterance)

    def speak(self, text: str) -> list[int]:
        """Text to speech on its own, for things the server says unasked
        ("Call from Mom"). Blocking, like `respond`."""
        return self._synthesizer.synthesize(text)

    def _respond(self, device_id: str, utterance: Utterance) -> Reply:
        reply = Reply()

        started = time.perf_counter()
        reply.transcript = self._transcriber.transcribe(utterance.samples)
        reply.timings["stt"] = time.perf_counter() - started
        log.info("%s: heard (%.1f s of audio): %r", device_id, duration_s(utterance.samples), reply.transcript)

        if not reply.transcript:
            # Silence or noise. Do not spend an agent call on it; a low beep
            # tells the person nothing was understood.
            reply.controls.append({"cmd": "beep", "hz": 330, "ms": 150})
            return reply

        turn = Turn(device=utterance.device)
        started = time.perf_counter()
        reply.text = self._agent.respond(reply.transcript, turn, self._conversation(device_id).history)
        reply.timings["agent"] = time.perf_counter() - started
        reply.controls = turn.controls
        log.info("%s: reply: %r%s", device_id, reply.text,
                 f" controls: {reply.controls}" if reply.controls else "")

        started = time.perf_counter()
        reply.samples = self._synthesizer.synthesize(reply.text) if reply.text else []
        reply.timings["tts"] = time.perf_counter() - started

        log.info("%s: stt %.2f s, agent %.2f s, tts %.2f s -> %.1f s of speech", device_id,
                 reply.timings["stt"], reply.timings["agent"], reply.timings["tts"], duration_s(reply.samples))
        return reply
