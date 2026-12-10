"""The real stages, end to end. Off by default because they are slow, need a
Mac, download the Whisper model the first time, and (the Claude one) cost
money.

    PHONE_LIVE=1 uv run pytest tests/test_live.py -s            # say -> Whisper -> echo -> say
    PHONE_LIVE=claude uv run pytest tests/test_live.py -s       # ... and through Claude

`say` plays the part of the person: it speaks a sentence, the audio goes
through the ADPCM codec and the wire protocol exactly as the Pi would send
it, and the reply audio is transcribed again to check what came back.
"""

import asyncio
import os
import re

import pytest

from phone_server import audio
from phone_server.mac_client import Device
from phone_server.pipeline import Pipeline
from phone_server.server import start_server

LIVE = os.environ.get("PHONE_LIVE", "")
pytestmark = pytest.mark.skipif(not LIVE, reason="set PHONE_LIVE=1 (or PHONE_LIVE=claude)")

TOKEN = "live-test-token"


@pytest.fixture(scope="module")
def stages():
    from phone_server.pipeline.stt import WhisperTranscriber
    from phone_server.pipeline.tts import SayTTS

    return WhisperTranscriber("base.en"), SayTTS()


def words(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).split()


def converse(pipeline, tts, questions):
    async def scenario():
        listener = await start_server("127.0.0.1", 0, TOKEN, pipeline=pipeline)
        port = listener.sockets[0].getsockname()[1]
        async with listener:
            device = await Device.connect("127.0.0.1", port, TOKEN)
            replies = []
            for question in questions:
                await device.send_utterance(tts.synthesize(question))
                replies.append(await device.hear_reply(timeout=120))
            await device.close()
            return replies

    return asyncio.run(scenario())


def test_say_whisper_echo_say(stages):
    stt, tts = stages
    from phone_server.pipeline.agent import EchoAgent

    (heard,) = converse(Pipeline(stt, EchoAgent(), tts), tts, ["The quick brown fox jumps over the lazy dog."])
    back = stt.transcribe(heard.samples)
    print(f"\n  reply audio: {audio.duration_s(heard.samples):.1f} s, transcribed back as {back!r}")
    assert {"you", "said", "quick", "brown", "fox", "lazy", "dog"} <= set(words(back))


@pytest.mark.skipif(LIVE != "claude", reason="set PHONE_LIVE=claude")
def test_claude_answers_remembers_and_uses_a_tool(stages):
    stt, tts = stages
    from phone_server.pipeline.agent import ClaudeAgent

    replies = converse(Pipeline(stt, ClaudeAgent(), tts), tts, [
        "What is seven times six?",
        "Now add eight to that.",
        "Please set the volume to seventy five percent.",
    ])
    texts = [stt.transcribe(reply.samples) for reply in replies]
    for text, reply in zip(texts, replies):
        print(f"\n  {audio.duration_s(reply.samples):.1f} s, first audio after {reply.first_audio_s:.1f} s: {text!r} {reply.controls}")
    assert {"42", "fortytwo"} & set(words(texts[0].replace("-", "")))
    assert {"50", "fifty"} & set(words(texts[1]))               # needs the first answer: history works
    assert replies[2].controls == [{"cmd": "volume", "level": 192}]
