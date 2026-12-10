"""The voice path with fake stages: no model download, no API call, no `say`.

tests/test_live.py does the same thing with the real stages.
"""

import asyncio
import json
import math
import time

from phone_server import audio, frame, server
from phone_server.mac_client import Device
from phone_server.pipeline import Pipeline, Utterance
from phone_server.pipeline.agent import EchoAgent, Turn
from phone_server.pipeline.tts import speakable
from phone_server.server import start_server
from phone_server.session import Session

TOKEN = "test-token"


def tone(seconds, hz=400):
    return [int(math.sin(n * hz / audio.SAMPLE_RATE * math.tau) * 8000) for n in range(int(seconds * audio.SAMPLE_RATE))]


class FakeSTT:
    def __init__(self, text="turn it up"):
        self.text, self.heard = text, []

    def transcribe(self, samples):
        self.heard.append(samples)
        return self.text


class FakeTTS:
    def __init__(self, seconds=0.35):
        self.seconds, self.spoken = seconds, []

    def synthesize(self, text):
        self.spoken.append(text)
        return tone(self.seconds, 800)


class VolumeAgent:
    """Stands in for an agent that used a tool."""

    def respond(self, transcript, turn: Turn, history):
        turn.controls.append({"cmd": "volume", "level": 200})
        history.append(transcript)
        return f"Okay ({len(history)})"


def authenticated_session():
    session = Session(TOKEN)
    session.receive(frame.encode(frame.HELLO, json.dumps({"device": "d", "token": TOKEN}).encode()))
    return session


def utterance_frames(samples, session_number=1):
    from phone_server.adpcm import Adpcm

    header = {"session": session_number, "state": "idle", "in_call": False, "rate": 16000, "codec": "adpcm", "gps": None}
    out, coder, count = [frame.encode(frame.UTTERANCE_START, json.dumps(header).encode())], Adpcm(), 0
    for start in range(0, len(samples), audio.SAMPLES_PER_FRAME):
        out.append(frame.encode(frame.AUDIO_CHUNK, audio.audio_payload(count, samples[start:start + 1600], coder)))
        count += 1
    out.append(frame.encode(frame.UTTERANCE_END, count.to_bytes(2, "little")))
    return out


def test_session_collects_an_utterance():
    session = authenticated_session()
    samples = tone(0.25)
    frames = utterance_frames(samples)
    # Delivered in awkward pieces, like a real socket.
    data = b"".join(frames)
    for start in range(0, len(data), 333):
        assert session.receive(data[start:start + 333]) == b""
    (utterance,) = session.take_utterances()
    assert session.take_utterances() == [] and session.utterance_starts == 1
    assert len(utterance.samples) == len(samples)
    assert utterance.device["state"] == "idle"
    # Lossy codec, but close: the tone is still there.
    error = max(abs(a - b) for a, b in zip(samples[200:], utterance.samples[200:]))
    assert error < 1500


def test_session_survives_a_lost_chunk_and_stray_frames():
    session = authenticated_session()
    session.receive(frame.encode(frame.UTTERANCE_END, b"\x01\0"))       # no recording open
    session.receive(frame.encode(frame.AUDIO_CHUNK, b"\0\0\x09junk"))    # ditto
    frames = utterance_frames(tone(0.3))
    del frames[2]                                                       # lose the second chunk
    session.receive(b"".join(frames))
    (utterance,) = session.take_utterances()
    assert len(utterance.samples) == 3200 and not session.closed


def test_pipeline_runs_three_stages_and_keeps_history():
    stt, tts = FakeSTT(), FakeTTS()
    pipeline = Pipeline(stt, VolumeAgent(), tts)
    first = pipeline.respond("d", Utterance(tone(0.2)))
    second = pipeline.respond("d", Utterance(tone(0.2)))
    other = pipeline.respond("someone-else", Utterance(tone(0.2)))
    assert first.transcript == "turn it up" and first.text == "Okay (1)"
    assert first.controls == [{"cmd": "volume", "level": 200}]
    assert second.text == "Okay (2)" and other.text == "Okay (1)"
    assert tts.spoken == ["Okay (1)", "Okay (2)", "Okay (1)"] and len(first.samples) == 5600


def test_pipeline_does_not_call_the_agent_for_silence():
    class NoAgent:
        def respond(self, *args):
            raise AssertionError("agent called for an empty transcript")

    reply = Pipeline(FakeSTT(""), NoAgent(), FakeTTS()).respond("d", Utterance([0] * 1600))
    assert reply.samples == [] and reply.controls[0]["cmd"] == "beep"


def test_speakable_strips_markup():
    assert speakable("**Sure** - it's `3`\n\n# pm") == "Sure - it's 3 pm"


def run_exchange(pipeline, seconds_of_reply=None, monkeypatch=None):
    async def scenario():
        listener = await start_server("127.0.0.1", 0, TOKEN, pipeline=pipeline)
        port = listener.sockets[0].getsockname()[1]
        async with listener:
            device = await Device.connect("127.0.0.1", port, TOKEN)
            await device.send_utterance(tone(0.5))
            started = time.perf_counter()
            heard = await device.hear_reply(timeout=10)
            elapsed = time.perf_counter() - started
            await device.close()
            return heard, elapsed

    return asyncio.run(scenario())


def test_end_to_end_reply_over_tcp():
    stt, tts = FakeSTT("hello there"), FakeTTS()
    heard, _ = run_exchange(Pipeline(stt, EchoAgent(), tts))
    assert tts.spoken == ["You said: hello there"]
    assert len(stt.heard[0]) == 8000
    assert len(heard.samples) == 5600 and heard.controls == []


def test_end_to_end_controls_come_before_done():
    heard, _ = run_exchange(Pipeline(FakeSTT(), VolumeAgent(), FakeTTS()))
    assert heard.controls == [{"cmd": "volume", "level": 200}]


def test_no_pipeline_still_says_done():
    heard, _ = run_exchange(None)
    assert heard.samples == [] and heard.controls == []


def test_pipeline_crash_beeps_instead_of_hanging():
    class Broken:
        def transcribe(self, samples):
            raise RuntimeError("boom")

    heard, _ = run_exchange(Pipeline(Broken(), EchoAgent(), FakeTTS()))
    assert heard.samples == [] and heard.controls[0]["cmd"] == "beep"


def test_reply_audio_is_paced_at_real_time():
    """2.0 s of speech with 1.0 s of lead must take about 0.9 s to send:
    never the whole reply at once (the device's ring holds 2 s)."""
    heard, elapsed = run_exchange(Pipeline(FakeSTT(), EchoAgent(), FakeTTS(seconds=2.0)))
    assert len(heard.samples) == 32000
    lead = server.PLAYBACK_LEAD_S
    assert 2.0 - lead - 0.25 < elapsed < 2.0 - lead + 0.6, elapsed
    assert lead <= 1.5


def test_pressing_the_button_again_stops_the_reply():
    async def scenario():
        listener = await start_server("127.0.0.1", 0, TOKEN, pipeline=Pipeline(FakeSTT(), EchoAgent(), FakeTTS(seconds=5.0)))
        port = listener.sockets[0].getsockname()[1]
        async with listener:
            device = await Device.connect("127.0.0.1", port, TOKEN)
            await device.send_utterance(tone(0.3))
            await asyncio.sleep(0.5)                    # reply is now streaming
            await device.send_utterance(tone(0.3))      # barge in
            heard = await device.hear_reply(timeout=15)
            await device.close()
            return heard

    heard = asyncio.run(scenario())
    # Some of the first reply, then all 5 s of the second; never both in full.
    assert 80000 <= len(heard.samples) < 160000
