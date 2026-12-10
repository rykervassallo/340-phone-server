"""Native phone calls: contacts, the dial tool, call events from the device,
and what the server says aloud about them. Fake stages throughout, as in
test_pipeline.py.
"""

import asyncio
import json

import pytest

from phone_server import frame
from phone_server.contacts import Contacts, normalize_number, spoken_number
from phone_server.mac_client import Device
from phone_server.pipeline import Pipeline
from phone_server.pipeline.agent import Turn, _user_text, place_call
from phone_server.server import start_server
from phone_server.session import Session

from test_pipeline import TOKEN, FakeSTT, FakeTTS, authenticated_session, tone, utterance_frames

CONTACTS = Contacts({"Mom": "+1 (555) 123-4567", "Alex Chen": "555.987.6543"})


def event(**fields):
    return frame.encode(frame.EVENT, json.dumps(fields).encode())


# ---- contacts ----------------------------------------------------------------

def test_numbers_are_reduced_to_keypad_characters():
    assert normalize_number("+1 (555) 123-4567") == "+15551234567"
    assert normalize_number("555.987.6543") == "5559876543"
    assert normalize_number("911") == "911"


@pytest.mark.parametrize("bad", ["", "5", "mom", "555;AT+CFUN=0", "555\r\nATH", "+1+555", "1" * 21, "555,1234"])
def test_anything_else_is_not_a_number(bad):
    assert normalize_number(bad) is None


def test_numbers_are_spoken_digit_by_digit():
    assert spoken_number("+15551234567") == "5 5 5, 1 2 3, 4 5 6 7"
    assert spoken_number("911") == "9 1 1"


def test_contacts_resolve_names_and_numbers():
    assert CONTACTS.resolve("mom") == ("Mom", "+15551234567")
    assert CONTACTS.resolve("  alex   CHEN ") == ("Alex Chen", "5559876543")
    # A bare number is dialled as given; a known one is named.
    assert CONTACTS.resolve("555-000-1111") == ("5 5 5, 0 0 0, 1 1 1 1", "5550001111")
    assert CONTACTS.resolve("(555) 123-4567") == ("Mom", "5551234567")
    assert CONTACTS.resolve("the pizza place") is None


def test_callers_are_named_despite_country_code():
    assert CONTACTS.describe_caller("+15559876543") == "Alex Chen"
    assert CONTACTS.describe_caller("5551234567") == "Mom"
    assert CONTACTS.describe_caller("+15550001111") == "5 5 5, 0 0 0, 1 1 1 1"
    assert CONTACTS.describe_caller("") == CONTACTS.describe_caller(None) == "an unknown number"


def test_a_bad_contacts_file_is_refused():
    with pytest.raises(ValueError):
        Contacts({"Mom": "call her mobile"})


# ---- the dial tool -------------------------------------------------------------

def test_place_call_queues_a_dial_command():
    turn = Turn()
    assert place_call(turn, CONTACTS, "Mom").startswith("Dialling Mom.")
    assert turn.controls == [{"cmd": "dial", "number": "+15551234567"}]
    # Once per turn.
    assert "already being placed" in place_call(turn, CONTACTS, "Alex Chen")
    assert len(turn.controls) == 1


def test_place_call_refuses_what_it_cannot_dial():
    for who in ["the pizza place", "555;AT+CFUN=0", ""]:
        turn = Turn()
        assert "Nothing was dialled" in place_call(turn, CONTACTS, who)
        assert turn.controls == []

    turn = Turn(device={"in_call": True})
    assert "already in progress" in place_call(turn, CONTACTS, "Mom") and turn.controls == []


# ---- events from the device ------------------------------------------------------

def finished_header(session):
    for data in utterance_frames(tone(0.2)):
        session.receive(data)
    (utterance,) = session.take_utterances()
    return utterance.device


def test_session_tracks_a_call_from_events():
    session = authenticated_session()
    assert finished_header(session)["ringing"] is False

    session.receive(event(event="ring"))
    session.receive(event(event="caller", number="+15551234567"))
    header = finished_header(session)
    assert header["ringing"] is True and header["caller"] == "+15551234567"
    assert "incoming call ringing, from Mom" in _user_text("answer it", Turn(device=header), CONTACTS)

    session.receive(event(event="call_begin"))
    assert session.call.active and not session.call.ringing

    session.receive(event(event="call_end"))
    header = finished_header(session)
    assert header["ringing"] is False and header["caller"] is None and not session.call.active
    assert [e["event"] for e in session.take_events()] == ["ring", "caller", "call_begin", "call_end"]
    assert session.take_events() == []


def test_session_ignores_malformed_events_and_events_before_hello():
    session = authenticated_session()
    session.receive(frame.encode(frame.EVENT, b"not json"))
    session.receive(frame.encode(frame.EVENT, b"[1]"))
    assert session.take_events() == [] and not session.closed

    stranger = Session(TOKEN)
    stranger.receive(event(event="ring"))
    assert stranger.closed and stranger.take_events() == []


# ---- what the server says aloud ------------------------------------------------------

class DialAgent:
    def respond(self, transcript, turn, history):
        place_call(turn, CONTACTS, "Mom")
        return "Calling Mom."


def run(scenario_body, agent=None):
    tts = FakeTTS(seconds=0.2)

    async def scenario():
        pipeline = Pipeline(FakeSTT("call mom"), agent or DialAgent(), tts)
        listener = await start_server("127.0.0.1", 0, TOKEN, pipeline=pipeline, contacts=CONTACTS)
        port = listener.sockets[0].getsockname()[1]
        async with listener:
            device = await Device.connect("127.0.0.1", port, TOKEN)
            try:
                return await scenario_body(device)
            finally:
                await device.close()

    return asyncio.run(scenario()), tts


async def audio_frames_until_quiet(device, quiet_s=0.6):
    count = 0
    while True:
        try:
            received = await device._next_frame(timeout=quiet_s)
        except asyncio.TimeoutError:
            return count
        count += received.type == frame.PLAY_AUDIO


def test_an_incoming_call_is_announced_once():
    async def body(device):
        for _ in range(2):      # the modem repeats RING and the caller's number
            device._writer.write(event(event="ring") + event(event="caller", number="+15551234567"))
            await device._writer.drain()
            await asyncio.sleep(0.1)
        return await audio_frames_until_quiet(device)

    frames, tts = run(body)
    assert tts.spoken == ["Call from Mom."] and frames == 2


def test_the_next_call_is_announced_again():
    async def body(device):
        for number in ["+15551234567", "+15559876543"]:
            device._writer.write(event(event="caller", number=number))
            await device._writer.drain()
            await audio_frames_until_quiet(device)
            device._writer.write(event(event="call_end"))
            await device._writer.drain()

    _, tts = run(body)
    assert tts.spoken == ["Call from Mom.", "Call from Alex Chen."]


def test_dial_goes_out_and_a_failure_is_spoken():
    async def body(device):
        await device.send_utterance(tone(0.3))
        heard = await device.hear_reply(timeout=10)
        device._writer.write(event(event="result", cmd="dial", result="failed"))
        await device._writer.drain()
        return heard, await audio_frames_until_quiet(device)

    (heard, frames), tts = run(body)
    assert heard.controls == [{"cmd": "dial", "number": "+15551234567"}]
    assert tts.spoken == ["Calling Mom.", "The call could not be placed."] and frames == 2


def test_a_call_that_never_connects_is_spoken_and_a_normal_end_is_not():
    async def body(device):
        await device.send_utterance(tone(0.3))
        await device.hear_reply(timeout=10)
        device._writer.write(event(event="result", cmd="dial", result="ok") + event(event="call_end"))
        await device._writer.drain()
        await audio_frames_until_quiet(device)

        await device.send_utterance(tone(0.3))
        await device.hear_reply(timeout=10)
        device._writer.write(event(event="call_begin") + event(event="call_end"))
        await device._writer.drain()
        await audio_frames_until_quiet(device)

    _, tts = run(body)
    assert tts.spoken == ["Calling Mom.", "The call did not connect.", "Calling Mom."]


# ---- volume --------------------------------------------------------------------

def test_volume_percent_follows_loudness_not_amplitude():
    from phone_server.pipeline.agent import volume_level, volume_percent

    assert volume_level(100) == 256 and volume_level(0) == 0
    assert volume_level(50) == 64               # a quarter of the amplitude sounds like half
    assert volume_level(1) == 1                 # quiet, never silently muted
    assert volume_level(250) == 256 and volume_level(-5) == 0
    # What the device reports reads back as the percent that set it.
    for percent in range(0, 101, 5):
        assert abs(volume_percent(volume_level(percent)) - percent) <= 1
    assert volume_percent(255) == 100           # the firmware's default


def test_the_agent_is_told_the_current_volume():
    text = _user_text("louder", Turn(device={"state": "idle", "volume": 64}), CONTACTS)
    assert "speaker volume: 50 percent" in text
    # A device that does not report it (older firmware) is simply not mentioned.
    assert "volume" not in _user_text("louder", Turn(device={"state": "idle"}), CONTACTS)
