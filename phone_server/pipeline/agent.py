"""Stage 2: text to action (and a spoken reply).

`Agent` is the interface: the transcript and what the device reported go in,
the words to speak come out, and anything the device should do is appended
to `turn.controls` along the way.

`ClaudeAgent` is the real one: Claude with tools, driven by the Anthropic
SDK's tool runner (the SDK calls the model, runs whichever tool functions it
asks for, feeds the results back, and repeats until there is a final
answer). Adding a capability to the phone means adding one decorated
function to `_tools` below.

`EchoAgent` repeats the transcript back. No network and no cost; for tests
and for checking the audio path on its own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from ..contacts import Contacts

log = logging.getLogger("phone.agent")


@dataclass
class Turn:
    """One utterance's worth of context, shared with the tools."""

    # What the device said about itself in UTTERANCE_START: state, in_call,
    # volume (0..256), gps ({"lat", "lon", "age_s"} or None), ... plus what the server knows
    # about calls: ringing (bool) and caller (number or None).
    device: dict = field(default_factory=dict)
    # CONTROL commands to send to the device, in order, before the audio.
    controls: list[dict] = field(default_factory=list)


class Agent(Protocol):
    def respond(self, transcript: str, turn: Turn, history: list[dict]) -> str:
        """Returns the text to speak. Appends this exchange to `history`."""
        ...


class EchoAgent:
    def respond(self, transcript: str, turn: Turn, history: list[dict]) -> str:
        return f"You said: {transcript}"


SYSTEM_PROMPT = """\
You are the assistant inside a screenless phone: a small handheld device with \
one button, a microphone and a speaker, and no display. The person holds the \
button, speaks, and releases it. Their speech is transcribed and given to you; \
your reply is converted to speech and played through the speaker.

Because everything you write is heard and never seen:
- Write the way a person talks. Plain sentences only: no lists, headings, \
markdown, emoji, or anything else that only makes sense on a screen.
- Keep it short. One to three sentences answers most things. Someone \
listening cannot skim, so give the answer first and add detail only if they \
ask for it.
- Say numbers, times and units the way they are spoken aloud.

The transcript comes from speech recognition and can contain mistakes, \
especially with names and short words. If a sensible reading is obvious, go \
with it. If you cannot tell what was meant, say so briefly and ask them to \
repeat it.

Each message starts with a device_context block the device filled in (local \
time, what the device was doing, whether a call is ringing or in progress, \
location if it has a fix). Use it when it is relevant and do not read it back.

You can act through your tools. When the person asks for something a tool \
does, use the tool and then confirm in a few words. If they ask for something \
you have no tool for, such as sending a text message, say plainly that you \
cannot do that yet; do not pretend it happened.

The phone makes ordinary phone calls. Place a call only when the person \
clearly asks for one, and only to the contact or number they named. A saved \
contact can be dialled straight away. A number the person spoke digit by \
digit may have been misheard: read it back and dial only once they confirm. \
If a name could be more than one contact, ask which. Starting a call does not mean it connected: say you are \
calling, not that they answered. While a call is in progress the person on \
the other end cannot hear you, and cannot hear the person while the button \
is held, so keep replies during a call very short.\
"""

REFUSED = "Sorry, I can't help with that."
UNREACHABLE = "Sorry, I couldn't reach the assistant just now. Please try again."


class ClaudeAgent:
    """Claude through the tool runner.

    Credentials come from the environment (ANTHROPIC_API_KEY, or an
    `ant auth login` profile); nothing is passed in here.

    `effort` trades reply quality against latency and cost. Voice wants fast
    answers, and "low" handles everyday requests well; raise it if the agent
    starts fumbling multi-step tasks.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", web_search: bool = False,
                 contacts: Contacts | None = None) -> None:
        import anthropic

        self._contacts = contacts or Contacts()

        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self._model = model
        self._effort = effort
        self._web_search = web_search

    def respond(self, transcript: str, turn: Turn, history: list[dict]) -> str:
        """Run one exchange. `history` is extended in place.

        History is kept as plain text turns and only ever appended to, and
        the system prompt and tool list never change between requests. That
        keeps the conversation prefix byte-identical from one request to the
        next, which the API's prompt cache (and its checks on replayed
        history) depend on. Per-turn facts therefore go in the user message,
        never in the system prompt.
        """
        anthropic = self._anthropic
        user_message = {"role": "user", "content": _user_text(transcript, turn, self._contacts)}

        try:
            runner = self._client.beta.messages.tool_runner(
                model=self._model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=self._tools(turn),
                messages=history + [user_message],
                output_config={"effort": self._effort},
                # If a safety classifier declines the request, let the API
                # retry it on its default fallback model inside the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            final = runner.until_done()
        except anthropic.RateLimitError:
            log.warning("rate limited")
            return UNREACHABLE
        except anthropic.APIStatusError as error:
            log.error("API error %s: %s", error.status_code, error.message)
            return UNREACHABLE
        except anthropic.APIConnectionError as error:
            log.error("cannot reach the API: %s", error)
            return UNREACHABLE

        if final.stop_reason == "refusal":
            reply = REFUSED
        else:
            reply = " ".join(block.text.strip() for block in final.content if block.type == "text").strip()
            if final.stop_reason == "max_tokens":
                log.warning("reply was cut off at max_tokens")

        usage = final.usage
        log.info("model %s, stop %s, tokens in %s (cached %s) out %s",
                 final.model, final.stop_reason, usage.input_tokens,
                 usage.cache_read_input_tokens, usage.output_tokens)

        history.append(user_message)
        history.append({"role": "assistant", "content": reply or "(no reply)"})
        return reply

    def _tools(self, turn: Turn) -> list:
        """The agent's tools. Each is an ordinary function: the docstring is
        what the model reads to decide when to call it, and the type hints
        become the argument schema.

        They are built per turn so they can close over `turn`, but their
        names, descriptions and schemas are the same every time.
        """
        from anthropic import beta_tool

        contacts = self._contacts

        @beta_tool
        def make_call(to: str) -> str:
            """Place a phone call from the phone.

            Call this when the person asks to call or phone someone. The
            call is only started here; whether the other side answers is
            not known yet, so tell the person you are calling, not that it
            connected.

            Args:
                to: Who to call: the name of a saved contact exactly as
                    the person said it, or a phone number with all its
                    digits (a leading + and country code are fine).
            """
            return place_call(turn, contacts, to)

        @beta_tool
        def answer_call() -> str:
            """Answer the incoming call that is ringing on the phone. Call
            this when the person says to answer or pick up.
            """
            if not turn.device.get("ringing"):
                return "No incoming call is ringing right now, so nothing was answered."
            turn.controls.append({"cmd": "answer"})
            return f"Answering the call from {contacts.describe_caller(turn.device.get('caller'))}."

        @beta_tool
        def hang_up() -> str:
            """End the current phone call, stop a call that is still
            ringing out, or decline an incoming call. Call this when the
            person says to hang up, end the call, cancel it, or decline.
            """
            turn.controls.append({"cmd": "hangup"})
            return "Hang-up sent to the phone."

        @beta_tool
        def list_contacts() -> str:
            """List the names of the saved contacts that can be called.
            Call this when the person asks who they can call, or when a
            name they said does not match and you need to see what is
            saved.
            """
            names = contacts.names()
            return "Saved contacts: " + ", ".join(names) + "." if names else "There are no saved contacts."

        @beta_tool
        def set_volume(percent: int) -> str:
            """Set the phone's speaker volume.

            Call this when the person asks for it to be louder, quieter,
            muted, unmuted, or set to a specific level. The change applies
            to this reply and everything after it, until the phone is
            switched off.

            The current volume is in device_context. For "louder" or
            "quieter" with no amount, move it by about 20 from there; for
            "a little", about 10; "much" or "a lot", about 40. For "mute"
            use 0, and remember that at 0 the person cannot hear your
            reply either. To unmute, go back to about 60 unless they name
            a level.

            Args:
                percent: Volume from 0 (silent) to 100 (maximum).
            """
            percent = max(0, min(100, percent))
            turn.controls.append({"cmd": "volume", "level": volume_level(percent)})
            # Later tool calls in this turn (and get_device_status) see the new value.
            turn.device["volume"] = volume_level(percent)
            return f"Volume set to {percent} percent."

        @beta_tool
        def get_device_status() -> str:
            """Report what the phone itself knows: what it was doing when the
            button was pressed (idle, playing audio, waiting for a reply),
            whether a call is in progress, and its GPS position if it has a
            fix. Call this for questions about the device or about where the
            person is.
            """
            device = turn.device
            parts = [f"state: {device.get('state', 'unknown')}", f"in a call: {bool(device.get('in_call'))}"]
            if isinstance(device.get("volume"), int):
                parts.append(f"speaker volume: {volume_percent(device['volume'])} percent")
            if device.get("ringing"):
                parts.append(f"incoming call ringing from {contacts.describe_caller(device.get('caller'))}")
            gps = device.get("gps")
            if gps:
                parts.append(f"location: latitude {gps.get('lat')}, longitude {gps.get('lon')}, "
                             f"measured {gps.get('age_s')} seconds ago")
            else:
                parts.append("location: no GPS fix")
            return "; ".join(parts)

        tools: list = [make_call, answer_call, hang_up, list_contacts, set_volume, get_device_status]
        if self._web_search:
            # Runs on Anthropic's servers; nothing to implement here.
            tools.append({"type": "web_search_20260209", "name": "web_search", "max_uses": 3})
        return tools


# The device scales every sample by level / 256. Loudness as people hear it
# is far from linear in that: half the amplitude (level 128) still sounds
# nearly as loud. A square law is the usual simple fix, so that "50 percent"
# sounds like about half: level = 256 * (percent / 100) ** 2.

def volume_level(percent: int) -> int:
    """What the person calls 0..100 percent -> the device's 0..256."""
    percent = max(0, min(100, percent))
    level = round(256 * (percent / 100) ** 2)
    # Anything above silent must stay audible: never round a non-zero request down to 0.
    return max(level, 1) if percent > 0 else 0


def volume_percent(level: int) -> int:
    """The device's 0..256 -> percent, the inverse of `volume_level`."""
    level = max(0, min(256, level))
    return round(100 * (level / 256) ** 0.5)


def place_call(turn: Turn, contacts: Contacts, to: str) -> str:
    """The body of the make_call tool: decide what to dial and queue the
    `dial` command. Returns what the model is told. Kept outside the class
    so it can be tested without the SDK.
    """
    if turn.device.get("in_call"):
        return "A call is already in progress. Nothing was dialled; hang up first."
    if any(command.get("cmd") == "dial" for command in turn.controls):
        return "A call is already being placed. Nothing more was dialled."

    resolved = contacts.resolve(to)
    if resolved is None:
        names = contacts.names()
        known = "Saved contacts: " + ", ".join(names) + "." if names else "There are no saved contacts."
        return f"{to!r} is not a saved contact and is not a phone number. Nothing was dialled. {known}"

    label, number = resolved
    turn.controls.append({"cmd": "dial", "number": number})
    return f"Dialling {label}. Not connected yet; the phone reports that separately."


def _user_text(transcript: str, turn: Turn, contacts: Contacts | None = None) -> str:
    now = datetime.now().astimezone()
    context = [f"local time: {now.strftime('%A %B %-d %Y, %-I:%M %p %Z')}",
               f"device state: {turn.device.get('state', 'unknown')}"]
    if isinstance(turn.device.get("volume"), int):
        context.append(f"speaker volume: {volume_percent(turn.device['volume'])} percent")
    if turn.device.get("in_call"):
        context.append("phone call: in progress")
    elif turn.device.get("ringing"):
        caller = (contacts or Contacts()).describe_caller(turn.device.get("caller"))
        context.append(f"phone call: incoming call ringing, from {caller}")
    gps = turn.device.get("gps")
    if gps:
        context.append(f"location: {gps.get('lat')}, {gps.get('lon')}")
    return ("<device_context>\n" + "\n".join(context) + "\n</device_context>\n\n"
            "<transcript>\n" + transcript + "\n</transcript>")
