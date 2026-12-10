"""Run the phone server.

    # plain TCP, full voice pipeline (Whisper -> Claude -> say)
    uv run python -m phone_server.server --token SECRET

    # same, but the agent just repeats what it heard (no API calls)
    uv run python -m phone_server.server --token SECRET --agent echo

    # no pipeline at all: Hello and ping only (first modem test)
    uv run python -m phone_server.server --token SECRET --agent none

    # TLS (what the phone uses for real)
    uv run python -m phone_server.server --token SECRET \
        --tls-cert certs/server.crt --tls-key certs/server.key

    # serial cable to the Pi (PhoneDebugUart / ServerPingDebugUart modes)
    uv run python -m phone_server.server --token SECRET --serial /dev/tty.usbserial-XXXX

    # microphone bring-up (Pi MODE = MicToServerModem): transcribe what the
    # Pi recorded, and play it on this Mac's speakers
    uv run python -m phone_server.server --token SECRET --agent echo --play

The token can also come from the PHONE_TOKEN environment variable. It must
equal DEVICE_TOKEN in rusty/src/phone/config.rs. The Claude agent reads its
API key from ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import ssl
import sys
import zlib
from typing import Awaitable, Callable

from . import audio, frame
from .contacts import Contacts
from .monitor import Monitor
from .pipeline import Pipeline, Reply, Utterance
from .session import Session

log = logging.getLogger("phone.server")

# How far ahead of real time reply audio is sent. The device's speaker ring
# holds 2 s and the modem drops data past a 64 KB backlog, so a whole reply
# cannot be sent at once; one second of lead rides out network jitter.
PLAYBACK_LEAD_S = 1.0
FRAME_S = audio.SAMPLES_PER_FRAME / audio.SAMPLE_RATE

Send = Callable[[bytes], Awaitable[None]]


def control(command: dict) -> bytes:
    return frame.encode(frame.CONTROL, json.dumps(command, separators=(",", ":")).encode())


class Responder:
    """Turns one connection's finished recordings into replies.

    Call `poll(session)` after every `session.receive`. Each recording runs
    through the pipeline in a worker thread, and the reply is sent as CONTROL
    frames, then PLAY_AUDIO frames paced at real time, then `done`.
    """

    def __init__(self, pipeline: Pipeline | None, send: Send, monitor: Monitor | None = None,
                 contacts: Contacts | None = None) -> None:
        self._pipeline = pipeline
        self._send = send
        self._monitor = monitor
        self._contacts = contacts or Contacts()
        self._task: asyncio.Task | None = None
        self._starts_seen = 0
        # Calls: a `dial` was sent and the call has neither connected nor
        # ended; the caller of the current incoming call has been announced.
        self._dialling = False
        self._caller_announced = False
        self._announcement: asyncio.Task | None = None
        self._after_reply: str | None = None    # announcement waiting for the reply to finish

    def poll(self, session: Session) -> None:
        for event in session.take_events():
            self._on_event(event)
        if session.utterance_starts != self._starts_seen:
            # The button was pressed again: the person is talking over the
            # reply (or did not wait for it). The device has already gone
            # quiet on its own; stop sending.
            self._starts_seen = session.utterance_starts
            self.cancel()
        for utterance in session.take_utterances():
            self.cancel()
            self._task = asyncio.create_task(self._reply(session.device or session.peer, utterance))

    def cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None
        if self._announcement and not self._announcement.done():
            self._announcement.cancel()
        self._announcement = None
        self._after_reply = None

    # ---- calls ---------------------------------------------------------------

    def _on_event(self, event: dict) -> None:
        """React to what the phone reports about its native calls. The
        device has no screen, so anything the person needs to know about a
        call has to be said aloud."""
        name = event.get("event")
        if name == "caller" and not self._caller_announced:
            # The modem repeats the caller's number with every ring; once is enough.
            self._caller_announced = True
            self._announce(f"Call from {self._contacts.describe_caller(event.get('number'))}.")
        elif name == "call_begin":
            self._dialling = False
            self._caller_announced = True       # no announcement in the middle of a call
        elif name == "call_end":
            if self._dialling:
                self._announce("The call did not connect.")
            self._dialling = False
            self._caller_announced = False
        elif name == "result" and event.get("result") != "ok":
            command = event.get("cmd")
            if command == "dial":
                self._dialling = False
                if event.get("result") == "no_modem":
                    self._announce("This phone cannot place calls right now.")
                else:
                    self._announce("The call could not be placed.")
            elif command == "answer":
                self._announce("The call could not be answered.")

    def _announce(self, text: str) -> None:
        """Say something unasked. If a reply is being worked on or spoken,
        it waits and is said right after that reply (the latest one only)."""
        log.info("announce: %r", text)
        if self._pipeline is None:
            return
        if self._task and not self._task.done():
            self._after_reply = text
            return
        if self._announcement and not self._announcement.done():
            self._announcement.cancel()
        self._announcement = asyncio.create_task(self._say(text))

    async def _say(self, text: str) -> None:
        try:
            samples = await asyncio.to_thread(self._pipeline.speak, text)
            await self._play(samples)
        except (ConnectionError, ssl.SSLError, OSError) as error:
            log.info("announcement not delivered: %s", error)
        except Exception:
            log.exception("announcement failed")

    async def _play(self, samples: list[int]) -> None:
        """PLAY_AUDIO frames, paced at the speed they are played."""
        loop = asyncio.get_running_loop()
        started = loop.time()
        for number, encoded in enumerate(audio.play_audio_frames(samples)):
            wait = started + number * FRAME_S - PLAYBACK_LEAD_S - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            await self._send(encoded)

    # ---- replies -------------------------------------------------------------

    async def _reply(self, device_id: str, utterance: Utterance) -> None:
        try:
            if self._monitor:
                self._monitor.heard(device_id, utterance.samples)

            if self._pipeline is None:
                reply = Reply()
            else:
                try:
                    reply = await asyncio.to_thread(self._pipeline.respond, device_id, utterance)
                except Exception:
                    log.exception("%s: pipeline failed", device_id)
                    reply = Reply(controls=[{"cmd": "beep", "hz": 220, "ms": 400}])

            # A device with no speaker (the Pi's microphone bring-up) asks to
            # be told what was heard, so it can print it.
            if utterance.device.get("want_transcript"):
                await self._send(control({"cmd": "transcript", "text": reply.transcript[:400]}))

            for command in reply.controls:
                await self._send(control(command))
                if command.get("cmd") == "dial":
                    self._dialling = True

            if self._monitor:
                self._monitor.reply(reply.samples)

            await self._play(reply.samples)

            # Something happened to a call while this reply was in the works
            # ("The call could not be placed"): say it now.
            text, self._after_reply = self._after_reply, None
            if text and self._pipeline is not None:
                await self._play(await asyncio.to_thread(self._pipeline.speak, text))

            # Nothing more for this utterance. Needed when there was no audio
            # (the device is still in Waiting); harmless otherwise.
            await self._send(control({"cmd": "done"}))
        except (ConnectionError, ssl.SSLError, OSError) as error:
            log.info("%s: reply not delivered: %s", device_id, error)


# Every device that is connected and has given the right token, for the
# operator's console (--console). Maps the session to its send function.
_devices: dict[Session, Send] = {}


# A new program is sent no faster than this, because the modem hands the
# device everything it receives with no way to say "slow down".
UPDATE_CHUNK_BYTES = 1000
UPDATE_CHUNK_S = 0.05


async def send_update(send: Send, device: str, path: str) -> None:
    """Send the image at `path` to a device and tell it to start it.

    The image is what would go on the SD card as kernel.img. The device
    keeps it in memory only: it runs until the phone is switched off or
    restarts, and the SD card's program comes back after that. The device
    checks the CRC-32 itself and starts nothing that does not match; watch
    the log for "event {'event': 'update', 'state': ...}".
    """
    with open(os.path.expanduser(path), "rb") as file:
        image = file.read()
    if image[:4] == b"\x7fELF":
        # The device would copy it to 0x8000 and jump into the ELF header.
        raise OSError("that is an ELF file; send the raw image (kernel.img, or the .bin objcopy makes)")
    checksum = f"{zlib.crc32(image):08x}"
    log.info("update: sending %s (%d bytes, crc %s) to %s, about %.0f s", path, len(image), checksum, device,
             len(image) / UPDATE_CHUNK_BYTES * UPDATE_CHUNK_S)
    await send(control({"cmd": "update_begin", "size": len(image), "crc": checksum}))
    await asyncio.sleep(0.5)
    for offset in range(0, len(image), UPDATE_CHUNK_BYTES):
        chunk = image[offset:offset + UPDATE_CHUNK_BYTES]
        await send(frame.encode(frame.UPDATE_DATA, offset.to_bytes(4, "little") + chunk))
        await asyncio.sleep(UPDATE_CHUNK_S)
    # Time for the device to check the image and report "verified".
    await asyncio.sleep(2.0)
    await send(control({"cmd": "update_run"}))
    log.info("update: all sent to %s; it reconnects in a few seconds if the image was accepted", device)


async def run_console() -> None:
    """--console: send what is typed in this terminal to the device.

    One command per line, as the JSON object the device expects:
        {"cmd":"status"}
        {"cmd":"screen_text","x":0,"y":0,"scale":2,"text":"hello","ms":5000}
        {"cmd":"at","line":"AT+CSQ"}
    The full list is at the top of src/phone/control.rs in the Pi code. What
    the device answers appears in the log as "event ...".

    One line is not JSON:
        update path/to/kernel.img
    sends a new program to the device and starts it (see send_update).
    """
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            return      # end of input (terminal closed)
        line = line.strip()
        if not line:
            continue
        if not _devices:
            log.warning("console: no device is connected")
            continue
        if line.startswith("update "):
            for session, send in list(_devices.items()):
                try:
                    await send_update(send, session.device, line[len("update "):].strip())
                except (OSError, ssl.SSLError) as error:
                    log.warning("console: update of %s failed: %s", session.device, error)
            continue
        try:
            command = json.loads(line)
            if not isinstance(command, dict) or not isinstance(command.get("cmd"), str):
                raise ValueError
        except ValueError:
            log.warning('console: not a command; expected something like {"cmd":"status"} or: update FILE')
            continue
        for session, send in list(_devices.items()):
            try:
                await send(control(command))
                log.info("console: sent %s to %s", command["cmd"], session.device)
            except (ConnectionError, ssl.SSLError) as error:
                log.warning("console: could not send to %s: %s", session.device, error)


async def handle_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: str,
                            pipeline: Pipeline | None = None, monitor: Monitor | None = None,
                            contacts: Contacts | None = None) -> None:
    address = writer.get_extra_info("peername")
    peer = f"{address[0]}:{address[1]}" if address else "?"
    session = Session(token, peer)

    async def send(data: bytes) -> None:
        writer.write(data)
        await writer.drain()

    responder = Responder(pipeline, send, monitor, contacts)
    tls = writer.get_extra_info("ssl_object")      # None without TLS
    log.info("%s: connected (%s)", peer, f"{tls.version()}, {tls.cipher()[0]}" if tls else "plain TCP, no encryption")
    try:
        while not session.closed:
            data = await reader.read(4096)
            if not data:
                break
            reply = session.receive(data)
            if reply:
                await send(reply)
            if session.authenticated and not session.closed:
                _devices[session] = send
            responder.poll(session)
    except (ConnectionError, ssl.SSLError) as error:
        log.info("%s: %s", peer, error)
    finally:
        _devices.pop(session, None)
        responder.cancel()
        bad, skipped = session.decode_errors
        log.info("%s: closed (%d pings, %d bad frames, %d bytes skipped)", peer, session.pings, bad, skipped)
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionError, ssl.SSLError):
            pass


async def start_server(host: str, port: int, token: str, tls: ssl.SSLContext | None = None,
                       pipeline: Pipeline | None = None, monitor: Monitor | None = None,
                       contacts: Contacts | None = None) -> asyncio.Server:
    return await asyncio.start_server(lambda r, w: handle_connection(r, w, token, pipeline, monitor, contacts),
                                      host, port, ssl=tls)


def tls_context(cert: str, key: str) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    # The SIM7600 cannot do TLS 1.3; make sure 1.2 stays allowed.
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    # Python's default list leaves out the older suites (RSA key exchange,
    # SHA-1 MACs), and the modem's TLS stack is old enough that those may be
    # all it offers. Allow them, but in last place and with the server
    # choosing, so a client that can do better always gets better.
    context.set_ciphers("ECDHE+AESGCM:ECDHE+CHACHA20:ECDHE+AES:AES256-GCM-SHA384:AES128-GCM-SHA256:"
                        "AES256-SHA256:AES128-SHA256:AES256-SHA:AES128-SHA")
    context.options |= ssl.OP_CIPHER_SERVER_PREFERENCE
    context.load_cert_chain(cert, key)
    return context


async def run_serial(device: str, baud: int, token: str, pipeline: Pipeline | None = None,
                     monitor: Monitor | None = None, contacts: Contacts | None = None) -> None:
    """The DebugUart cable: one endless 'connection'."""
    import serial  # pyserial; imported here so TCP-only use does not need it

    with serial.Serial(device, baud, timeout=0.05) as port:
        log.info("serial %s at %d baud", device, baud)

        async def send(data: bytes) -> None:
            # Written from the event loop so that frames never interleave. A
            # 100 ms audio frame takes under 10 ms to leave at 921600 baud.
            port.write(data)

        session = Session(token, device)
        responder = Responder(pipeline, send, monitor, contacts)
        while True:
            data = await asyncio.to_thread(port.read, 4096)
            if data:
                reply = session.receive(data)
                if reply:
                    await send(reply)
                responder.poll(session)
            if session.closed:
                # A cable cannot hang up. Start over and wait for the next Hello.
                responder.cancel()
                session = Session(token, device)
                responder = Responder(pipeline, send, monitor, contacts)


def build_pipeline(args: argparse.Namespace, contacts: Contacts | None = None) -> Pipeline | None:
    if args.agent == "none":
        return None

    from .pipeline.agent import ClaudeAgent, EchoAgent
    from .pipeline.stt import WhisperTranscriber
    from .pipeline.tts import SayTTS

    if args.agent == "echo":
        agent = EchoAgent()
    else:
        agent = ClaudeAgent(model=args.model, effort=args.effort, web_search=args.web_search, contacts=contacts)
    return Pipeline(WhisperTranscriber(args.whisper_model), agent, SayTTS(args.voice))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token", default=os.environ.get("PHONE_TOKEN"), help="device token (or env PHONE_TOKEN)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    parser.add_argument("--tls-debug", action="store_true",
                        help="log each TLS handshake step by step (see tls_trace.py)")
    parser.add_argument("--serial", metavar="DEVICE", help="talk to the Pi over a serial port instead of listening")
    parser.add_argument("--baud", type=int, default=921600)

    voice = parser.add_argument_group("voice pipeline")
    voice.add_argument("--agent", choices=["claude", "echo", "none"], default="claude",
                       help="claude: the real agent; echo: repeat the transcript; none: ping only")
    voice.add_argument("--model", default="claude-opus-5-5", help="Claude model for the agent")
    voice.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"],
                       help="how hard the agent thinks; lower is faster")
    voice.add_argument("--web-search", action="store_true", help="let the agent search the web")
    voice.add_argument("--whisper-model", default="base.en", help="Whisper size: tiny.en, base.en, small.en, ...")
    voice.add_argument("--voice", help="macOS voice name (see: say -v '?')")
    voice.add_argument("--contacts", metavar="FILE",
                       help='JSON file of names the agent can call: {"Mom": "+15551234567", ...}')

    listen = parser.add_argument_group("listening in (bring-up)")
    listen.add_argument("--play", action="store_true",
                        help="play each recording the device sends, and the reply, on this Mac")
    listen.add_argument("--console", action="store_true",
                        help='send JSON commands typed here to the device, e.g. {"cmd":"status"}')
    listen.add_argument("--save-dir", metavar="DIR", help="keep recordings and replies as WAV files in DIR")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    if not args.token:
        parser.error("a token is required (--token or PHONE_TOKEN)")
    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error("--tls-cert and --tls-key go together")

    try:
        contacts = Contacts.load(args.contacts) if args.contacts else Contacts()
    except (OSError, ValueError) as error:
        parser.error(f"--contacts: {error}")
    if args.contacts:
        log.info("contacts: %d loaded from %s", len(contacts.names()), args.contacts)
    pipeline = build_pipeline(args, contacts)
    # Always there, so the level of every recording is logged; it only plays
    # or saves when asked to.
    monitor = Monitor(play=args.play, save_dir=args.save_dir)

    async def serve() -> None:
        if args.serial:
            await run_serial(args.serial, args.baud, args.token, pipeline, monitor, contacts)
            return
        tls = tls_context(args.tls_cert, args.tls_key) if args.tls_cert else None
        if tls and args.tls_debug:
            # The real listener moves to a loopback port, and a forwarder that
            # logs the handshake takes its place on the public one.
            from .tls_trace import start_tracing_proxy

            server = await start_server("127.0.0.1", 0, args.token, tls, pipeline, monitor, contacts)
            proxy = await start_tracing_proxy(args.host, args.port, server.sockets[0].getsockname()[1], tls)
            log.info("listening on %s:%d (TLS, traced), agent: %s", args.host, args.port, args.agent)
            async with server, proxy:
                await server.serve_forever()
            return
        server = await start_server(args.host, args.port, args.token, tls, pipeline, monitor, contacts)
        log.info("listening on %s:%d (%s), agent: %s", args.host, args.port,
                 "TLS" if tls else "plain TCP, no encryption", args.agent)
        console = asyncio.create_task(run_console()) if args.console else None
        async with server:
            await server.serve_forever()
        del console     # held only so the task is not garbage collected

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
