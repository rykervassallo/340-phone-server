"""Be the phone, using this Mac's microphone and speakers.

Speaks the same protocol as the Pi (Hello, UTTERANCE_START, ADPCM
AUDIO_CHUNKs, UTTERANCE_END; plays PLAY_AUDIO, obeys CONTROL), so the whole
server can be exercised with no hardware.

    # talk to it: Enter starts recording, Enter again sends
    uv run python -m phone_server.mac_client --token SECRET

    # no microphone: have `say` speak the question instead
    uv run python -m phone_server.mac_client --token SECRET --say "what time is it"

    # or send a recording (16 kHz mono 16-bit WAV)
    uv run python -m phone_server.mac_client --token SECRET --wav question.wav

    # keep what came back
    ... --save reply.wav        # and --quiet to not play it
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import ssl
import time
from dataclasses import dataclass, field

from . import audio, frame
from .adpcm import Adpcm


@dataclass
class Heard:
    """What the server sent back for one utterance."""

    samples: list[int] = field(default_factory=list)
    controls: list[dict] = field(default_factory=list)
    first_audio_s: float | None = None      # delay from end of utterance to first audio


class Device:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._decoder = frame.Decoder()
        self._pending: list[frame.Frame] = []
        self._session = 0

    @classmethod
    async def connect(cls, host: str, port: int, token: str, tls: bool = False,
                      name: str = "mac-client") -> "Device":
        context = None
        if tls:
            # Same as the Pi with TLS_VERIFY_SERVER = false: encrypt, do not verify.
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        reader, writer = await asyncio.open_connection(host, port, ssl=context)
        device = cls(reader, writer)
        hello = {"device": name, "token": token, "fw": "mac", "proto": 1}
        writer.write(frame.encode(frame.HELLO, json.dumps(hello).encode()))
        reply = await device._next_frame(timeout=10)
        if reply.type != frame.HELLO_ACK:
            raise ConnectionError(f"expected HELLO_ACK, got {reply.name}")
        return device

    async def _next_frame(self, timeout: float) -> frame.Frame:
        while not self._pending:
            data = await asyncio.wait_for(self._reader.read(4096), timeout)
            if not data:
                raise ConnectionError("server closed the connection (wrong token?)")
            self._pending += self._decoder.feed(data)
        return self._pending.pop(0)

    async def send_utterance(self, samples: list[int], state: str = "idle") -> None:
        """Send a recording the way the Pi does: 100 ms ADPCM chunks."""
        self._session += 1
        header = {"session": self._session, "state": state, "in_call": False,
                  "rate": audio.SAMPLE_RATE, "codec": "adpcm", "volume": 256, "gps": None}
        self._writer.write(frame.encode(frame.UTTERANCE_START, json.dumps(header).encode()))

        coder = Adpcm()
        count = 0
        for start in range(0, len(samples) & ~1, audio.SAMPLES_PER_FRAME):
            piece = samples[start:start + audio.SAMPLES_PER_FRAME]
            self._writer.write(frame.encode(frame.AUDIO_CHUNK, audio.audio_payload(count, piece, coder)))
            count += 1
        self._writer.write(frame.encode(frame.UTTERANCE_END, count.to_bytes(2, "little")))
        await self._writer.drain()

    async def hear_reply(self, on_audio=None, timeout: float = 120) -> Heard:
        """Collect everything up to the `done` command.

        `on_audio(samples)` is awaited for each PLAY_AUDIO frame as it
        arrives, to play it live.
        """
        heard = Heard()
        sent = time.perf_counter()
        while True:
            received = await self._next_frame(timeout)
            if received.type == frame.PLAY_AUDIO:
                if heard.first_audio_s is None:
                    heard.first_audio_s = time.perf_counter() - sent
                _sequence, samples = audio.decode_audio_payload(received.payload)
                heard.samples += samples
                if on_audio:
                    await on_audio(samples)
            elif received.type == frame.CONTROL:
                command = json.loads(received.payload)
                if command.get("cmd") == "done":
                    return heard
                heard.controls.append(command)

    async def close(self) -> None:
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except (ConnectionError, ssl.SSLError):
            pass


# ---- Mac audio --------------------------------------------------------------

class Speaker:
    """Plays samples as they arrive. Needs the `sounddevice` package."""

    def __init__(self) -> None:
        import sounddevice

        self._stream = sounddevice.RawOutputStream(samplerate=audio.SAMPLE_RATE, channels=1, dtype="int16")
        self._stream.start()

    async def play(self, samples: list[int]) -> None:
        # write() blocks while the output buffer is full, so off the loop it goes.
        await asyncio.to_thread(self._stream.write, audio.pcm_to_bytes(samples))

    def close(self) -> None:
        self._stream.stop()     # lets what is buffered finish playing
        self._stream.close()


async def record_until_enter() -> list[int]:
    """Record from the default microphone until Enter is pressed."""
    import sounddevice

    recorded = bytearray()

    def on_block(data, _frames, _time, _status) -> None:
        recorded.extend(bytes(data))

    with sounddevice.RawInputStream(samplerate=audio.SAMPLE_RATE, channels=1, dtype="int16", callback=on_block):
        await asyncio.to_thread(input, "  recording... Enter to send ")
    return audio.pcm_from_bytes(bytes(recorded[: len(recorded) & ~1]))


def say_samples(text: str) -> list[int]:
    from .pipeline.tts import SayTTS

    return SayTTS().synthesize(text)


async def run(args: argparse.Namespace) -> None:
    device = await Device.connect(args.host, args.port, args.token, args.tls)
    speaker = None if args.quiet else Speaker()
    print(f"connected to {args.host}:{args.port}")

    async def exchange(samples: list[int]) -> None:
        print(f"  sent {audio.duration_s(samples):.1f} s of audio, waiting...")
        await device.send_utterance(samples)
        heard = await device.hear_reply(on_audio=speaker.play if speaker else None)
        for command in heard.controls:
            print(f"  control: {command}")
        if heard.samples:
            print(f"  reply: {audio.duration_s(heard.samples):.1f} s of audio, "
                  f"first heard {heard.first_audio_s:.1f} s after sending")
        else:
            print("  no audio in reply")
        if args.save:
            audio.write_wav(args.save, heard.samples)
            print(f"  saved {args.save}")

    try:
        if args.say:
            await exchange(say_samples(args.say))
        elif args.wav:
            await exchange(audio.read_wav(args.wav))
        else:
            print("Enter to start recording, Ctrl-C to quit. The transcript shows in the server's log.")
            while True:
                await asyncio.to_thread(input, "> ")
                await exchange(await record_until_enter())
    finally:
        if speaker:
            speaker.close()
        await device.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token", default=os.environ.get("PHONE_TOKEN"), required="PHONE_TOKEN" not in os.environ)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--say", metavar="TEXT", help="speak TEXT with `say` instead of using the microphone")
    parser.add_argument("--wav", metavar="FILE", help="send this recording instead of using the microphone")
    parser.add_argument("--save", metavar="FILE", help="write the reply audio to this WAV file")
    parser.add_argument("--quiet", action="store_true", help="do not play the reply")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
