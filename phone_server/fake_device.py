"""Pretend to be the phone: Hello, then ping. For testing the server (and
the path to it) from a laptop before the Pi is involved.

    uv run python -m phone_server.fake_device --token SECRET --host 127.0.0.1 --port 8443 [--tls] [--count 5]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import ssl
import time

from . import frame


async def ping(host: str, port: int, token: str, count: int = 5, tls: bool = False,
               device: str = "fake-device", interval: float = 0.0) -> list[float]:
    """Returns the round-trip time of each ping in milliseconds."""
    context = None
    if tls:
        # Same as the Pi with TLS_VERIFY_SERVER = false: encrypt, do not verify.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE

    reader, writer = await asyncio.open_connection(host, port, ssl=context)
    decoder = frame.Decoder()

    async def next_frame() -> frame.Frame:
        while True:
            data = await asyncio.wait_for(reader.read(4096), timeout=10)
            if not data:
                raise ConnectionError("server closed the connection")
            frames = decoder.feed(data)
            if frames:
                return frames[0]

    try:
        hello = {"device": device, "token": token, "fw": "fake", "proto": 1}
        writer.write(frame.encode(frame.HELLO, json.dumps(hello).encode()))
        reply = await next_frame()
        if reply.type != frame.HELLO_ACK:
            raise ConnectionError(f"expected HELLO_ACK, got {reply.name}")

        times: list[float] = []
        for nonce in range(1, count + 1):
            payload = nonce.to_bytes(4, "little")
            start = time.perf_counter()
            writer.write(frame.encode(frame.PING, payload))
            reply = await next_frame()
            if reply.type != frame.PONG or reply.payload != payload:
                raise ConnectionError(f"bad reply to ping {nonce}: {reply.name} {reply.payload.hex()}")
            times.append((time.perf_counter() - start) * 1000)
            if interval:
                await asyncio.sleep(interval)
        return times
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token", default=os.environ.get("PHONE_TOKEN"), required="PHONE_TOKEN" not in os.environ)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    times = asyncio.run(ping(args.host, args.port, args.token, args.count, args.tls, interval=0.2))
    for number, ms in enumerate(times, 1):
        print(f"ping {number}: {ms:.1f} ms")
    print(f"min {min(times):.1f}  avg {sum(times) / len(times):.1f}  max {max(times):.1f} ms")


if __name__ == "__main__":
    main()
