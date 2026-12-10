import asyncio
import json

import pytest

from phone_server import frame
from phone_server.fake_device import ping
from phone_server.server import start_server
from phone_server.session import Session

TOKEN = "test-token"


def hello(token=TOKEN):
    return frame.encode(frame.HELLO, json.dumps({"device": "d", "token": token, "fw": "t", "proto": 1}).encode())


def test_session_hello_then_ping():
    session = Session(TOKEN)
    assert session.receive(hello()) == frame.encode(frame.HELLO_ACK)
    assert session.authenticated and session.device == "d"
    assert session.receive(frame.encode(frame.PING, b"\x07\0\0\0")) == frame.encode(frame.PONG, b"\x07\0\0\0")


def test_session_rejects_bad_token_and_unauthenticated_ping():
    session = Session(TOKEN)
    assert session.receive(hello("wrong")) == b"" and session.closed

    session = Session(TOKEN)
    assert session.receive(frame.encode(frame.PING, b"\x01\0\0\0")) == b"" and session.closed

    session = Session(TOKEN)
    assert session.receive(frame.encode(frame.HELLO, b"not json")) == b"" and session.closed


def test_session_ignores_frames_it_does_not_handle_yet():
    session = Session(TOKEN)
    session.receive(hello())
    assert session.receive(frame.encode(frame.AUDIO_CHUNK, b"\0\0\x01abcd")) == b""
    assert not session.closed


def test_end_to_end_over_tcp():
    async def scenario():
        server = await start_server("127.0.0.1", 0, TOKEN)
        port = server.sockets[0].getsockname()[1]
        async with server:
            times = await ping("127.0.0.1", port, TOKEN, count=3)
            assert len(times) == 3
            with pytest.raises((ConnectionError, asyncio.IncompleteReadError)):
                await ping("127.0.0.1", port, "wrong-token", count=1)

    asyncio.run(scenario())


def test_end_to_end_over_tls(tmp_path):
    """Same thing through TLS with a throwaway self-signed certificate."""
    import shutil
    import subprocess

    from phone_server.server import tls_context

    if not shutil.which("openssl"):
        pytest.skip("openssl not installed")
    cert, key = tmp_path / "c.crt", tmp_path / "c.key"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-nodes", "-days", "1",
         "-keyout", str(key), "-out", str(cert), "-subj", "/CN=localhost"],
        check=True, capture_output=True,
    )

    async def scenario():
        server = await start_server("127.0.0.1", 0, TOKEN, tls_context(str(cert), str(key)))
        port = server.sockets[0].getsockname()[1]
        async with server:
            assert len(await ping("127.0.0.1", port, TOKEN, count=2, tls=True)) == 2

    asyncio.run(scenario())
