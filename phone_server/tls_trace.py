"""See a TLS handshake from the outside (`--tls-debug`).

When the phone's modem fails a handshake it reports one number (15) and
Python reports nothing useful, so neither end says what went wrong. This
sits in front of the real TLS listener as a plain byte forwarder:

    modem --> [ this, on the public port ] --> [ real TLS server, on loopback ]

It changes nothing and decrypts nothing. It only reads what TLS sends in
the clear while a connection is being set up, and logs it:

  - the client's first message (ClientHello): the TLS versions and cipher
    suites it offers, with the ones this server allows marked;
  - every record after that, by type and direction, until encrypted
    application data starts flowing;
  - alerts, which is how one side tells the other why it is giving up
    (as long as the alert is sent before encryption starts);
  - which side closed the connection.

How to read a failure:
  "0 allowed here" in the cipher list                 no cipher suite in common
  client version below TLS 1.2                        the server refuses it
  server sent its certificate, then the client
  closed or sent an alert                             the client rejected the certificate
"""

from __future__ import annotations

import asyncio
import logging
import ssl
import struct

log = logging.getLogger("phone.tls")

RECORD_TYPES = {20: "change_cipher_spec", 21: "alert", 22: "handshake", 23: "application_data"}
HANDSHAKE_TYPES = {1: "ClientHello", 2: "ServerHello", 11: "Certificate", 12: "ServerKeyExchange",
                   13: "CertificateRequest", 14: "ServerHelloDone", 16: "ClientKeyExchange", 20: "Finished"}
VERSIONS = {0x0300: "SSL 3.0", 0x0301: "TLS 1.0", 0x0302: "TLS 1.1", 0x0303: "TLS 1.2", 0x0304: "TLS 1.3"}
ALERTS = {0: "close_notify", 10: "unexpected_message", 20: "bad_record_mac", 40: "handshake_failure",
          42: "bad_certificate", 43: "unsupported_certificate", 44: "certificate_revoked",
          45: "certificate_expired", 46: "certificate_unknown", 47: "illegal_parameter", 48: "unknown_ca",
          49: "access_denied", 50: "decode_error", 51: "decrypt_error", 70: "protocol_version",
          71: "insufficient_security", 80: "internal_error", 86: "inappropriate_fallback",
          112: "unrecognized_name", 120: "no_application_protocol"}
EXTENSIONS = {0: "server_name", 10: "supported_groups", 11: "ec_point_formats", 13: "signature_algorithms",
              16: "alpn", 22: "encrypt_then_mac", 23: "extended_master_secret", 35: "session_ticket",
              43: "supported_versions", 65281: "renegotiation_info"}


def _cipher_names() -> dict[int, str]:
    everything = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    everything.set_ciphers("ALL:COMPLEMENTOFALL:@SECLEVEL=0")
    return {cipher["id"] & 0xFFFF: cipher["name"] for cipher in everything.get_ciphers()}


def describe_client_hello(body: bytes, allowed: set[int], names: dict[int, str]) -> list[str]:
    """Lines describing a ClientHello handshake message (without its 4-byte header)."""
    lines = []
    try:
        version = struct.unpack(">H", body[0:2])[0]
        lines.append(f"client version {VERSIONS.get(version, hex(version))}")
        position = 2 + 32
        position += 1 + body[position]                                  # session id
        length = struct.unpack(">H", body[position:position + 2])[0]
        position += 2
        suites = [struct.unpack(">H", body[position + i:position + i + 2])[0] for i in range(0, length, 2)]
        position += length
        # Old TLS libraries offer over a hundred suites; only the ones this
        # server could pick are worth a line (in the client's order).
        usable = [suite for suite in suites if suite in allowed]
        lines.append(f"{len(suites)} cipher suites offered, {len(usable)} allowed here"
                     + (":" if usable else " (no cipher suite in common)"))
        for suite in usable:
            lines.append(f"    0x{suite:04X} {names.get(suite, '?')}")
        position += 1 + body[position]                                  # compression methods
        if position + 2 > len(body):
            lines.append("no extensions")
            return lines
        end = position + 2 + struct.unpack(">H", body[position:position + 2])[0]
        position += 2
        while position + 4 <= end:
            kind, length = struct.unpack(">HH", body[position:position + 4])
            data = body[position + 4:position + 4 + length]
            position += 4 + length
            if kind == 0 and len(data) > 5:
                shown = data[5:].decode("latin-1")
            elif kind == 43:
                shown = ", ".join(VERSIONS.get(v, hex(v)) for (v,) in struct.iter_unpack(">H", data[1:]))
            else:
                shown = data.hex()
            lines.append(f"extension {EXTENSIONS.get(kind, kind)}: {shown}")
    except (IndexError, struct.error):
        lines.append("(ClientHello cut short or malformed)")
    return lines


class _Direction:
    """Splits one direction of the byte stream into TLS records and logs them."""

    def __init__(self, tag: str, arrow: str, allowed: set[int], names: dict[int, str]) -> None:
        self._tag, self._arrow = tag, arrow
        self._allowed, self._names = allowed, names
        self._buffer = b""
        self._encrypted = False     # after change_cipher_spec, record contents are not readable
        self.quiet = False          # set once application data flows: nothing more to learn

    def feed(self, data: bytes) -> None:
        if self.quiet:
            return
        self._buffer += data
        while len(self._buffer) >= 5:
            kind, version, length = struct.unpack(">BHH", self._buffer[:5])
            if kind not in RECORD_TYPES or version >> 8 != 3:
                log.info("%s %s not TLS; first bytes %s", self._tag, self._arrow, self._buffer[:24].hex())
                self.quiet = True
                return
            if len(self._buffer) < 5 + length:
                return
            body, self._buffer = self._buffer[5:5 + length], self._buffer[5 + length:]
            self._record(kind, version, body)
            if self.quiet:
                return

    def _record(self, kind: int, version: int, body: bytes) -> None:
        what = RECORD_TYPES[kind]
        if kind == 23:
            log.info("%s %s application data: the handshake is complete", self._tag, self._arrow)
            self.quiet = True
        elif kind == 20:
            log.info("%s %s change_cipher_spec (everything after this is encrypted)", self._tag, self._arrow)
            self._encrypted = True
        elif self._encrypted:
            log.info("%s %s %s, encrypted, %d bytes", self._tag, self._arrow, what, len(body))
        elif kind == 21 and len(body) == 2:
            log.warning("%s %s ALERT: %s (%s)", self._tag, self._arrow, ALERTS.get(body[1], body[1]),
                        "fatal" if body[0] == 2 else "warning")
        elif kind == 22:
            # One record can carry several handshake messages back to back.
            while len(body) >= 4:
                message, length = body[0], int.from_bytes(body[1:4], "big")
                log.info("%s %s %s (%d bytes, record version %s)", self._tag, self._arrow,
                         HANDSHAKE_TYPES.get(message, f"handshake type {message}"), length,
                         VERSIONS.get(version, hex(version)))
                if message == 1:
                    for line in describe_client_hello(body[4:4 + length], self._allowed, self._names):
                        log.info("%s       %s", self._tag, line)
                body = body[4 + length:]


async def start_tracing_proxy(host: str, port: int, backend_port: int, context: ssl.SSLContext) -> asyncio.Server:
    """Listen on host:port and forward every connection to 127.0.0.1:backend_port."""
    names = _cipher_names()
    allowed = {cipher["id"] & 0xFFFF for cipher in context.get_ciphers()}
    count = 0

    async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, direction: _Direction, who: str,
                   tag: str) -> None:
        try:
            while data := await reader.read(16384):
                direction.feed(data)
                writer.write(data)
                await writer.drain()
            if not direction.quiet:
                log.info("%s %s closed the connection", tag, who)
        except (ConnectionError, OSError) as error:
            log.info("%s %s side: %s", tag, who, error or type(error).__name__)
        finally:
            writer.close()

    async def on_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal count
        count += 1
        tag = f"tls#{count}"
        address = writer.get_extra_info("peername")
        log.info("%s connection from %s", tag, f"{address[0]}:{address[1]}" if address else "?")
        try:
            backend_reader, backend_writer = await asyncio.open_connection("127.0.0.1", backend_port)
        except OSError as error:
            log.warning("%s cannot reach the TLS listener: %s", tag, error)
            writer.close()
            return
        await asyncio.gather(
            pump(reader, backend_writer, _Direction(tag, "client ->", allowed, names), "client", tag),
            pump(backend_reader, writer, _Direction(tag, "<- server", allowed, names), "server", tag),
        )

    return await asyncio.start_server(on_connection, host, port)
