from phone_server import frame

# The same bytes are asserted in rusty/src/phone/host_tests (golden_frame_matches_the_server),
# so the two implementations cannot drift apart without a test failing.
GOLDEN_PING_1 = bytes.fromhex("a506040001000000fe20")


def test_crc_check_value():
    assert frame.crc16(b"123456789") == 0x29B1


def test_golden_frame():
    assert frame.encode(frame.PING, (1).to_bytes(4, "little")) == GOLDEN_PING_1
    assert frame.Decoder().feed(GOLDEN_PING_1) == [frame.Frame(frame.PING, b"\x01\x00\x00\x00")]


def test_round_trip_one_byte_at_a_time():
    wire = frame.encode(frame.CONTROL, b'{"cmd":"done"}') + frame.encode(frame.HELLO_ACK)
    decoder = frame.Decoder()
    frames = [f for byte in wire for f in decoder.feed(bytes([byte]))]
    assert frames == [frame.Frame(frame.CONTROL, b'{"cmd":"done"}'), frame.Frame(frame.HELLO_ACK, b"")]


def test_resync_after_garbage_and_corruption():
    good = frame.encode(frame.PONG, b"\x01\x02\x03\x04")
    corrupt = bytearray(frame.encode(frame.CONTROL, b"hello"))
    corrupt[6] ^= 1
    decoder = frame.Decoder()
    frames = decoder.feed(b"\x00\x13\x37" + bytes(corrupt) + good)
    assert frames == [frame.Frame(frame.PONG, b"\x01\x02\x03\x04")]
    assert decoder.errors == 1 and decoder.skipped == 3


def test_payload_may_contain_sync_and_max_size():
    payload = bytes([frame.SYNC]) * frame.MAX_PAYLOAD
    assert frame.Decoder().feed(frame.encode(frame.PLAY_AUDIO, payload)) == [frame.Frame(frame.PLAY_AUDIO, payload)]
    try:
        frame.encode(frame.PLAY_AUDIO, payload + b"x")
        assert False
    except ValueError:
        pass
