import math

import pytest

from phone_server import audio, frame
from phone_server.adpcm import Adpcm

# The Pi's host tests (rusty/src/phone/host_tests, adpcm_matches_the_server_golden_vector)
# build the same input and expect the same bytes.
GOLDEN = "00000000ffff7f653f2bbf974a3a1b2b0091931c1ef44300b739b3210f90400ae402001c91a3c081"


def golden_input():
    state, samples = 1, []
    for n in range(64):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        samples.append(((((state >> 8) & 0xFFFF) - 32768) >> 2) + (n - 32) * 200)
    return samples


def test_matches_the_pi_golden_vector():
    samples = golden_input()
    encoder = Adpcm()
    coded = encoder.encode_chunk(samples[:32]) + encoder.encode_chunk(samples[32:])
    assert coded.hex() == GOLDEN
    assert Adpcm().decode_chunk(coded[20:])[:8] == [5260, -3045, -6280, 583, 6823, 1150, 3359, 6707]


def test_first_codes_match_reference():
    assert Adpcm().encode_chunk([100, 0])[4] & 0x0F == 7
    assert Adpcm().decode_chunk(bytes([0, 0, 0, 0, 0x07]))[0] == 11
    assert Adpcm().decode_chunk(bytes([0, 0, 0, 0, 0x0F]))[0] == -11


def test_round_trip_tracks_a_sine():
    samples = [int(math.sin(n / 40 * math.tau) * 16000) for n in range(16000)]
    decoded = Adpcm().decode_chunk(Adpcm().encode_chunk(samples))
    assert len(decoded) == len(samples)
    signal = sum(s * s for s in samples[200:])
    noise = sum((s - d) ** 2 for s, d in zip(samples[200:], decoded[200:]))
    assert 10 * math.log10(signal / noise) > 20


def test_rejects_bad_header_and_survives_extremes():
    with pytest.raises(ValueError):
        Adpcm().decode_chunk(b"\0\0")
    with pytest.raises(ValueError):
        Adpcm().decode_chunk(bytes([0, 0, 89, 0, 0x11]))
    extremes = [32767, -32768] * 100
    assert all(-32768 <= s <= 32767 for s in Adpcm().decode_chunk(Adpcm().encode_chunk(extremes)))


def test_play_audio_frames_are_100ms_and_decodable():
    samples = [int(math.sin(n / 40 * math.tau) * 8000) for n in range(4001)]    # odd length on purpose
    decoder = frame.Decoder()
    frames = decoder.feed(b"".join(audio.play_audio_frames(samples)))
    assert [f.type for f in frames] == [frame.PLAY_AUDIO] * 3
    assert all(len(f.payload) <= 3 + 4 + 800 for f in frames)
    decoded = [audio.decode_audio_payload(f.payload) for f in frames]
    assert [sequence for sequence, _ in decoded] == [0, 1, 2]
    assert sum(len(part) for _, part in decoded) == 4002


def test_wav_round_trip(tmp_path):
    path = str(tmp_path / "a.wav")
    audio.write_wav(path, [0, 1, -1, 32767, -32768])
    assert audio.read_wav(path) == [0, 1, -1, 32767, -32768]
