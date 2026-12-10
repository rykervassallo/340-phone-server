# screenless-phone-server

Server side of the screenless voice phone. The device firmware is in
`../rusty/src/phone`; the design and the wire protocol are in
`../rusty/src/voice-phone/PROJECT.md` (section "Protocol").

**What exists now:** the whole voice path. A recording comes in as ADPCM
chunks, is transcribed (Whisper, on this machine), goes to the agent (Claude
with tools, through the Anthropic SDK's tool runner), and the reply is
spoken (macOS `say`) and sent back as `PLAY_AUDIO` paced at real time. It
has been run end to end on this Mac with `mac_client` standing in for the
phone; it has not yet been run against the Pi.

Python, managed with `uv`. Chosen because the agent loop is the Anthropic
SDK's tool runner, where each tool is a decorated Python function, and the
STT / TTS / telephony libraries are all Python-first.

## Try it on the Mac

    # terminal 1: the server. Needs ANTHROPIC_API_KEY for the Claude agent.
    uv run python -m phone_server.server --token SECRET

    # terminal 2: be the phone. Enter starts recording, Enter again sends.
    uv run python -m phone_server.mac_client --token SECRET

The first run downloads the Whisper model (about 150 MB), and macOS asks
once for microphone permission for the terminal. The transcript, the reply
text and the time each stage took appear in the server's log.

Without a microphone, or to script it:

    uv run python -m phone_server.mac_client --token SECRET --say "what is seven times six"
    uv run python -m phone_server.mac_client --token SECRET --wav question.wav --save reply.wav --quiet

Server options: `--agent echo` repeats what it heard (no API calls, tests
the audio path alone); `--agent none` is Hello and ping only; `--web-search`
lets the agent search the web; `--contacts FILE` gives it names to call (see
"Calls"); `--effort`, `--model`, `--whisper-model`, `--voice` tune the stages.

## Tests

    uv run pytest                                           # 27 fast tests, fake stages
    PHONE_LIVE=1 uv run pytest tests/test_live.py -s        # real say -> Whisper -> echo -> say
    PHONE_LIVE=claude uv run pytest tests/test_live.py -s   # and through Claude (3 small API calls)

## With the Pi

    # 1. server + fake device on this machine (ping only)
    uv run python -m phone_server.server --token SECRET --agent none
    uv run python -m phone_server.fake_device --token SECRET

    # 2. Pi over the serial cable (MODE = ServerPingDebugUart / PhoneDebugUart)
    uv run python -m phone_server.server --token SECRET --serial /dev/tty.usbserial-XXXX

    # 3. Pi through the modem (MODE = ServerPingModem, then Phone)
    #    plain TCP first:  SERVER_USE_TLS = false in config.rs, and
    uv run python -m phone_server.server --token SECRET
    #    then TLS:         SERVER_USE_TLS = true, and
    ./scripts/make_cert.sh          # once; then copy certs/ca.crt to
                                    # rusty/src/phone/server_cert.pem and rebuild the Pi
    uv run python -m phone_server.server --token SECRET \
        --tls-cert certs/server.crt --tls-key certs/server.key
    #    add --tls-debug to see why a handshake failed (the Pi only says "15")

    # 4. microphone bring-up (MODE = MicToServerModem / MicToServerDebugUart):
    #    the Pi records 4 s, sends it, and prints the transcript it gets back.
    #    --play plays each recording (then the reply) on this Mac;
    #    --save-dir DIR keeps them as heard-NNN.wav / reply-NNN.wav.
    uv run python -m phone_server.server --token SECRET --agent echo --play

The level of every recording (peak and rms) is logged either way. An
utterance whose `UTTERANCE_START` header has `"want_transcript": true` gets
a `CONTROL {"cmd":"transcript","text":...}` before the rest of the reply.

The token must equal `DEVICE_TOKEN` in `rusty/src/phone/config.rs`; it can
also be given as the `PHONE_TOKEN` environment variable. Use a throwaway
token for the plain-TCP step: it crosses the internet unencrypted. Nothing
is transcribed and no API call is made before a valid Hello.

## Reaching it from the modem

Step 3 needs this process reachable from the public internet on a raw TCP
port, because the modem opens a plain TCP or TLS socket, not HTTP. Options:

- a VPS with a public IP (what PROJECT.md prefers long term);
- a port forward on the home router to this Mac;
- a TCP tunnel such as `ngrok tcp 8443`, which hands out a host and port to
  put in `SERVER_HOST` / `SERVER_PORT`.

A Cloudflare tunnel does not work for this: it only carries HTTP and
WebSocket to ordinary clients.

## Layout

    phone_server/
      frame.py            wire framing; mirrors rusty/src/phone/proto/frame.rs
      adpcm.py            IMA ADPCM; mirrors rusty/src/phone/codec/adpcm.rs
      audio.py            samples <-> AUDIO_CHUNK / PLAY_AUDIO payloads and WAV files
      session.py          one device connection, no I/O: bytes in, bytes out, utterances collected, call state
      contacts.py         names for numbers, and the check every number passes before it is dialled
      server.py           TCP / TLS listener and serial driver; runs the pipeline, paces the reply
      pipeline/
        __init__.py       Pipeline: utterance -> transcript -> reply text + commands -> samples
        stt.py            stage 1, speech to text (Whisper via faster-whisper)
        agent.py          stage 2, Claude with tools (and an echo agent for testing)
        tts.py            stage 3, text to speech (macOS say)
      mac_client.py       the phone, played by this Mac's microphone and speakers
      fake_device.py      Hello + ping only
    scripts/make_cert.sh  self-signed certificate for testing
    tests/                frame, codec, session, pipeline, calls, end to end over TCP and TLS; test_live.py

`tests/test_frame.py` and `tests/test_adpcm.py` assert the same golden bytes
as the Pi's host tests, so the two implementations of the framing and of the
codec cannot drift apart silently.

## How a reply is sent

`CONTROL` commands the agent's tools produced (for example `volume`), then
`PLAY_AUDIO` in 100 ms ADPCM frames, then `CONTROL {"cmd":"done"}`. Audio is
sent at real time with one second of lead (`PLAYBACK_LEAD_S` in server.py):
the device's speaker ring holds 2 s, and the modem drops data once 64 KB is
waiting. A new `UTTERANCE_START` cancels whatever reply is in progress. An
empty transcript gets a low beep and no agent call.

## Calls

Calls are the modem's own (native) voice calls. The server never carries
call audio; it only tells the phone what to do and hears what happened.

- **Tools:** `make_call(to)`, `answer_call()`, `hang_up()`, `list_contacts()`.
  They queue the `dial {number}` / `answer` / `hangup` commands the Pi's app
  already understands. A saved contact is dialled straight away; a number
  spoken digit by digit is read back first (system prompt).
- **Contacts:** `--contacts contacts.json`, a JSON object of name to number,
  for example `{"Mom": "+15551234567"}`. It stays on the server. Keep it out
  of git.
- **Numbers:** only `+`, digits, `*` and `#` ever reach the phone
  (`contacts.normalize_number`), because the Pi pastes the number into an AT
  command. The Pi checks again before dialling.
- **Events:** the phone reports `ring`, `caller {number}`, `call_begin`,
  `call_end` and `result {cmd, result}` as `EVENT` frames. `Session.call`
  keeps the current state, and the agent sees it in each turn's context
  (`ringing`, `caller`, `in_call`).
- **Spoken unasked:** "Call from Mom." once per incoming call, "The call
  could not be placed." when the modem refuses the dial, "The call did not
  connect." when an outgoing call ends before it was answered. If a reply is
  being spoken, the announcement follows it.
- **Location:** the phone puts its GPS fix in every recording's header and
  the agent gets it as latitude and longitude. There is no map or address
  lookup yet.

Only the full app (`PhoneModem` mode on the Pi) acts on call commands; the
microphone bring-up mode prints and ignores them. Test the modem's side
first with the Pi's `GpsCallTest` mode, which needs no server.

## Sending the device commands by hand

Add `--console` and type a command, one JSON object per line, into the
server's terminal. It goes to every connected device; what the device
answers shows up in the log as `event ...`.

```
{"cmd":"status"}
{"cmd":"volume","level":128}
{"cmd":"screen_text","x":0,"y":0,"scale":2,"text":"hello","ms":5000}
{"cmd":"display","contrast":255}
{"cmd":"at","line":"AT+CSQ"}
{"cmd":"listen","ms":5000}
{"cmd":"reboot"}
```

To replace the program the phone is running, without opening it up:

```
update ../rusty/target/phone-standalone/kernel.img
```

The phone checks the image, restarts into it and reconnects. It is held in
memory only: after a power cycle or a crash the program on the SD card runs
again, and the update has to be sent again. The details are at the top of
`src/phone/update.rs` in the Pi code.

The full list of what the device obeys is the comment at the top of
`src/phone/control.rs` in the Pi code (plus `listen`, in `app.rs`). The
agent's tools use only part of it so far.

## Adding a tool

Add a function decorated with `@beta_tool` in `ClaudeAgent._tools`
(pipeline/agent.py) and put it in the returned list. The docstring tells the
model when to call it; the type hints become the argument schema. To make the
device do something, append a command to `turn.controls`; the commands the
Pi understands are in PROJECT.md, section "Protocol".

## Not done yet

- Texts: the Pi understands an `sms` command and reports incoming texts as
  events, but the agent has no tool for either yet and says so when asked.
- Call audio is the modem's own (the HAT's headset jack), separate from the
  I2S microphone and speaker the assistant uses.
- `say` only exists on a Mac. A Linux server needs another `Synthesizer`.
- The reply is synthesized whole before any audio is sent; streaming the
  agent's text sentence by sentence into TTS would cut the wait.
- A cancelled reply (button pressed again) still finishes its agent call in
  the background, and that exchange stays in the conversation history.
- `sms` events from the device are logged and otherwise ignored.
