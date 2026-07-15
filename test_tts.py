#!/usr/bin/env python3
"""Feed local WAV files to Linksoul to test TTS playback — no tokens burned.

This bypasses Mangisoz STT, the LLM, and Mangisoz TTS entirely. It connects to
the platform in passive audio2tts mode and, whenever the robot sends an utterance
(you just say *anything* to the robot to trigger it), plays back a WAV file from
disk through the exact same delivery path as main.py (``wav_to_robot_frames`` +
``stream_tts_frames``). That lets you tune TTS_DELIVERY / TTS_CHUNK_BYTES /
TTS_BURST_YIELD_* / TTS_PRIME_BYTES and hear the result on the real robot without
spending a cent on the LLM or speech APIs.

Usage:
    python test_tts.py hello.wav
    python test_tts.py clip_a.wav clip_b.wav      # cycles per utterance
    TTS_DELIVERY=paced python test_tts.py hello.wav

Then speak to the robot (content is ignored). Each utterance plays the next WAV.
Ctrl+C to quit.
"""

import itertools
import sys
import time
import wave

from linksoul_agentsdk import AgentSdk, IdGenerator
from linksoul_agentsdk.passive import Audio2TtsCallback, Audio2TtsResponse

# Reuse the real connection config and delivery pipeline from main.py so this
# test exercises identical code (importing main does NOT start the agent — that
# only happens under its __main__ guard).
from main import (
    MyAuth,
    _AudioAccumulator,
    wav_to_robot_frames,
    stream_tts_frames,
    TTS_DELIVERY,
    logger,
    app_id,
    app_key,
    api,
)


def load_wav_frames(path: str):
    """Read a WAV from disk and turn it into robot frames + bytes/sec.

    Mirrors what main.py does with Mangisoz's WAV output. Warns if the file is
    not mono/16-bit, since ``wav_to_robot_frames`` only resamples that shape and
    will otherwise forward the raw PCM as-is (possibly wrong speed/pitch).
    """
    with open(path, "rb") as f:
        wav_bytes = f.read()
    with wave.open(path, "rb") as w:
        ch, width, rate, nframes = (
            w.getnchannels(),
            w.getsampwidth(),
            w.getframerate(),
            w.getnframes(),
        )
    dur = nframes / rate if rate else 0
    logger.info(
        f"Loaded {path}: {ch}ch / {width * 8}-bit / {rate} Hz / {dur:.2f}s"
    )
    if not (ch == 1 and width == 2):
        logger.warning(
            f"{path} is not mono/16-bit PCM — it won't be resampled and may play "
            f"at the wrong speed/pitch. Convert first, e.g.: "
            f"ffmpeg -i {path} -ac 1 -ar 16000 -sample_fmt s16 out.wav"
        )
    return wav_to_robot_frames(wav_bytes)


class WavPlaybackCallback(Audio2TtsCallback):
    """On each robot utterance, play the next preloaded WAV — no STT/LLM/TTS."""

    def __init__(self, agent_sdk: AgentSdk, clips) -> None:
        super().__init__(agent_sdk)
        # clips: list of (path, frames, bytes_per_second)
        self._clips = itertools.cycle(clips)
        self._acc = _AudioAccumulator()

    def on_request(self, agent_id, event_id, item_id, flag, buf, param, response: Audio2TtsResponse) -> None:
        audio = self._acc.feed(event_id, flag, buf)
        if audio is None:  # still buffering the incoming utterance
            return

        # Barge-in first (mandatory on_interrupt-first order), then play a clip.
        response.on_interrupt(event_id, "chat", None)

        path, frames, bytes_per_second = next(self._clips)
        out_item = IdGenerator.generate_item_id()
        total = sum(len(f) for f in frames)
        logger.info(
            f"Utterance from [{agent_id}] -> playing {path} "
            f"({total} bytes, {len(frames)} frame(s), delivery={TTS_DELIVERY})."
        )
        stream_tts_frames(response, event_id, out_item, frames, bytes_per_second)
        logger.info(f"Finished sending {path}.")


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        print(__doc__)
        sys.exit(1)

    clips = []
    for p in paths:
        frames, bps = load_wav_frames(p)
        clips.append((p, frames, bps))

    sdk = AgentSdk.create(
        url="wss://open.agibot.com/api/V1/open-portal/app/wss/agent-sdk",
        app_id=app_id,
        app_key=app_key,
        app_secret=api,
    )
    sdk.register_auth(MyAuth())
    sdk.register_audio2_tts(WavPlaybackCallback(sdk, clips))

    logger.info("Initializing Agent SDK connection (WAV playback test mode)...")
    sdk.initialize()
    logger.info(
        f"Ready. Speak to the robot to hear playback of: {', '.join(paths)}. "
        f"Ctrl+C to quit."
    )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down WAV playback test.")
        sys.exit(0)


if __name__ == "__main__":
    main()
