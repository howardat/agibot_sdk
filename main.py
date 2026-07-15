import logging
from dotenv import load_dotenv
import os
import time
import sys
import json
import io
import wave
import uuid
import array
import threading
import urllib.request
import urllib.parse
import urllib.error
from typing import Optional

from linksoul_agentsdk import (
    AgentAuthCallback,
    AgentParam,
    AgentSdk,
    IdGenerator,
)
from linksoul_agentsdk.passive import (
    Asr2LlmCallback,
    Asr2LlmResponse,
    Audio2LlmCallback,
    Audio2LlmResponse,
    Audio2TtsCallback,
    Audio2TtsResponse,
)

load_dotenv()
api = os.getenv("AGIBOT_API")
app_id = os.getenv("AGIBOT_APPID")
app_key = os.getenv("AGIBOT_APPKEY")

# LLM via OpenRouter (Gemini). gemini-2.5-flash-lite is the cheapest Gemini that
# accepts audio input, so it does ASR + answering in one call, and it handles
# Kazakh. Override the model with OPENROUTER_MODEL if you like.
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash-lite")
# Unlike Oylan, Gemini follows the system prompt - so persona/brevity/language
# are controlled right here.
SYSTEM_PROMPT = os.getenv(
    "OPENROUTER_SYSTEM_PROMPT",
    "You are the voice assistant of a physical robot. The user's message may be "
    "given as audio; understand it and answer briefly and conversationally in one "
    "or two short sentences. Always reply in the SAME language the user used - if "
    "they spoke Kazakh, reply in Kazakh. Never mention that you are an AI or a "
    "language model.",
)

# --- Robot audio format -----------------------------------------------------
# When the platform input mode is "original audio", the robot streams raw audio
# frames. We buffer them and wrap them into a WAV before sending to the model.
# The frames are assumed to be PCM; adjust these if your robot differs.
# ROBOT_AUDIO_CONTAINER: "wav" wraps raw PCM in a WAV header, "raw" sends the
# bytes untouched (use if the robot already sends an encoded MP3/WAV/OGG stream).
ROBOT_AUDIO_CONTAINER = os.getenv("ROBOT_AUDIO_CONTAINER", "wav")
ROBOT_AUDIO_SAMPLE_RATE = int(os.getenv("ROBOT_AUDIO_SAMPLE_RATE", "16000"))
ROBOT_AUDIO_CHANNELS = int(os.getenv("ROBOT_AUDIO_CHANNELS", "1"))
ROBOT_AUDIO_SAMPLE_WIDTH = int(os.getenv("ROBOT_AUDIO_SAMPLE_WIDTH", "2"))  # bytes
ROBOT_AUDIO_RAW_EXT = os.getenv("ROBOT_AUDIO_RAW_EXT", "wav")

# --- Mangisoz text-to-speech (audio-to-audio output) ------------------------
# Used by the audio2tts mode: the LLM gives a text answer, Mangisoz synthesizes
# speech from it, and we stream the audio back to the robot.
MANGISOZ_BASE_URL = os.getenv("MANGISOZ_BASE_URL", "https://mangisoz.nu.edu.kz/backend/api/v1")
MANGISOZ_API_KEY = os.getenv("MANGISOZ_API_KEY")
# Language for synthesis: "auto" detects it from the answer text, or force one
# of kk / ru / en / tr / zh.
MANGISOZ_TTS_LANG = os.getenv("MANGISOZ_TTS_LANG", "auto")
MANGISOZ_TTS_SPEAKER = os.getenv("MANGISOZ_TTS_SPEAKER", "male")  # male | female
# Speech-to-text language hint: auto detects, or force kk / ru / en / tr / zh.
MANGISOZ_STT_LANG = os.getenv("MANGISOZ_STT_LANG", "auto")
# The AgiBot AimDK manual states the robot's audio stream is "PCM only" (no WAV/
# MP3 containers), 16 kHz / 16-bit / mono. So we always strip Mangisoz's WAV to
# raw PCM and resample to the robot's playback rate. ("wav" is kept only as an
# escape hatch; the manual says it will not play.)
TTS_OUTPUT_MODE = os.getenv("TTS_OUTPUT_MODE", "pcm")  # pcm | wav
# TTS_OUTPUT_RATE must match the rate the robot PLAYS raw PCM at, or the speech
# comes out pitch-shifted / wrong speed (raw PCM carries no sample rate). The
# manual documents 16000 for the raw playback topic; if speech is too fast/high
# at 16000, the audio2tts path plays faster — raise it (24000 was the estimate).
# Too fast / high pitch => raise it. Too slow / low pitch => lower it.
TTS_OUTPUT_RATE = int(os.getenv("TTS_OUTPUT_RATE", "24000"))
# ~0.25 s per frame at 16 kHz/16-bit/mono (32000 B/s). Smaller frames feed the
# robot's playback buffer more smoothly and let the deadline pacing below track
# real time at a finer grain; larger frames make the stream lumpier.
TTS_CHUNK_BYTES = int(os.getenv("TTS_CHUNK_BYTES", "8000"))
# How to deliver the synthesized clip back to the robot:
#   "burst" - send every audio delta as fast as the socket allows, THEN fire
#             item.done/done. The protocol carries no separate "play" command;
#             done is the "item complete" signal, so this delivers the whole clip
#             up front and lets the robot play it as one gap-free buffer. Best for
#             the short (1-2 sentence) replies this agent produces.
#   "paced" - meter deltas at ~real time (keeps a fixed lead buffered ahead). Use
#             only if the robot stream-plays deltas AND you generate long clips
#             where a burst could back up the gateway (see below).
TTS_DELIVERY = os.getenv("TTS_DELIVERY", "burst")  # burst | paced
# Burst safety valve: a monolithic tight send loop can fill the OS/gateway send
# buffer faster than it drains (TCP backpressure), which blocks the shared socket
# and starves the heartbeat ping -> the connection drops. So every this-many
# bytes we sleep briefly, letting the ping thread write and TCP drain. Cheap
# insurance; negligible vs. total send time for a short reply.
TTS_BURST_YIELD_BYTES = int(os.getenv("TTS_BURST_YIELD_BYTES", "16000"))
TTS_BURST_YIELD_SECONDS = float(os.getenv("TTS_BURST_YIELD_SECONDS", "0.1"))
# Paced mode only: bytes to keep buffered ahead of real-time playback. Sent up
# front with no delay to keep initial latency low.
TTS_PRIME_BYTES = int(os.getenv("TTS_PRIME_BYTES", "48000"))

# Set up clean logging to monitor your connection health
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("AgentApplication")


def package_audio(audio_bytes: bytes):
    """Wrap the robot's raw audio frames for upload.

    Returns (bytes, format) where format is the OpenRouter ``input_audio`` code.
    """
    if ROBOT_AUDIO_CONTAINER == "wav":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(ROBOT_AUDIO_CHANNELS)
            wav.setsampwidth(ROBOT_AUDIO_SAMPLE_WIDTH)
            wav.setframerate(ROBOT_AUDIO_SAMPLE_RATE)
            wav.writeframes(audio_bytes)
        return buf.getvalue(), "wav"
    # "raw": assume the frames are already an encoded audio container.
    return audio_bytes, ROBOT_AUDIO_RAW_EXT


def build_multipart(fields: dict, files: dict):
    """Return (body_bytes, content_type_header) for a multipart/form-data POST.

    files: {name: (filename, content_bytes, content_type)}
    """
    boundary = uuid.uuid4().hex
    body = bytearray()
    for name, value in fields.items():
        body += f"--{boundary}\r\n".encode("utf-8")
        body += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        body += f"{value}\r\n".encode("utf-8")
    for name, (filename, content, content_type) in files.items():
        body += f"--{boundary}\r\n".encode("utf-8")
        body += (
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
        ).encode("utf-8")
        body += f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        body += content
        body += b"\r\n"
    body += f"--{boundary}--\r\n".encode("utf-8")
    return bytes(body), f"multipart/form-data; boundary={boundary}"


class OpenRouterClient:
    """LLM client for OpenRouter's OpenAI-compatible chat completions API.

    The default model (gemini-2.5-flash-lite) accepts audio directly, so a
    spoken utterance is transcribed and answered in a single call.
    """

    def __init__(
        self,
        api_key: str,
        model: str = OPENROUTER_MODEL,
        base_url: str = OPENROUTER_BASE_URL,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt

    def ask(self, text: str, on_delta=None) -> str:
        """Answer a text message."""
        return self._chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": text},
            ],
            on_delta=on_delta,
        )

    def _chat(self, messages: list, on_delta=None) -> str:
        payload = {"model": self.model, "messages": messages}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "Agibot Robot",  # optional OpenRouter attribution
        }
        if on_delta is None:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return (data["choices"][0]["message"].get("content") or "").strip()

        # Streaming: server-sent events, each `data:` line a JSON chunk.
        payload["stream"] = True
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={**headers, "Accept": "text/event-stream"},
        )
        chunks: list[str] = []
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = (event.get("choices") or [{}])[0].get("delta", {}).get("content")
                if delta:
                    chunks.append(delta)
                    on_delta(delta)
        return "".join(chunks).strip()


class MangisozClient:
    """Thin client for the Mangisoz TTS API (stdlib only)."""

    def __init__(self, api_key: str, base_url: str = MANGISOZ_BASE_URL):
        if not api_key:
            raise ValueError("MANGISOZ_API_KEY is not set")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def synthesize(self, text: str, lang: str, speaker: str = MANGISOZ_TTS_SPEAKER) -> bytes:
        """Return synthesized speech as WAV bytes (Mangisoz emits audio/wav)."""
        body = urllib.parse.urlencode(
            {"text": text, "lang": lang, "speaker": speaker}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/tts/audio",
            data=body,
            method="POST",
            headers={
                # ak_* keys authenticate via X-API-Key (Bearer is for access tokens)
                "X-API-Key": self.api_key,
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "audio/wav",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    def transcribe(self, audio_bytes: bytes, lang: str = MANGISOZ_STT_LANG) -> str:
        """Transcribe robot audio to text via Mangisoz STT (/stt/transcribe)."""
        wav, fmt = package_audio(audio_bytes)
        body, content_type = build_multipart(
            fields={"language": lang, "response_format": "json"},
            files={"audio": (f"utterance.{fmt}", wav, "audio/wav")},
        )
        req = urllib.request.Request(
            f"{self.base_url}/stt/transcribe",
            data=body,
            method="POST",
            headers={"X-API-Key": self.api_key, "Content-Type": content_type},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data.get("text") or "").strip()


# --- Audio helpers ----------------------------------------------------------


def transcribe_or_empty(mangisoz: "MangisozClient", audio: bytes, agent_id: str) -> str:
    """Run Mangisoz STT on the captured audio; return "" on any failure."""
    logger.info(
        f"Captured {len(audio)} bytes of audio from Agent [{agent_id}]; transcribing."
    )
    try:
        text = mangisoz.transcribe(audio)
    except urllib.error.HTTPError as e:
        logger.error(f"Mangisoz STT error {e.code}: {e.read().decode('utf-8', 'ignore')}")
        return ""
    except Exception as e:
        logger.error(f"Mangisoz STT request failed: {e}")
        return ""
    logger.info(f"Transcript: {text!r}")
    return text


_KK_LETTERS = set("әғқңөұүһі")  # Kazakh-specific glyphs (distinguish kk from ru)


def detect_tts_lang(text: str) -> str:
    """Pick a Mangisoz language code for the answer text.

    Honors MANGISOZ_TTS_LANG when it is not "auto"; otherwise uses a cheap
    script heuristic (no extra API round-trip).
    """
    if MANGISOZ_TTS_LANG != "auto":
        return MANGISOZ_TTS_LANG
    lowered = text.lower()
    if any(ch in _KK_LETTERS for ch in lowered):
        return "kk"
    if any("Ѐ" <= ch <= "ӿ" for ch in lowered):  # Cyrillic → Russian
        return "ru"
    if any(ch in "çşğıöü" for ch in lowered):  # Turkish
        return "tr"
    if any("一" <= ch <= "鿿" for ch in text):  # CJK
        return "zh"
    return "en"


def _resample_pcm16_mono(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-resample 16-bit mono PCM (pure Python; audioop is gone in 3.13)."""
    if src_rate == dst_rate or not pcm:
        return pcm
    src = array.array("h")
    src.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    n_src = len(src)
    n_dst = max(1, int(n_src * dst_rate / src_rate))
    out = array.array("h", bytes(2 * n_dst))
    ratio = src_rate / dst_rate
    for i in range(n_dst):
        pos = i * ratio
        i0 = int(pos)
        frac = pos - i0
        s0 = src[i0] if i0 < n_src else 0
        s1 = src[i0 + 1] if i0 + 1 < n_src else s0
        out[i] = int(s0 + (s1 - s0) * frac)
    return out.tobytes()


def wav_to_robot_frames(wav_bytes: bytes):
    """Convert Mangisoz WAV into (frames, bytes_per_second) for the robot.

    Chunked into small pieces (a full ~10s clip is ~450KB / ~600KB base64); the
    robot concatenates the TTS deltas and plays them on item.done, so splitting
    a WAV across many deltas is fine. ``bytes_per_second`` lets the caller pace
    the sends at real time so it doesn't overrun the gateway buffer.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        pcm = w.readframes(w.getnframes())
    if TTS_OUTPUT_MODE == "wav":
        data = wav_bytes  # forward the WAV bytes, just chunked
        bytes_per_second = rate * channels * width
    else:
        if channels == 1 and width == 2 and rate != TTS_OUTPUT_RATE:
            pcm = _resample_pcm16_mono(pcm, rate, TTS_OUTPUT_RATE)
            rate = TTS_OUTPUT_RATE
        data = pcm
        bytes_per_second = rate * channels * width
    frames = [data[i : i + TTS_CHUNK_BYTES] for i in range(0, len(data), TTS_CHUNK_BYTES)] or [b""]
    return frames, bytes_per_second


def stream_tts_frames(response, event_id, item_id, frames, bytes_per_second) -> None:
    """Deliver the synthesized clip to the robot, then signal it complete.

    Dispatches on ``TTS_DELIVERY``: "burst" sends the whole clip up front so the
    robot plays it as one gap-free buffer (default); "paced" meters the deltas at
    real time for robots that stream-play. Either way, item.done/done — the only
    "item complete" signal the protocol has — fires last, after all the audio.
    """
    if TTS_DELIVERY == "paced" and bytes_per_second > 0:
        _stream_tts_paced(response, event_id, item_id, frames, bytes_per_second)
    else:
        _stream_tts_burst(response, event_id, item_id, frames)
    response.on_tts_item_done(event_id, item_id)
    response.on_tts_done(event_id)


def _stream_tts_burst(response, event_id, item_id, frames) -> None:
    """Send every audio delta as fast as the socket safely allows.

    The whole clip lands before item.done, so the robot has all of it buffered
    when it starts playing — no inter-frame gaps. We only pause briefly every
    ``TTS_BURST_YIELD_BYTES`` so a long send can't fill the socket buffer, block
    the shared heartbeat ping, and drop the connection.
    """
    since_yield = 0
    for frame in frames:
        if not frame:
            continue
        response.on_tts_item_delta(event_id, item_id, frame)
        since_yield += len(frame)
        if since_yield >= TTS_BURST_YIELD_BYTES:
            since_yield = 0
            time.sleep(TTS_BURST_YIELD_SECONDS)


def _stream_tts_paced(response, event_id, item_id, frames, bytes_per_second) -> None:
    """Meter deltas just AHEAD of real-time playback (for stream-play robots).

    We pace against an ABSOLUTE schedule instead of sleeping a fixed amount per
    frame. A naive ``sleep(frame_duration)`` after every send also pays the
    per-send cost (websocket write + base64 of the chunk) each iteration, so
    wall-clock time drifts past playback time, the lead buffer drains, and the
    tail of every longer reply breaks up. Anchoring to ``start`` makes that
    overhead free: we only sleep to hit the next deadline, and we deliberately
    keep ``TTS_PRIME_BYTES`` worth of audio buffered ahead of the robot at all
    times (sent up front with no delay to keep initial latency low).
    """
    lead_seconds = TTS_PRIME_BYTES / bytes_per_second
    start = time.monotonic()
    sent = 0
    for frame in frames:
        if frame:
            response.on_tts_item_delta(event_id, item_id, frame)
            sent += len(frame)
        target = start + (sent / bytes_per_second) - lead_seconds
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)


class _AudioAccumulator:
    """Buffers streamed audio frames per event; returns the full clip on VAD-end.

    ``flag``: 0 = VAD start, 1 = audio frame, 2 = VAD end.
    """

    def __init__(self) -> None:
        self._buffers: dict[str, bytearray] = {}
        self._lock = threading.Lock()

    def feed(self, event_id: str, flag: int, buf: Optional[bytes]) -> Optional[bytes]:
        if flag == 0:
            with self._lock:
                self._buffers[event_id] = bytearray()
            return None
        if flag == 1:
            if buf:
                with self._lock:
                    self._buffers.setdefault(event_id, bytearray()).extend(buf)
            return None
        if flag == 2:
            with self._lock:
                return bytes(self._buffers.pop(event_id, b""))
        return None


class MyAuth(AgentAuthCallback):
    def on_auth_state(self, app_id: str, code: int, msg: str) -> None:
        if code == 0:
            logger.info(f"Connection authenticated successfully for App ID: {app_id}")
        else:
            logger.error(f"Authentication failed! code={code}, msg={msg}")


class MyCallback(Asr2LlmCallback):
    def __init__(self, agent_sdk: AgentSdk, llm: OpenRouterClient) -> None:
        super().__init__(agent_sdk)
        self.llm = llm

    def on_request(
        self,
        agent_id: str,
        event_id: str,
        text: str,
        param: AgentParam,
        response: Asr2LlmResponse,
    ) -> None:
        if not text:
            return

        logger.info(f"Received text from Agent [{agent_id}]: {text}")
        item_id = IdGenerator.generate_item_id()

        # Always barge in/interrupt to register responsiveness
        response.on_interrupt(event_id, "chat", None)

        if "forward" in text.lower() or "向前" in text:
            skill_param = (
                AgentParam.create()
                .set_string("movement", "move_forward")
                .set_integer("meter", 10)
            )
            response.on_skill(event_id, item_id, "movement", "move_forward", skill_param)

        # Ask the LLM for a reply and stream it back to the platform
        try:
            answer = self.llm.ask(text)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")
            logger.error(f"LLM API error {e.code}: {detail}")
            answer = "Sorry, I couldn't reach my language model right now."
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            answer = "Sorry, something went wrong while thinking about that."

        if not answer:
            answer = "Sorry, I didn't catch that."

        logger.info(f"LLM reply: {answer}")

        # Streaming response back to the platform
        response.on_llm_item_delta(event_id, item_id, answer)
        response.on_llm_item_done(event_id, item_id)
        response.on_llm_done(event_id)


class MyAudioCallback(Audio2LlmCallback):
    """Handles the "original audio" input mode.

    The platform delivers audio in three phases via ``flag``:
        0 = VAD start, 1 = audio frame, 2 = VAD end (utterance complete).
    We buffer the frames per event and, once the utterance ends, transcribe it
    with Mangisoz, ask the LLM, and stream the text reply back.
    """

    def __init__(self, agent_sdk: AgentSdk, llm: OpenRouterClient, mangisoz: MangisozClient) -> None:
        super().__init__(agent_sdk)
        self.llm = llm
        self.mangisoz = mangisoz
        self._acc = _AudioAccumulator()

    def on_request(
        self,
        agent_id: str,
        event_id: str,
        flag: int,
        buf: Optional[bytes],
        param: AgentParam,
        response: Audio2LlmResponse,
    ) -> None:
        audio = self._acc.feed(event_id, flag, buf)
        if audio is None:  # still buffering (VAD start / mid frame)
            return

        item_id = IdGenerator.generate_item_id()
        # Barge in/interrupt to register responsiveness
        response.on_interrupt(event_id, "chat", None)

        if not audio:
            logger.info(f"Empty audio utterance from Agent [{agent_id}], skipping.")
            response.on_llm_done(event_id)
            return

        # 1) Mangisoz STT -> text
        transcript = transcribe_or_empty(self.mangisoz, audio, agent_id)
        if not transcript:
            response.on_llm_item_delta(event_id, item_id, "Кешіріңіз, түсінбедім.")
            response.on_llm_item_done(event_id, item_id)
            response.on_llm_done(event_id)
            return
        # Report the recognized text back to the platform (for display).
        response.on_asr_final(event_id, transcript)

        # 2) Gemini text answer, streamed straight to the robot.
        forward = lambda piece: response.on_llm_item_delta(event_id, item_id, piece)
        try:
            answer = self.llm.ask(transcript, on_delta=forward)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")
            logger.error(f"LLM API error {e.code}: {detail}")
            response.on_llm_item_delta(
                event_id, item_id, "Sorry, I couldn't reach my language model right now."
            )
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            response.on_llm_item_delta(
                event_id, item_id, "Sorry, something went wrong while thinking about that."
            )
        else:
            logger.info(f"LLM reply: {answer!r}")
            if not answer:
                response.on_llm_item_delta(event_id, item_id, "Кешіріңіз, түсінбедім.")

        response.on_llm_item_done(event_id, item_id)
        response.on_llm_done(event_id)


class MyAudioTtsCallback(Audio2TtsCallback):
    """Audio-to-audio mode: speech in, synthesized speech out.

    Pipeline per utterance: buffer the audio -> Mangisoz STT -> Gemini text
    answer -> Mangisoz TTS -> stream the audio frames back to the robot.
    """

    def __init__(self, agent_sdk: AgentSdk, llm: OpenRouterClient, mangisoz: MangisozClient) -> None:
        super().__init__(agent_sdk)
        self.llm = llm
        self.mangisoz = mangisoz
        self._acc = _AudioAccumulator()

    def on_request(
        self,
        agent_id: str,
        event_id: str,
        item_id: str,
        flag: int,
        buf: Optional[bytes],
        param: AgentParam,
        response: Audio2TtsResponse,
    ) -> None:
        audio = self._acc.feed(event_id, flag, buf)
        if audio is None:  # still buffering
            return

        out_item = IdGenerator.generate_item_id()
        # Barge in/interrupt to register responsiveness
        response.on_interrupt(event_id, "chat", None)

        if not audio:
            logger.info(f"Empty audio utterance from Agent [{agent_id}], skipping.")
            response.on_tts_done(event_id)
            return

        # 1) Mangisoz STT -> text
        transcript = transcribe_or_empty(self.mangisoz, audio, agent_id)
        if not transcript:
            response.on_tts_done(event_id)
            return
        response.on_asr_final(event_id, transcript)

        # 2) Gemini text answer
        try:
            answer = self.llm.ask(transcript)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")
            logger.error(f"LLM API error {e.code}: {detail}")
            answer = ""
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            answer = ""

        if not answer:
            logger.info("No answer text; nothing to synthesize.")
            response.on_tts_done(event_id)
            return

        logger.info(f"LLM reply: {answer!r}")

        # 3) Synthesize speech with Mangisoz.
        lang = detect_tts_lang(answer)
        try:
            wav = self.mangisoz.synthesize(answer, lang)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")
            logger.error(f"Mangisoz TTS error {e.code}: {detail}")
            response.on_tts_done(event_id)
            return
        except Exception as e:
            logger.error(f"Mangisoz TTS request failed: {e}")
            response.on_tts_done(event_id)
            return

        # 4) Stream the synthesized audio back to the robot, paced at real time.
        frames, bytes_per_second = wav_to_robot_frames(wav)
        total = sum(len(f) for f in frames)
        logger.info(
            f"Synthesized {total} bytes ({lang}) in {len(frames)} frame(s); "
            f"streaming to robot (delivery={TTS_DELIVERY})."
        )
        stream_tts_frames(response, event_id, out_item, frames, bytes_per_second)


def main() -> None:
    # 0) Set up the LLM client (Gemini via OpenRouter)
    llm = OpenRouterClient(api_key=OPENROUTER_API_KEY)
    logger.info(f"LLM: {llm.model} via OpenRouter")

    # Mangisoz provides speech-to-text (STT) and text-to-speech (TTS). Both audio
    # input modes need it, so they are only enabled when a key is set.
    mangisoz = MangisozClient(MANGISOZ_API_KEY) if MANGISOZ_API_KEY else None

    # 1) Instantiate SDK (Singleton setup)
    sdk = AgentSdk.create(
        url="wss://open.agibot.com/api/V1/open-portal/app/wss/agent-sdk",
        app_id=app_id,
        app_key=app_key,
        app_secret=api
    )

    # 2) Register operational hooks.
    # Register every input mode we support so the platform can pick any of them
    # without the SDK losing the connection (the handshake advertises each via
    # the X-Callback-Types header, and each request routes to its callback):
    #   - asr2llm  : ASR text in (from the robot) -> Gemini -> text out
    #   - audio2llm: original audio in -> Mangisoz STT -> Gemini -> text out
    #   - audio2tts: original audio in -> Mangisoz STT -> Gemini -> Mangisoz TTS
    sdk.register_auth(MyAuth())
    sdk.register_asr2_llm(MyCallback(sdk, llm))
    if mangisoz is not None:
        sdk.register_audio2_llm(MyAudioCallback(sdk, llm, mangisoz))
        sdk.register_audio2_tts(MyAudioTtsCallback(sdk, llm, mangisoz))
        logger.info("Audio modes enabled: Mangisoz STT -> Gemini -> Mangisoz TTS.")
    else:
        logger.warning("MANGISOZ_API_KEY not set — audio input modes disabled (text/asr2llm only).")

    # 3) Initialize WebSocket
    # Under the hood, this sets up the native heartbeat and reconnection threads.
    logger.info("Initializing Agent SDK connection...")
    sdk.initialize()

    # 4) Main thread process blocker
    logger.info("Connection loop active. Monitoring events. Press Ctrl+C to disconnect cleanly.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutdown signal received. Exiting application process.")
        sys.exit(0)


if __name__ == "__main__":
    main()