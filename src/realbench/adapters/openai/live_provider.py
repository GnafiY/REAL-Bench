"""OpenAI Live V3 over WebSocket or WebRTC with configurable delegation."""

import asyncio
import audioop
import base64
import contextlib
import copy
import json
import os
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import AsyncGenerator, Literal
from urllib.parse import urlencode, urlsplit

import aiohttp
import numpy as np
import websockets
from aiortc import (
    AudioStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError
from aiortc.rtcrtpparameters import RTCRtcpFeedback
from aiortc.rtcrtpreceiver import NackGenerator
from aiortc.sdp import SessionDescription
from av import AudioFrame
from av.audio.resampler import AudioResampler
from loguru import logger

from realbench.adapters.openai.events import (
    AudioDeltaEvent,
    AudioTranscriptDeltaEvent,
    BaseRealtimeEvent,
    TimeoutEvent,
    parse_realtime_event,
)
from realbench.adapters.openai.live_client import (
    LiveClientDelegation,
    MockBackendExecutor,
    ResponsesBackendExecutor,
)
from realbench.adapters.openai.provider import (
    OpenAIRealtimeProvider,
    OpenAIVADConfig,
)
from realbench.config import (
    DEFAULT_OPENAI_LIVE_BASE_URL,
    DEFAULT_OPENAI_LIVE_TRANSPORT,
    DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
)
from realbench.data_model.audio import AudioEncoding, AudioFormat
from realbench.data_model.live_config import LiveConfig
from realbench.environment.tool import Tool
from realbench.utils.errors import safe_error_text


class LiveTranscriptDelta(AudioTranscriptDeltaEvent):
    """A native transcript delta located on the received PCM timeline."""

    audio_position_bytes: int
    start_ms: int
    end_ms: int


class LiveInputTranscriptDelta(BaseRealtimeEvent):
    """A timed input-transcript delta emitted by the Live frontend."""

    type: Literal["session.input_transcript.delta"]
    delta: str
    start_ms: int
    end_ms: int


def _normalize_live_response_tool(tool: dict) -> dict:
    """Adapt function schemas to the Live Responses alpha contract.

    The alpha expects a closed object: every property listed in ``required``
    and optional properties made nullable. Pydantic's raw ``model_json_schema``
    marks only some fields required and leaves optional ones non-nullable.
    """
    normalized = copy.deepcopy(tool)
    if normalized.get("type") != "function":
        return normalized
    name = normalized.get("name", "<missing>")
    parameters = normalized.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError(f"Live function tool {name} requires a parameters object")
    properties = parameters.get("properties")
    if not isinstance(properties, dict):
        raise ValueError(f"Live function tool {name} requires parameter properties")
    required = set(parameters.get("required") or [])
    for property_name, definition in properties.items():
        if property_name in required:
            continue
        if not isinstance(definition, dict):
            raise ValueError(
                f"Live function parameter {property_name} must have a JSON object schema"
            )
        if any(
            isinstance(option, dict) and option.get("type") == "null"
            for option in definition.get("anyOf", [])
        ):
            continue
        properties[property_name] = {"anyOf": [definition, {"type": "null"}]}
    parameters["required"] = list(properties)
    parameters["additionalProperties"] = False
    normalized.pop("strict", None)
    return normalized


# The Live websocket endpoint closes the session with 1009 when a single
# client frame exceeds 64 KiB. Keep a safety margin for JSON framing.
WS_MAX_FRAME_BYTES = 56_000

# The delegated backend answers with response_input_buffer_full once its
# per-session input history exceeds these server-side caps. That accounting also
# covers conversation and reasoning items we never send, so tool outputs are not
# pre-trimmed; a rejected output is resent shortened instead.
BACKEND_HISTORY_ITEM_LIMIT = 128
BACKEND_HISTORY_BYTE_LIMIT = 32_768
BUFFER_FULL_RETRY_BYTES = 4_000


def _compact_tool_output(result: str) -> str:
    """Re-encode JSON tool results without whitespace or ASCII escapes."""
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return result
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _clip_to_bytes(text: str, limit: int) -> tuple[str, int]:
    """Clip text to a UTF-8 byte budget, reporting how many bytes were dropped."""
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text, 0
    reserve = 96  # truncation marker with a 20-digit byte count
    kept = encoded[: max(0, limit - reserve)].decode("utf-8", "ignore")
    dropped = len(encoded) - len(kept.encode("utf-8"))
    return (
        f"{kept}...[truncated {dropped} bytes; re-query with a smaller limit/offset]",
        dropped,
    )


def _truncate_tool_output(
    event: dict, limit: int = WS_MAX_FRAME_BYTES
) -> tuple[dict, int, int]:
    """Trim a function_call_output event until it fits the WS frame limit.

    Returns the (possibly updated) event and the original/kept output sizes in
    UTF-8 bytes. Events below the limit are returned untouched.
    """
    output = event["item"]["output"]
    encoded = output.encode("utf-8")
    original_bytes = len(encoded)
    if len(json.dumps(event).encode("utf-8")) <= limit:
        return event, original_bytes, original_bytes
    overhead = len(json.dumps(event).encode("utf-8")) - original_bytes
    reserve = 96  # truncation marker with a 20-digit byte count
    allowed = max(0, limit - overhead - reserve)
    kept = encoded[:allowed].decode("utf-8", "ignore")
    marker = (
        f"\n...[truncated {original_bytes - len(kept.encode('utf-8'))} bytes "
        "to fit the Live websocket frame limit]"
    )
    event["item"]["output"] = kept + marker
    return event, original_bytes, len((kept + marker).encode("utf-8"))


class _LiveInputAudioTrack(AudioStreamTrack):
    """Clock queued PCM at 20 ms intervals; never gate it on transcript events."""

    def __init__(self) -> None:
        super().__init__()
        self._buffer = bytearray()
        self._resample_state = None
        self._timestamp = 0
        self._started_at: float | None = None
        self.sample_rate = 48_000
        self.samples_per_frame = 960
        self.max_schedule_lag_ms = 0.0
        self.max_buffer_ms = 0.0
        self.frames_sent = 0
        self.frames_late_100ms = 0

    def append(
        self, audio: bytes, sample_rate: int = DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
    ) -> None:
        if not audio:
            return
        resampled, self._resample_state = audioop.ratecv(
            audio, 2, 1, sample_rate, self.sample_rate, self._resample_state
        )
        self._buffer.extend(resampled)
        self.max_buffer_ms = max(
            self.max_buffer_ms, len(self._buffer) * 500 / self.sample_rate
        )

    async def recv(self) -> AudioFrame:
        loop = asyncio.get_running_loop()
        if self._started_at is None:
            self._started_at = loop.time()
        target = self._started_at + self._timestamp / self.sample_rate
        await asyncio.sleep(max(0.0, target - loop.time()))
        lag_ms = (loop.time() - target) * 1000
        self.max_schedule_lag_ms = max(self.max_schedule_lag_ms, lag_ms)
        self.frames_sent += 1
        self.frames_late_100ms += lag_ms > 100
        size = self.samples_per_frame * 2
        audio = bytes(self._buffer[:size]).ljust(size, b"\x00")
        del self._buffer[:size]
        frame = AudioFrame.from_ndarray(
            np.frombuffer(audio, dtype=np.int16).reshape(1, self.samples_per_frame),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = self.sample_rate
        frame.time_base = Fraction(1, self.sample_rate)
        frame.pts = self._timestamp
        self._timestamp += self.samples_per_frame
        return frame


class LiveDisconnected(ConnectionError):
    """The active Live session is closed."""


class OpenAILiveProvider(OpenAIRealtimeProvider):
    """Keep media continuous while exposing the existing agent event contract.

    V3 tool continuations are client-triggered. A response is continued only
    after its complete batch of function calls has been returned. Speech and
    transcript arrival never trigger a response or truncate the media track.
    """

    def __init__(
        self,
        *,
        model: str,
        config: LiveConfig,
        reasoning_effort: str | None = None,
        api_key: str | None = None,
        trace_path: Path | None = None,
    ) -> None:
        live_base_url = os.environ.get(
            "OPENAI_LIVE_BASE_URL", DEFAULT_OPENAI_LIVE_BASE_URL
        )
        super().__init__(
            api_key=api_key
            or os.environ.get("OPENAI_LIVE_API_KEY")
            or os.environ.get("ROUTIFY_API_KEY")
            or os.environ.get("OPENAI_API_KEY"),
            model=model,
            reasoning_effort=reasoning_effort,
        )
        base = (live_base_url or "https://api.openai.com").rstrip("/")
        api_root = base if base.endswith("/v1") else f"{base}/v1"
        self._responses_url = f"{api_root}/responses"
        self._client: LiveClientDelegation | None = None
        self._sessions_url = f"{api_root}/live/sessions"
        # Public Live selects the model in session.start. Routers also need
        # the query parameter to route the initial handshake.
        if urlsplit(base).hostname != "api.openai.com":
            self._sessions_url += "?" + urlencode({"model": self.model})
        self.config = config
        self.trace_path = trace_path
        self._trace = None
        self.session_id: str | None = None
        self._peer: RTCPeerConnection | None = None
        self._channel = None
        self._input_track: _LiveInputAudioTrack | None = None
        self._channel_open = asyncio.Event()
        self._started = asyncio.Event()
        self._closed = asyncio.Event()
        self._session_closed_seen = False
        self.disconnect_reason: str | None = None
        self._closing = False
        self._events: asyncio.Queue[dict] = asyncio.Queue()
        self._normalized_events: deque[BaseRealtimeEvent] = deque()
        self._received_audio_bytes = 0
        self._received_audio_gap_ms = 0.0
        self._received_audio_overlap_ms = 0.0
        self._audio_tasks: set[asyncio.Task] = set()
        self._response_ids: dict[str, str] = {}
        self._call_response_ids: dict[str, str] = {}
        self._tool_calls: dict[str, set[str]] = {}
        self._response_tool_items: dict[str, dict[str, dict]] = {}
        self._aborted_tool_calls: set[str] = set()
        self._pending: dict[str, set[str]] = {}
        self._returned: set[str] = set()
        self._continued: set[str] = set()
        self._continuation_response_ids: dict[str, str] = {}
        self._surfaced: set[str] = set()
        self._delegation_ids: set[tuple[str, str]] = set()
        self._delegation_observation_gap = False
        self._backend_output_bytes = 0
        self._backend_output_items = 0
        self._frame_clamped_outputs = 0
        self._buffer_full_recoveries = 0
        self._tool_output_text: dict[str, str] = {}
        self._buffer_full_calls: set[str] = set()
        self._ws = None
        self._ws_task: asyncio.Task | None = None
        self._ws_closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws_transport = (
            os.environ.get("OPENAI_LIVE_TRANSPORT", DEFAULT_OPENAI_LIVE_TRANSPORT)
            == "ws"
        )
        self._input_muted: bool | None = None
        self._seen_event_ids: set[str] = set()
        self._last_sent_event: str | None = None
        self._last_sent_at: float | None = None
        self._last_received_event: str | None = None
        self._last_received_at: float | None = None
        self._session_expires_at: float | int | None = None
        self._ws_handshake_request_id: str | None = None

    def _trace_value(self, value):
        if isinstance(value, dict):
            return {
                key: (
                    "[REDACTED]"
                    if key.lower()
                    .replace("-", "_")
                    .endswith(
                        (
                            "api_key",
                            "authorization",
                            "token",
                            "secret",
                            "password",
                            "cookie",
                        )
                    )
                    else self._trace_value(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._trace_value(item) for item in value]
        if isinstance(value, str) and self.api_key:
            return value.replace(self.api_key, "[REDACTED]")
        return value

    def _record(self, direction: str, event: dict) -> None:
        if self._trace is not None:
            self._trace.write(
                json.dumps(
                    {
                        "timestamp": time.time(),
                        "direction": direction,
                        "event": self._trace_value(event),
                    }
                )
                + "\n"
            )

    def _log_transport_evidence(self, event: str, **fields) -> None:
        now = time.time()
        logger.warning(
            "LIVE_TRANSPORT_EVIDENCE {}",
            json.dumps(
                {
                    "event": event,
                    "timestamp": now,
                    "session_id": self.session_id,
                    "transport": "ws" if self._ws_transport else "webrtc",
                    "handshake_request_id": self._ws_handshake_request_id,
                    "session_expires_at": self._session_expires_at,
                    "last_received_event": self._last_received_event,
                    "last_received_at": self._last_received_at,
                    "seconds_since_last_received": (
                        now - self._last_received_at
                        if self._last_received_at is not None
                        else None
                    ),
                    "last_sent_event": self._last_sent_event,
                    "last_sent_at": self._last_sent_at,
                    "seconds_since_last_sent": (
                        now - self._last_sent_at
                        if self._last_sent_at is not None
                        else None
                    ),
                    **self._trace_value(fields),
                },
                default=str,
            ),
        )

    def _send_event(self, event: dict) -> None:
        self._last_sent_event = event.get("type")
        self._last_sent_at = time.time()
        if self._ws_transport:
            if self._ws is None or self._ws_closed:
                raise LiveDisconnected("Live websocket is not open")
            asyncio.run_coroutine_threadsafe(
                self._ws.send(json.dumps(event)), self._loop
            )
            self._record("sent", event)
            return
        if self._channel is None or self._channel.readyState != "open":
            raise LiveDisconnected("Live data channel is not open")
        self._channel.send(json.dumps(event))
        self._record("sent", event)

    async def _send_client_update(self, event: dict) -> None:
        if self._ws_transport:
            self._last_sent_event = event["type"]
            self._last_sent_at = time.time()
            await self._ws.send(json.dumps(event))
            self._record("sent", event)
        else:
            self._send_event(event)

    def signal_caller_speech(self, active: bool) -> None:
        """Declare caller turn boundaries via the input-audio mute/unmute signals."""
        if self.config.audio_only_caller:
            return
        if self._client is not None and self._loop is not None:
            self._loop.call_soon_threadsafe(self._client.caller_speech, active)
        delay = self.config.turn_end_unmute_delay_seconds
        if delay < 0 or not self._ws_transport:
            return
        if self._ws is None or self._ws_closed:
            return
        if active:
            if self._input_muted is False:
                return
            self._input_muted = False
            try:
                self._send_event({"type": "session.input_audio.unmute"})
            except ConnectionError:
                pass
            return
        if self._input_muted is True:
            return
        self._input_muted = True
        try:
            self._send_event({"type": "session.input_audio.mute"})
        except ConnectionError:
            return
        if delay > 0 and self._loop is not None:
            self._loop.call_later(delay, self._resume_input_after_blip)

    def cancel_in_progress_response(self) -> None:
        """Notify Live of a caller interruption without cancelling backend work."""
        if self.config.audio_only_caller or not self.is_connected:
            return
        self._send_event(
            {
                "type": "session.instructions.append",
                "delegation_id": None,
                "content": "The caller just interrupted the spoken reply. Stop that utterance now, listen to the caller, and respond to their new turn before continuing any unfinished report.",
            }
        )

    def _resume_input_after_blip(self) -> None:
        if self._input_muted is not True or self._ws is None or self._ws_closed:
            return

        async def _unmute():
            try:
                self._send_event({"type": "session.input_audio.unmute"})
                self._input_muted = False
            except (websockets.exceptions.ConnectionClosed, OSError, ConnectionError):
                pass

        asyncio.create_task(_unmute())

    @property
    def delegation_count(self) -> int:
        """Count unique backend delegations observed in this session."""
        return len(self._delegation_ids)

    @property
    def observed_delegation_count(self) -> int | None:
        """Return a count when delegation events were observable through closure."""
        if not self.session_id or self._delegation_observation_gap:
            return None
        if self._session_closed_seen or not (self._closing or self._closed.is_set()):
            return self.delegation_count
        return None

    def _record_delegation(self, event: dict) -> None:
        delegation_id = event.get("delegation_id")
        if not delegation_id and isinstance(
            delegation := event.get("delegation"), dict
        ):
            delegation_id = delegation.get("id")
        if isinstance(delegation_id, str) and delegation_id:
            self._delegation_ids.add(("delegation", delegation_id))
        elif isinstance(event_id := event.get("event_id"), str) and event_id:
            self._delegation_ids.add(("event", event_id))
        else:
            self._delegation_observation_gap = True

    def _accept_event(self, event: dict) -> None:
        self._last_received_event = event.get("type")
        self._last_received_at = time.time()
        self._record("received", event)
        if event["type"] == "session.started":
            session = event.get("session") or {}
            self.session_id = session.get("id") or self.session_id
            self._session_expires_at = session.get("expires_at")
            self._started.set()
            self._log_transport_evidence(
                "session_started",
                expires_at=self._session_expires_at,
                session_lifetime_seconds=(
                    self._session_expires_at - self._last_received_at
                    if self._session_expires_at is not None
                    else None
                ),
            )
        elif event["type"] == "session.delegation.created":
            self._record_delegation(event)
        elif event["type"] == "session.closed":
            self._session_closed_seen = True
            self._closed.set()
            self._log_transport_evidence(
                "session_closed_event",
                closing=self._closing,
                payload=event,
            )
        elif event["type"] == "session.output_transcript.delta":
            # Capture at arrival, not when a delayed tick drains the event queue.
            event = dict(event, audio_position_bytes=self._received_audio_bytes)
            self._record("transcript_ingress", event)
        self._events.put_nowait(event)

    @property
    def is_connected(self) -> bool:
        if self._closed.is_set():
            return False
        if self._ws_transport:
            return self._ws is not None and not self._ws_closed
        return self._peer is not None and self._peer.connectionState not in {
            "closed",
            "failed",
        }

    async def connect(self) -> None:
        self._loop = asyncio.get_running_loop()
        if self._ws_transport:
            if self._ws is not None or self._closing:
                raise RuntimeError("Create a new Live provider for each session")
            endpoint = urlsplit(self._sessions_url)
            self._ws = await websockets.connect(
                endpoint._replace(
                    scheme="wss" if endpoint.scheme == "https" else "ws"
                ).geturl(),
                additional_headers={"Authorization": f"Bearer {self.api_key}"},
                open_timeout=20,
                max_size=None,
                # Router proxies corrupt the stream on client ping frames.
                ping_interval=None,
            )
            self._ws_task = asyncio.create_task(self._ws_receive_loop())
            self._input_muted = None
            response = getattr(self._ws, "response", None)
            headers = getattr(response, "headers", None)
            if headers is not None:
                self._ws_handshake_request_id = headers.get("x-request-id")
            self._log_transport_evidence(
                "ws_connected",
                handshake_request_id=self._ws_handshake_request_id,
            )
            return
        if self._peer is not None or self._closing:
            raise RuntimeError("Create a new Live provider for each session")
        peer = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self._peer = peer
        self._input_track = _LiveInputAudioTrack()
        peer.addTrack(self._input_track)
        # aiortc 1.15 has no public audio NACK switch. Enable its existing
        # recovery mechanism on this receiver without changing other providers.
        peer.getReceivers()[0]._RTCRtpReceiver__nack_generator = NackGenerator()
        self._channel = peer.createDataChannel("")

        @self._channel.on("open")
        def on_open() -> None:
            self._channel_open.set()

        @self._channel.on("message")
        def on_message(message: str | bytes) -> None:
            self._accept_event(json.loads(message))

        @peer.on("connectionstatechange")
        def on_state() -> None:
            if not self._closing and peer.connectionState in {"failed", "closed"}:
                self._closed.set()
                self._events.put_nowait(
                    {
                        "type": "error",
                        "error": {
                            "code": "webrtc_connection_closed",
                            "message": peer.connectionState,
                        },
                    }
                )

        @peer.on("track")
        def on_track(track: AudioStreamTrack) -> None:
            if track.kind == "audio":
                task = asyncio.create_task(self._receive_audio(track))
                self._audio_tasks.add(task)
                task.add_done_callback(on_audio_finished)

        def on_audio_finished(task: asyncio.Task) -> None:
            self._audio_tasks.discard(task)
            if not task.cancelled() and (error := task.exception()) is not None:
                self._events.put_nowait(
                    {
                        "type": "error",
                        "error": {
                            "code": "webrtc_audio_failed",
                            "message": str(error),
                        },
                    }
                )

    async def _receive_audio(self, track: AudioStreamTrack) -> None:
        resampler = AudioResampler(
            format="s16", layout="mono", rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
        )
        expected_audio_time = None
        while not self._closing:
            try:
                frame = await track.recv()
            except MediaStreamError:
                if not self._closing:
                    raise ConnectionError("Live remote audio track ended") from None
                return
            audio_time = frame.pts * frame.time_base
            if expected_audio_time is not None:
                gap_ms = float(audio_time - expected_audio_time) * 1000
                self._received_audio_gap_ms += max(0, gap_ms)
                self._received_audio_overlap_ms += max(0, -gap_ms)
            expected_audio_time = audio_time + Fraction(
                frame.samples, frame.sample_rate
            )
            for converted in resampler.resample(frame):
                pcm = (
                    converted.to_ndarray()
                    .reshape(-1)
                    .astype(np.int16, copy=False)
                    .tobytes()
                )
                self._received_audio_bytes += len(pcm)
                self._events.put_nowait(
                    {
                        "type": "live.media.audio",
                        "audio": base64.b64encode(pcm).decode("ascii"),
                    }
                )

    def _format_tools_for_api(self, tools: list[Tool]) -> list[dict]:
        """Send backend tools in the Live alpha's closed-object contract."""
        return [
            _normalize_live_response_tool(tool)
            for tool in super()._format_tools_for_api(tools)
        ]

    def _backend_settings(self, system_prompt: str, tools: list[Tool]) -> dict:
        responses = {
            "model": self.config.backend_model,
            "instructions": self.config.render_backend_prompt(system_prompt),
            "tools": self._format_tools_for_api(tools),
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        reasoning_effort = (
            self.reasoning_effort
            if self.reasoning_effort is not None
            else self.config.backend_reasoning_effort
        )
        if reasoning_effort is not None:
            responses["reasoning"] = {"effort": reasoning_effort}
        if self.config.backend_max_output_tokens is not None:
            responses["max_output_tokens"] = self.config.backend_max_output_tokens
        if self.config.backend_verbosity is not None:
            responses["text"] = {"verbosity": self.config.backend_verbosity}
        return responses

    def _build_session(self, system_prompt: str, tools: list[Tool]) -> dict:
        delegation = {"type": self.config.delegation_mode}
        if self.config.delegation_mode == "responses":
            delegation["responses"] = self._backend_settings(system_prompt, tools)
        voice = (
            {"id": self.config.voice}
            if self.config.voice.startswith("voice_")
            else self.config.voice
        )
        return {
            "model": self.model,
            "instructions": self.config.render_frontend_prompt(system_prompt),
            "audio": {
                "format": {
                    "type": "audio/pcm",
                    "rate": DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
                },
                "output": {"voice": voice},
            },
            "delegation": delegation,
        }

    async def _create_offer(self) -> RTCSessionDescription:
        offer = await self._peer.createOffer()
        description = SessionDescription.parse(offer.sdp)
        for media in description.media:
            if media.kind == "audio":
                for codec in media.rtp.codecs:
                    codec.rtcpFeedback.append(RTCRtcpFeedback(type="nack"))
        return RTCSessionDescription(sdp=str(description), type=offer.type)

    async def configure_session(
        self,
        system_prompt: str,
        tools: list[Tool],
        vad_config: OpenAIVADConfig,
        modality: str = "audio",
        audio_format: AudioFormat | None = None,
    ) -> None:
        if modality != "audio":
            raise ValueError("OpenAI Live requires audio modality")
        if self._ws_transport:
            if self._ws is None:
                raise RuntimeError("Call connect before configuring Live")
        elif self._peer is None:
            raise RuntimeError("Call connect before configuring Live")
        self._audio_format = AudioFormat(
            encoding=AudioEncoding.PCM_S16LE,
            sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
        )
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._trace = self.trace_path.open("a", encoding="utf-8", buffering=1)
        try:
            session = self._build_session(system_prompt, tools)
            if self.config.delegation_mode == "client":
                settings = self._backend_settings(system_prompt, tools)
                executor = self.config.backend_executor
                if executor is None and self.config.mock_backend_controller is not None:
                    executor = MockBackendExecutor(self.config.mock_backend_controller)
                concurrent = self.config.concurrent_delegation or (
                    executor is not None
                    and not isinstance(executor, ResponsesBackendExecutor)
                )
                self._client = LiveClientDelegation(
                    self._responses_url,
                    self.api_key,
                    settings,
                    self._events,
                    self._send_client_update,
                    self._record,
                    audio_only=self.config.audio_only_caller,
                    backend_executor=executor,
                    concurrent_delegation=concurrent,
                )
                self._record("client_backend_configuration", self._client.settings)
            self._record("configuration", session)
            if self._ws_transport:
                start = {
                    "type": "session.start",
                    "event_id": "event_start",
                    "session": session,
                }
                await self._ws.send(json.dumps(start))
                self._record("sent", start)
                await asyncio.wait_for(self._started.wait(), timeout=20)
                return
            offer = await self._create_offer()
            await self._peer.setLocalDescription(offer)
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "OpenAI-Alpha": "quicksilver=v3",
            }
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=25)
            ) as client:
                async with client.post(
                    self._sessions_url,
                    headers=headers,
                    json={
                        "session": session,
                        "transport": {
                            "type": "webrtc",
                            "sdp": self._peer.localDescription.sdp,
                        },
                    },
                ) as response:
                    if not 200 <= response.status < 300:
                        reason = safe_error_text(
                            await response.text(), secrets=(self.api_key,)
                        )
                        raise RuntimeError(
                            f"Live session creation failed (HTTP {response.status}): {reason}"
                        )
                    created = await response.json()
            self.session_id = created["session"]["id"]
            self._record("created", {"session": created["session"]})
            await self._peer.setRemoteDescription(
                RTCSessionDescription(sdp=created["transport"]["sdp"], type="answer")
            )
            await asyncio.wait_for(self._channel_open.wait(), timeout=20)
            await asyncio.wait_for(self._started.wait(), timeout=20)
        except BaseException:
            await self.disconnect()
            raise

    async def send_audio(self, audio_data: bytes) -> None:
        if self._ws_transport:
            if not self.is_connected:
                self._log_transport_evidence(
                    "send_audio_not_connected",
                    ws_present=self._ws is not None,
                    ws_closed=self._ws_closed,
                    queued_events=self._events.qsize(),
                    closing=self._closing,
                )
                raise LiveDisconnected("Live websocket is not connected")
            self._last_sent_event = "session.input_audio.append"
            self._last_sent_at = time.time()
            self._record(
                "sent",
                {"type": "session.input_audio.append", "audio_bytes": len(audio_data)},
            )
            try:
                await self._ws.send(
                    json.dumps(
                        {
                            "type": "session.input_audio.append",
                            "audio": base64.b64encode(audio_data).decode("ascii"),
                        }
                    )
                )
            except websockets.exceptions.ConnectionClosed as error:
                raise LiveDisconnected("Live websocket is not connected") from error
            return
        if not self.is_connected or self._input_track is None:
            raise LiveDisconnected("Live audio track is not connected")
        self._input_track.append(audio_data)

    def _record_tool_output(self, call_id: str, text: str, *, clamped: bool) -> None:
        """Remember what actually went out, so a rejection can be resent shorter."""
        self._tool_output_text[call_id] = text
        self._backend_output_bytes += len(text.encode("utf-8"))
        self._backend_output_items += 1
        if clamped:
            self._frame_clamped_outputs += 1

    @property
    def client_backend_busy(self) -> bool:
        """Whether a client delegation is queued or awaiting its backend."""
        return self._client is not None and self._client.busy

    def backend_history_summary(self) -> dict:
        """Report tool-output volume for the selected delegation mode."""
        if self._client is not None:
            return {
                "delegation_mode": "client",
                "tool_output_items": self._client.tool_output_items,
                "tool_output_bytes": self._client.tool_output_bytes,
            }
        return {
            "tool_output_items": self._backend_output_items,
            "tool_output_bytes": self._backend_output_bytes,
            "frame_clamped_outputs": self._frame_clamped_outputs,
            "buffer_full_recoveries": self._buffer_full_recoveries,
            "server_item_limit": BACKEND_HISTORY_ITEM_LIMIT,
            "server_byte_limit": BACKEND_HISTORY_BYTE_LIMIT,
        }

    def _recover_from_full_input_buffer(self, error: dict) -> bool:
        """Resend one rejected tool output shortened instead of losing the call."""
        if error.get("code") != "response_input_buffer_full":
            return False
        prefix = "event_tool_output_"
        client_event_id = error.get("client_event_id") or ""
        if not client_event_id.startswith(prefix) or client_event_id.endswith(
            "_shortened"
        ):
            return False
        call_id = client_event_id[len(prefix) :]
        original = self._tool_output_text.get(call_id)
        if original is None or call_id in self._buffer_full_calls:
            return False
        self._buffer_full_calls.add(call_id)
        shortened, dropped = _clip_to_bytes(original, BUFFER_FULL_RETRY_BYTES)
        self._send_event(
            {
                "type": "response.item.create",
                "event_id": f"{client_event_id}_shortened",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": shortened,
                },
            }
        )
        self._backend_output_bytes += len(shortened.encode("utf-8"))
        self._backend_output_items += 1
        self._buffer_full_recoveries += 1
        logger.warning(
            "Live backend input history full: resent tool output for call {} "
            "shortened by {} bytes",
            call_id,
            dropped,
        )
        # The rejected item never reached the backend, so a batch that already
        # continued needs one more continuation to see the shortened output.
        response_id = self._call_response_ids.get(call_id)
        if response_id in self._continued:
            event_id = f"continue_{response_id}_shortened"
            self._continuation_response_ids[event_id] = response_id
            self._send_event(
                {
                    "type": "response.create",
                    "event_id": event_id,
                }
            )
        return True

    async def send_tool_result(
        self, call_id: str, result: str, request_response: bool = True
    ) -> None:
        if self._client is not None:
            self._client.tool_result(call_id, _compact_tool_output(result))
            return
        if call_id in self._aborted_tool_calls:
            logger.warning("Ignoring tool result for aborted call {}", call_id)
            return
        event = {
            "type": "response.item.create",
            "event_id": f"event_tool_output_{call_id}",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": _compact_tool_output(result),
            },
        }
        event, original_bytes, kept_bytes = _truncate_tool_output(event)
        self._record_tool_output(
            call_id, event["item"]["output"], clamped=kept_bytes < original_bytes
        )
        if kept_bytes < original_bytes:
            logger.warning(
                "Truncated tool output for call {}: {} -> {} bytes "
                "(Live transports close on frames above 64 KiB)",
                call_id,
                original_bytes,
                kept_bytes,
            )
        self._send_event(event)
        self._returned.add(call_id)
        # A completed batch may already be waiting for its final tool result.
        self._continue_tool_batches()

    def _continue_tool_batches(self) -> None:
        for response_id, required in list(self._pending.items()):
            if required <= self._returned:
                event_id = f"continue_{response_id}"
                self._continuation_response_ids[event_id] = response_id
                self._send_event(
                    {
                        "type": "response.create",
                        "event_id": event_id,
                    }
                )
                self._continued.add(response_id)
                del self._pending[response_id]

    def _abort_uncommitted_tool_calls(self, response_id: str | None = None) -> None:
        response_ids = (
            [response_id] if response_id is not None else list(self._tool_calls)
        )
        for identifier in response_ids:
            for call_id in self._tool_calls.pop(identifier, set()):
                self._aborted_tool_calls.add(call_id)
                self._call_response_ids.pop(call_id, None)
            self._response_tool_items.pop(identifier, None)

    @staticmethod
    def _tool_call_event(item: dict) -> BaseRealtimeEvent:
        return parse_realtime_event(
            {
                "type": "response.function_call_arguments.done",
                "call_id": item["call_id"],
                "name": item["name"],
                "arguments": item["arguments"],
            }
        )

    def _normalize_event(self, data: dict) -> list[BaseRealtimeEvent]:
        event_type = data["type"]
        if event_type == "live.media.audio":
            return [
                AudioDeltaEvent(
                    type="response.output_audio.delta",
                    delta=data["audio"],
                    item_id=data.get("item_id") or data.get("response_id"),
                    response_id=data.get("response_id"),
                    received_monotonic=data.get("received_monotonic", time.monotonic()),
                )
            ]
        if event_type == "session.output_transcript.delta":
            if self._client is not None:
                self._client.transcript_delta("assistant", data)
            return [
                LiveTranscriptDelta(
                    type="response.output_audio_transcript.delta",
                    delta=data["delta"],
                    audio_position_bytes=data["audio_position_bytes"],
                    start_ms=data["start_ms"],
                    end_ms=data["end_ms"],
                )
            ]
        if event_type == "session.input_transcript.delta":
            if self._client is not None:
                self._client.transcript_delta("user", data)
            return [
                LiveInputTranscriptDelta(
                    type=event_type,
                    event_id=data.get("event_id"),
                    delta=data["delta"],
                    start_ms=data["start_ms"],
                    end_ms=data["end_ms"],
                )
            ]
        if event_type == "session.delegation.created":
            if self._client is not None and not self._closing:
                self._client.delegate(data)
        elif event_type == "session.closed" and not self._closing:
            self._log_transport_evidence(
                "session_closed_during_conversation",
                closing=self._closing,
                payload=data,
            )
            self.disconnect_reason = f"Live session closed: {self.session_id}"
        elif event_type == "error":
            error = data.get("error")
            if not isinstance(error, dict):
                error = {"message": error}
            if error.get("code") == "webrtc_connection_closed":
                self.disconnect_reason = f"Live transport closed: {self.session_id}"
                return []
            if self._recover_from_full_input_buffer(error):
                return []
            client_event_id = (
                error.get("client_event_id") if isinstance(error, dict) else None
            )
            if str(client_event_id or "").startswith("event_cancel_barge"):
                # Advisory rejection of a barge cancel; the turn proceeds.
                return []
            if "handoff incomplete" in str(error.get("message", "")).lower():
                # An unknown continuation must not invalidate a newer response.
                response_id = self._continuation_response_ids.get(client_event_id)
                if response_id is not None:
                    self._abort_uncommitted_tool_calls(response_id)
                return []
            if error.get("code") != "response_input_buffer_full" and str(
                client_event_id or ""
            ).startswith(("continue_", "event_tool_output_")):
                # Rejections of our continuations and tool-output deliveries
                # (handoff closed, outputs already consumed, filtered, etc.)
                # mean that response round is over; nothing useful dies with it.
                return []
            if str(error.get("code", "")) in {
                "content_filter",
                "delegation_content_filter",
            }:
                # A filtered backend reply ends that response but must not end
                # the call; let the frontend continue or rephrase.
                return []
            self._log_transport_evidence(
                "live_api_error_event",
                client_event_id=client_event_id,
                error=error,
                queued_events=self._events.qsize(),
                ws_closed=self._ws_closed,
            )
            raise RuntimeError(
                f"Live API error (client_event_id={self._trace_value(client_event_id)}): {self._trace_value(error)}"
            )
        elif event_type == "response.event":
            delegation_id = data["delegation_id"]
            event = data["event"]
            inner_type = event["type"]
            if inner_type in {"response.created", "response.in_progress"}:
                response_id = event["response"]["id"]
                if self._response_ids.get(delegation_id) != response_id:
                    self._abort_uncommitted_tool_calls()
                self._response_ids[delegation_id] = response_id
            elif (
                inner_type == "response.output_item.done"
                and event["item"]["type"] == "function_call"
            ):
                item = event["item"]
                response_id = self._response_ids[delegation_id]
                self._call_response_ids[item["call_id"]] = response_id
                self._tool_calls.setdefault(response_id, set()).add(item["call_id"])
                self._response_tool_items.setdefault(response_id, {})[
                    item["call_id"]
                ] = item
                return []
            elif inner_type == "response.completed":
                response_id = event["response"]["id"]
                # Live compacts response.output; item.done events define the batch.
                items = self._response_tool_items.pop(response_id, {})
                required = self._tool_calls.pop(response_id, set())
                surfaced = []
                for item in items.values():
                    if item["call_id"] not in self._surfaced:
                        self._surfaced.add(item["call_id"])
                        surfaced.append(self._tool_call_event(item))
                if required and response_id not in self._continued:
                    self._pending[response_id] = required
                    self._continue_tool_batches()
                if surfaced:
                    return surfaced
            elif inner_type in {"response.failed", "response.incomplete", "error"}:
                self._abort_uncommitted_tool_calls(
                    (event.get("response") or {}).get("id")
                    or self._response_ids.get(delegation_id)
                )
                raise RuntimeError(f"Live backend failed: {self._trace_value(event)}")
        return [parse_realtime_event(data)]

    async def receive_events(self) -> AsyncGenerator[BaseRealtimeEvent, None]:
        while self.is_connected or self._normalized_events or not self._events.empty():
            if self._normalized_events:
                yield self._normalized_events.popleft()
                continue
            try:
                event = await asyncio.wait_for(self._events.get(), timeout=0.01)
            except TimeoutError:
                yield TimeoutEvent(type="timeout")
                continue
            self._normalized_events.extend(self._normalize_event(event))
        self._log_transport_evidence(
            "receive_events_exit",
            ws_present=self._ws is not None,
            ws_closed=self._ws_closed,
            queued_events=self._events.qsize(),
            closing=self._closing,
        )

    async def _ws_receive_loop(self) -> None:
        transport_error = None
        cancelled = False
        self._log_transport_evidence(
            "ws_receive_loop_start",
            ws_present=self._ws is not None,
            ws_closed=self._ws_closed,
        )
        try:
            async for message in self._ws:
                try:
                    data = json.loads(message)
                except (ValueError, UnicodeDecodeError):
                    # Router keepalive frames can arrive empty or non-JSON.
                    self._record(
                        "received",
                        {
                            "type": "ws_unparsed",
                            "head": (
                                message[:16].hex()
                                if isinstance(message, bytes)
                                else str(message)[:16]
                            ),
                        },
                    )
                    continue
                if not isinstance(data, dict) or "type" not in data:
                    continue
                # Gateway retransmits identical frames; dedupe by event_id so
                # audio chunks are not played twice and positions stay aligned.
                eid = data.get("event_id")
                if eid:
                    if eid in self._seen_event_ids:
                        continue
                    self._seen_event_ids.add(eid)
                    if len(self._seen_event_ids) > 20000:
                        self._seen_event_ids.clear()
                if data["type"] == "session.output_audio.delta":
                    pcm = base64.b64decode(data["delta"])
                    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
                    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
                    # Router ws streams silence continuously; WebRTC media is
                    # VAD-gated, so drop near-silent frames to match that contract.
                    if rms < 32:
                        continue
                    self._received_audio_bytes += len(pcm)
                    self._record(
                        "received",
                        {"type": "session.output_audio.delta", "audio_bytes": len(pcm)},
                    )
                    self._events.put_nowait(
                        {
                            "type": "live.media.audio",
                            "audio": data["delta"],
                            "item_id": data.get("item_id"),
                            "response_id": data.get("response_id"),
                            "received_monotonic": time.monotonic(),
                        }
                    )
                else:
                    self._accept_event(data)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as error:
            transport_error = error
        finally:
            if not self._closing and not self._session_closed_seen:
                self._events.put_nowait(
                    {"type": "error", "error": {"code": "webrtc_connection_closed"}}
                )
            self._ws_closed = True
            self._closed.set()
            self._log_transport_evidence(
                "ws_receive_loop_end",
                closure_initiator="local" if self._closing else "remote",
                outcome=(
                    "cancelled"
                    if cancelled
                    else "error"
                    if transport_error is not None
                    else "normal"
                ),
                error_type=type(transport_error).__name__
                if transport_error is not None
                else None,
                error=str(transport_error) if transport_error is not None else None,
                errno=getattr(transport_error, "errno", None),
                close_rcvd=getattr(transport_error, "rcvd", None),
                close_sent=getattr(transport_error, "sent", None),
                ws_close_code=getattr(self._ws, "close_code", None),
                ws_close_reason=getattr(self._ws, "close_reason", None),
                queued_events=self._events.qsize(),
                closing=self._closing,
            )

    async def disconnect(self) -> None:
        self._closing = True
        self._log_transport_evidence(
            "local_disconnect_requested",
            started=self._started.is_set(),
            closed=self._closed.is_set(),
            ws_closed=self._ws_closed,
            queued_events=self._events.qsize(),
        )
        try:
            if self._client is not None:
                await self._client.close()
            if self._started.is_set() and not self._closed.is_set():
                try:
                    self._send_event({"type": "session.close"})
                    await asyncio.wait_for(self._closed.wait(), timeout=5)
                except (TimeoutError, ConnectionError):
                    # Missing close acknowledgement must not invalidate a scored task.
                    logger.warning("Live close not confirmed: {}", self.session_id)
            if self._ws_task is not None:
                self._ws_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._ws_task
                self._ws_task = None
            if self._ws is not None:
                await self._ws.close()
                self._ws = None
            for task in list(self._audio_tasks):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if self._peer is not None:
                try:
                    stats = await self._peer.getStats()
                    for stat in stats.values():
                        if stat.type == "inbound-rtp" and stat.kind == "audio":
                            self._record(
                                "media_rtp",
                                {
                                    "packets_received": stat.packetsReceived,
                                    "packets_lost": stat.packetsLost,
                                    "jitter_samples": stat.jitter,
                                },
                            )
                        elif stat.type == "remote-inbound-rtp" and stat.kind == "audio":
                            self._record(
                                "media_rtp_remote",
                                {
                                    "packets_received": stat.packetsReceived,
                                    "packets_lost": stat.packetsLost,
                                    "jitter_samples": stat.jitter,
                                    "round_trip_time_s": stat.roundTripTime,
                                },
                            )
                finally:
                    await self._peer.close()
                    self._peer = None
        finally:
            if self._input_track is not None:
                self._record(
                    "media",
                    {
                        "max_schedule_lag_ms": self._input_track.max_schedule_lag_ms,
                        "max_buffer_ms": self._input_track.max_buffer_ms,
                        "frames_sent": self._input_track.frames_sent,
                        "frames_late_100ms": self._input_track.frames_late_100ms,
                        "received_audio_gap_ms": self._received_audio_gap_ms,
                        "received_audio_overlap_ms": self._received_audio_overlap_ms,
                    },
                )
            if self._trace is not None:
                self._trace.close()
                self._trace = None
            self._log_transport_evidence(
                "local_disconnect_complete",
                ws_present=self._ws is not None,
                ws_closed=self._ws_closed,
                queued_events=self._events.qsize(),
            )
