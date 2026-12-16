"""Thin local HTTP / Unix Socket server exposing Track1MockController."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from pathlib import Path
from typing import Any

from aiohttp import web

from realbench.mock_backend.controller import Track1MockController
from realbench.mock_backend.schema import TickContext


class Track1MockServer:
    """Expose ``Track1MockController`` over loopback HTTP or a Unix domain socket."""

    def __init__(
        self,
        controller: Track1MockController,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        unix_socket: Path | None = None,
    ) -> None:
        self.controller = controller
        self.host = host
        self.port = port
        self.unix_socket = Path(unix_socket) if unix_socket is not None else None
        self._app = web.Application()
        self._app.add_routes(
            [
                web.get("/health", self._handle_health),
                web.post("/delegate", self._handle_delegate),
                web.post("/delegate/stream", self._handle_delegate_stream),
                web.post("/cancel", self._handle_cancel),
                web.post("/tick", self._handle_tick),
                web.get("/events", self._handle_events),
            ]
        )
        self._runner: web.AppRunner | None = None
        self._site: web.BaseSite | None = None
        self._bound_port: int | None = None
        self._active_stream_queues: set[asyncio.Queue[Any]] = set()
        self._bg_thread: threading.Thread | None = None
        self._bg_loop: asyncio.AbstractEventLoop | None = None

    @property
    def url(self) -> str:
        """Return the loopback HTTP base URL (when bound to TCP)."""
        if self._bound_port is None:
            raise RuntimeError("Track1MockServer is not bound to a TCP port")
        return f"http://{self.host}:{self._bound_port}"

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "busy": self.controller.busy})

    async def _handle_delegate(self, request: web.Request) -> web.Response:
        body = await request.json()
        delegation_id = str(body["delegation_id"])
        payload_text = str(
            body.get("frontend_payload")
            if body.get("frontend_payload") is not None
            else body.get("payload_text", "")
        )
        raw_messages = body.get("raw_messages")
        received_ms = int(body.get("received_ms", 0))
        payload_source = body.get("payload_source")
        ack = await self.controller.delegate(
            delegation_id=delegation_id,
            payload_text=payload_text,
            raw_messages=raw_messages,
            received_ms=received_ms,
            payload_source=payload_source,
        )
        return web.json_response(ack.model_dump(mode="json"))

    async def _handle_delegate_stream(self, request: web.Request) -> web.StreamResponse:
        """Register a delegation and stream NDJSON ack + deliveries until terminal."""
        body = await request.json()
        delegation_id = str(body["delegation_id"])
        payload_text = str(
            body.get("frontend_payload")
            if body.get("frontend_payload") is not None
            else body.get("payload_text", "")
        )
        raw_messages = body.get("raw_messages")
        received_ms = int(body.get("received_ms", 0))
        payload_source = body.get("payload_source")

        queue = self.controller.subscribe_deliveries(delegation_id)
        self._active_stream_queues.add(queue)
        ack = await self.controller.delegate(
            delegation_id=delegation_id,
            payload_text=payload_text,
            raw_messages=raw_messages,
            received_ms=received_ms,
            payload_source=payload_source,
        )

        response = web.StreamResponse(
            status=200,
            headers={"Content-Type": "application/x-ndjson; charset=utf-8"},
        )
        await response.prepare(request)

        async def send_line(payload: dict[str, Any]) -> None:
            data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            await response.write(data)

        try:
            await send_line({"type": "ack", **ack.model_dump(mode="json")})
            while True:
                item = await queue.get()
                if item is None:
                    break
                await send_line({"type": "delivery", **item.model_dump(mode="json")})
            record = self.controller.task_table.get_by_delegation(delegation_id)
            cancelled = record is not None and record.status == "CANCELLED"
            await send_line({"type": "done", "cancelled": cancelled})
            await response.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            self._active_stream_queues.discard(queue)
        return response

    async def _handle_cancel(self, request: web.Request) -> web.Response:
        body = await request.json()
        ack = await self.controller.cancel(
            task_id=body.get("task_id"),
            delegation_id=body.get("delegation_id"),
            received_ms=int(body.get("received_ms", 0)),
        )
        return web.json_response(ack.model_dump(mode="json"))

    async def _handle_tick(self, request: web.Request) -> web.Response:
        body = await request.json()
        ctx = TickContext.model_validate(body)
        deliveries = self.controller.tick(
            clock_ms=ctx.clock_ms,
            caller_step=ctx.caller_step,
            caller_speech_elapsed_ms=ctx.caller_speech_elapsed_ms,
            assistant_speech_elapsed_ms=ctx.assistant_speech_elapsed_ms,
            recent_events=ctx.recent_events,
            assistant_after_step=ctx.assistant_after_step,
        )
        return web.json_response([d.model_dump(mode="json") for d in deliveries])

    async def _handle_events(self, request: web.Request) -> web.Response:
        drain = request.query.get("drain", "").lower() in {"1", "true", "yes"}
        events = (
            self.controller.drain_events() if drain else list(self.controller.events)
        )
        return web.json_response({"events": events})

    async def start(self) -> None:
        """Start listening on the configured TCP host/port or Unix socket."""
        self._runner = web.AppRunner(self._app, access_log=None, shutdown_timeout=1.0)
        await self._runner.setup()
        if self.unix_socket is not None:
            self.unix_socket.parent.mkdir(parents=True, exist_ok=True)
            if self.unix_socket.exists():
                self.unix_socket.unlink()
            self._site = web.UnixSite(self._runner, str(self.unix_socket))
            await self._site.start()
        else:
            self._site = web.TCPSite(self._runner, self.host, self.port)
            await self._site.start()
            sockets = getattr(self._site, "_server", None)
            if sockets is not None and sockets.sockets:
                self._bound_port = int(sockets.sockets[0].getsockname()[1])

    async def stop(self) -> None:
        """Stop the server and remove any managed Unix socket file."""
        for queue in list(self._active_stream_queues):
            queue.put_nowait(None)
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None
            self._bound_port = None
        if self.unix_socket is not None and self.unix_socket.exists():
            with contextlib.suppress(OSError):
                self.unix_socket.unlink()

    def start_background(self) -> str:
        """Start the server in a dedicated daemon thread for synchronous callers."""
        ready = threading.Event()
        startup_error: list[BaseException] = []

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._bg_loop = loop
            try:
                loop.run_until_complete(self.start())
            except BaseException as exc:  # pragma: no cover - defensive
                startup_error.append(exc)
                ready.set()
                return
            ready.set()
            try:
                loop.run_forever()
            finally:
                with contextlib.suppress(Exception):
                    loop.run_until_complete(self.stop())
                loop.close()

        self._bg_thread = threading.Thread(
            target=_thread_main, name="track1-mock-server", daemon=True
        )
        self._bg_thread.start()
        ready.wait(timeout=10)
        if startup_error:
            raise startup_error[0]
        return str(self.unix_socket) if self.unix_socket is not None else self.url

    def stop_background(self) -> None:
        """Stop the background server thread cleanly."""
        if self._bg_loop is not None and self._bg_loop.is_running():
            self._bg_loop.call_soon_threadsafe(self._bg_loop.stop)
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=5)
            self._bg_thread = None
            self._bg_loop = None
