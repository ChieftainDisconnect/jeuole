# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Async WebSocket client for the Deriv "Options API".

Field-name gotchas from PROJECT_POSTMORTEM.md #6 that differ from the legacy
API and are easy to silently get wrong: `proposal` uses `underlying_symbol`,
not `symbol`; `contracts_for` takes no `currency` field.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any

import websockets

from config import Settings
from deriv.auth import open_session


class DerivAPIError(RuntimeError):
    def __init__(self, code: str, message: str, request: dict[str, Any]):
        super().__init__(f"{code}: {message} (request={request})")
        self.code = code
        self.message = message
        self.request = request


async def _ws_connect(url: str, headers: dict[str, str]):
    # websockets renamed extra_headers -> additional_headers around v13/14;
    # try the current name first, fall back for older pins.
    try:
        return await websockets.connect(url, additional_headers=headers)
    except TypeError:
        return await websockets.connect(url, extra_headers=headers)


class DerivClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._ws = None
        self._req_id_counter = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._recv_task: asyncio.Task | None = None

    async def __aenter__(self) -> "DerivClient":
        await self.connect()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()

    async def connect(self) -> None:
        ws_url = open_session(self.settings)
        headers = {
            "Deriv-App-ID": self.settings.deriv_app_id,
            "Authorization": f"Bearer {self.settings.deriv_api_token}",
        }
        self._ws = await _ws_connect(ws_url, headers)
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def close(self) -> None:
        if self._recv_task is not None:
            self._recv_task.cancel()
            self._recv_task = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def _recv_loop(self) -> None:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                req_id = msg.get("req_id")
                fut = self._pending.pop(req_id, None) if req_id is not None else None
                if fut is not None and not fut.done():
                    fut.set_result(msg)
        except asyncio.CancelledError:
            pass
        except websockets.exceptions.ConnectionClosed:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(DerivAPIError("connection_closed", "WebSocket closed", {}))
            self._pending.clear()

    async def call(self, payload: dict[str, Any], *, timeout: float = 20.0) -> dict[str, Any]:
        if self._ws is None:
            raise DerivAPIError("not_connected", "call() before connect()", payload)
        req_id = next(self._req_id_counter)
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        await self._ws.send(json.dumps({**payload, "req_id": req_id}))
        try:
            msg = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise DerivAPIError("timeout", f"no response for req_id={req_id} within {timeout}s", payload) from exc
        if "error" in msg:
            err = msg["error"]
            raise DerivAPIError(err.get("code", "unknown"), err.get("message", str(err)), payload)
        return msg

    async def ticks_history(
        self,
        symbol: str,
        *,
        style: str = "candles",
        granularity: int = 60,
        count: int = 1000,
        start: int | None = None,
        end: int | str = "latest",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ticks_history": symbol,
            "adjust_start_time": 1,
            "style": style,
            "count": count,
            "end": end,
        }
        if style == "candles":
            payload["granularity"] = granularity
        if start is not None:
            payload["start"] = start
        return await self.call(payload)

    async def contracts_for(self, symbol: str) -> dict[str, Any]:
        return await self.call({"contracts_for": symbol})

    async def proposal(
        self,
        *,
        underlying_symbol: str,
        contract_type: str,
        amount: float,
        basis: str,
        currency: str,
        duration: int,
        duration_unit: str,
        barrier: str | None = None,
        barrier2: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "proposal": 1,
            "amount": amount,
            "basis": basis,
            "contract_type": contract_type,
            "currency": currency,
            "duration": duration,
            "duration_unit": duration_unit,
            "underlying_symbol": underlying_symbol,
        }
        if barrier is not None:
            payload["barrier"] = barrier
        if barrier2 is not None:
            payload["barrier2"] = barrier2
        return await self.call(payload)
