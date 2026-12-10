from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress

_LOG = logging.getLogger(__name__)


class DailySyncScheduler:
    """Periodic in-container scheduler triggering daily freshness sync safely."""

    def __init__(
        self,
        *,
        interval_s: float,
        sync_fn: Callable[[], Awaitable[object]],
    ) -> None:
        self.interval_s = max(1.0, interval_s)
        self.sync_fn = sync_fn
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
                break
            except TimeoutError:
                pass
            if self._stop_event.is_set():
                break
            try:
                await self.sync_fn()
            except Exception as exc:
                _LOG.warning("Daily sync could not start or finish (%s).", type(exc).__name__)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._loop(), name="daily-kb-sync")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            # wait_for cancels and joins the run. Its unfinished DB queue is recoverable.
            with suppress(TimeoutError):
                await asyncio.wait_for(self._task, timeout=2.0)
            self._task = None
