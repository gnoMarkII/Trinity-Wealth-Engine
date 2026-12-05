"""Background polling worker draining durable `notification_outbox` events with CAS fencing."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from api.db.adapters import SqliteNotificationOutboxAdapter

log = logging.getLogger(__name__)


class NotificationOutboxWorker:
    """Periodically drains retryable notification_outbox rows with CAS delivery claims."""

    def __init__(
        self,
        outbox: Optional[SqliteNotificationOutboxAdapter] = None,
        *,
        poll_interval_seconds: float = 30.0,
        max_attempts: int = 5,
    ) -> None:
        self._outbox = outbox or SqliteNotificationOutboxAdapter()
        self._poll_interval = poll_interval_seconds
        self._max_attempts = max_attempts
        self._running = False
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="notification_outbox_worker")
        log.info("NotificationOutboxWorker started (interval=%.1fs)", self._poll_interval)

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        log.info("NotificationOutboxWorker stopped")

    def process_one_batch(self, limit: int = 20) -> int:
        processed = 0
        pending = self._outbox.list_pending(limit=limit, max_attempts=self._max_attempts)
        for row in pending:
            key = str(row.get("idempotency_key") or "")
            if not key or not self._outbox.claim_for_delivery(key, max_attempts=self._max_attempts):
                continue
            event_type = str(row.get("event_type") or "")
            try:
                payload = json.loads(row.get("payload_json") or "{}")
            except Exception as exc:
                self._outbox.mark_failed(key, f"invalid_payload_json: {exc}")
                continue
            try:
                if event_type == "discord_audio_ready":
                    from core.discord_notifier import send_notebooklm_audio_discord
                    from tools.content.notebooklm.audio_utils import compress_audio_for_discord

                    res = send_notebooklm_audio_discord(
                        audio_path=payload.get("audio_path", ""),
                        title=str(payload.get("title") or ""),
                        summary=str(payload.get("summary") or ""),
                        source_ref=payload.get("source_ref"),
                        audio_compressor=compress_audio_for_discord,
                    )
                    status = getattr(res, "status", "failed")
                    msg = getattr(res, "message", "")
                    if status == "sent":
                        self._outbox.mark_sent(key)
                        processed += 1
                    elif status in ("skipped_oversize", "skipped_disabled"):
                        self._outbox.mark_skipped(key, msg or status)
                        processed += 1
                    else:
                        self._outbox.mark_failed(key, msg or status)
                else:
                    self._outbox.mark_skipped(key, f"unsupported_event_type:{event_type}")
            except Exception as exc:
                self._outbox.mark_failed(key, str(exc))
        return processed

    async def _loop(self) -> None:
        while self._running:
            try:
                await asyncio.to_thread(self.process_one_batch, 20)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("NotificationOutboxWorker batch error: %s", exc)
            try:
                await asyncio.sleep(self._poll_interval)
            except asyncio.CancelledError:
                break
