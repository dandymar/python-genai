# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Background executor for history store operations.

The recorder owns a dedicated thread running its own asyncio event loop. All
store coroutines execute there, which gives both the sync and the async
genai clients the same non-blocking behavior: the chat path only ever
enqueues. ``flush()`` is the one place a caller waits on the store.
"""

import asyncio
import logging
import threading
from typing import Any, Awaitable, Callable, Coroutine, Optional, TypeVar

logger = logging.getLogger('google_genai.history')

_T = TypeVar('_T')


class HistoryRecorder:
  """Runs store coroutines on a dedicated background event loop."""

  def __init__(
      self,
      *,
      max_pending: int = 1024,
      on_error: Optional[Callable[[Exception], None]] = None,
  ):
    self._max_pending = max_pending
    self._on_error = on_error
    self._loop: Optional[asyncio.AbstractEventLoop] = None
    self._thread: Optional[threading.Thread] = None
    self._start_lock = threading.Lock()
    self._pending_lock = threading.Lock()
    self._pending_empty = threading.Condition(self._pending_lock)
    self._pending: set[Any] = set()
    self._closed = False

  def _ensure_started(self) -> asyncio.AbstractEventLoop:
    if self._loop is not None:
      return self._loop
    with self._start_lock:
      if self._loop is None:
        if self._closed:
          raise RuntimeError('HistoryRecorder is closed.')
        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=loop.run_forever,
            name='genai-history-recorder',
            daemon=True,
        )
        thread.start()
        self._loop = loop
        self._thread = thread
    return self._loop

  def _track(self, future: Any) -> None:
    with self._pending_lock:
      self._pending.add(future)

    def _done(fut: Any) -> None:
      with self._pending_empty:
        self._pending.discard(fut)
        if not self._pending:
          self._pending_empty.notify_all()

    future.add_done_callback(_done)

  def submit(
      self,
      coro: Coroutine[Any, Any, Any],
      *,
      on_failure: Optional[Callable[[Exception], None]] = None,
  ) -> None:
    """Schedules a fire-and-forget store write.

    Failures are routed to ``on_failure`` (per-chat state) and the global
    ``on_error`` callback; they never propagate to the caller.
    """
    with self._pending_lock:
      overloaded = len(self._pending) >= self._max_pending
    if overloaded:
      coro.close()
      self.report_failure(
          RuntimeError(
              f'History write queue is full ({self._max_pending} pending);'
              ' dropping write.'
          ),
          on_failure,
      )
      return

    loop = self._ensure_started()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    self._track(future)

    def _handle(fut: Any) -> None:
      exc = fut.exception()
      if exc is not None:
        self.report_failure(exc, on_failure)

    future.add_done_callback(_handle)

  def report_failure(
      self,
      exc: Exception,
      on_failure: Optional[Callable[[Exception], None]] = None,
  ) -> None:
    """Routes a persistence failure to per-chat and global error handlers."""
    if on_failure is not None:
      try:
        on_failure(exc)
      except Exception:  # noqa: BLE001 - observers must not break the chat.
        logger.exception('History on_failure callback raised.')
    if self._on_error is not None:
      try:
        self._on_error(exc)
      except Exception:  # noqa: BLE001
        logger.exception('History on_error callback raised.')
    else:
      logger.warning('Chat history persistence failed: %s', exc)

  def run_sync(
      self, coro: Coroutine[Any, Any, _T], *, timeout: Optional[float] = None
  ) -> _T:
    """Runs a store coroutine and blocks for its result (read paths)."""
    loop = self._ensure_started()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    self._track(future)
    return future.result(timeout=timeout)

  def run_async(self, coro: Coroutine[Any, Any, _T]) -> Awaitable[_T]:
    """Returns an awaitable for a store coroutine, from any event loop."""
    loop = self._ensure_started()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    self._track(future)
    return asyncio.wrap_future(future)

  def flush(self, *, timeout: Optional[float] = None) -> bool:
    """Blocks until all pending operations complete.

    Returns True if the queue drained, False on timeout.
    """
    with self._pending_empty:
      return self._pending_empty.wait_for(
          lambda: not self._pending, timeout=timeout
      )

  def close(self, *, timeout: Optional[float] = 10.0) -> None:
    """Drains pending writes and stops the background loop."""
    self._closed = True
    if self._loop is None:
      return
    self.flush(timeout=timeout)
    self._loop.call_soon_threadsafe(self._loop.stop)
    if self._thread is not None:
      self._thread.join(timeout=5.0)
    self._loop.close()
    self._loop = None
    self._thread = None
