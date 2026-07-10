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

"""Tests for the background history recorder."""

import asyncio
import threading

from ...history._recorder import HistoryRecorder


def test_submit_and_flush():
  recorder = HistoryRecorder()
  results = []

  async def work(value):
    results.append(value)

  try:
    recorder.submit(work(1))
    recorder.submit(work(2))
    assert recorder.flush(timeout=5.0)
    assert sorted(results) == [1, 2]
  finally:
    recorder.close()


def test_failures_route_to_callbacks_not_caller():
  global_errors = []
  local_errors = []
  recorder = HistoryRecorder(on_error=global_errors.append)

  async def boom():
    raise ValueError('store down')

  try:
    recorder.submit(boom(), on_failure=local_errors.append)
    assert recorder.flush(timeout=5.0)
    assert len(global_errors) == 1
    assert len(local_errors) == 1
    assert 'store down' in str(local_errors[0])
  finally:
    recorder.close()


def test_queue_full_drops_and_reports():
  errors = []
  recorder = HistoryRecorder(max_pending=1, on_error=errors.append)
  release = threading.Event()

  async def blocked():
    while not release.is_set():
      await asyncio.sleep(0.01)

  async def dropped():
    pass  # pragma: no cover - must never run.

  try:
    recorder.submit(blocked())
    recorder.submit(dropped())  # Queue full: dropped, reported.
    assert len(errors) == 1
    assert 'queue is full' in str(errors[0])
    release.set()
    assert recorder.flush(timeout=5.0)
  finally:
    release.set()
    recorder.close()


def test_run_sync_returns_result():
  recorder = HistoryRecorder()

  async def compute():
    return 41 + 1

  try:
    assert recorder.run_sync(compute()) == 42
  finally:
    recorder.close()


async def test_run_async_awaitable_from_other_loop():
  recorder = HistoryRecorder()

  async def compute():
    return 'ok'

  try:
    assert await recorder.run_async(compute()) == 'ok'
  finally:
    recorder.close()


def test_close_drains_pending_writes():
  recorder = HistoryRecorder()
  results = []

  async def slow():
    await asyncio.sleep(0.05)
    results.append('landed')

  recorder.submit(slow())
  recorder.close()
  assert results == ['landed']
