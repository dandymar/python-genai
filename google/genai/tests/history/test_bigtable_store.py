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

"""Integration tests for the Bigtable store against a faked data client.

The fake table applies real ``SetCell``/``DeleteAllFromRow`` mutations and
honors real ``ReadRowsQuery`` row ranges over sorted keys, so these tests
exercise the store's actual key scheme and scan logic without a Bigtable
emulator or network.
"""

import pytest

pytest.importorskip('google.cloud.bigtable.data')

from google.cloud.bigtable.data.mutations import DeleteAllFromRow, SetCell

from ... import types
from ...history import _record
from ...history._bigtable import BigtableChatHistoryStore
from ...history._config import BigtableConfig
from ...history._store import ChatMeta


class _FakeCell:

  def __init__(self, value: bytes):
    self.value = value


class _FakeRow:

  def __init__(self, row_key: bytes, cells: dict):
    self.row_key = row_key
    self._cells = cells

  def get_cells(self, family=None, qualifier=None):
    if isinstance(qualifier, str):
      qualifier = qualifier.encode('utf-8')
    value = self._cells.get((family, qualifier))
    return [_FakeCell(value)] if value is not None else []


class _FakeTable:
  """Minimal in-memory stand-in for bigtable.data TableAsync."""

  def __init__(self):
    self.rows: dict[bytes, dict] = {}
    self.closed = False

  async def bulk_mutate_rows(self, entries):
    for entry in entries:
      key = bytes(entry.row_key)
      for mutation in entry.mutations:
        if isinstance(mutation, DeleteAllFromRow):
          self.rows.pop(key, None)
        elif isinstance(mutation, SetCell):
          qualifier = mutation.qualifier
          if isinstance(qualifier, str):
            qualifier = qualifier.encode('utf-8')
          self.rows.setdefault(key, {})[(mutation.family, qualifier)] = bytes(
              mutation.new_value
          )
        else:
          raise NotImplementedError(type(mutation))

  async def read_rows(self, query):
    row_range = query.row_ranges[0]
    start = bytes(row_range.start_key or b'')
    end = bytes(row_range.end_key or b'')
    out = []
    for key in sorted(self.rows):
      if key >= start and (not end or key < end):
        out.append(_FakeRow(key, self.rows[key]))
    return out

  async def read_row(self, key):
    if isinstance(key, str):
      key = key.encode('utf-8')
    if key in self.rows:
      return _FakeRow(key, self.rows[key])
    return None

  async def close(self):
    self.closed = True


def _store_with_fake() -> tuple[BigtableChatHistoryStore, _FakeTable]:
  store = BigtableChatHistoryStore(
      BigtableConfig(
          project_id='proj', instance_id='inst', auto_provision=False
      )
  )
  fake = _FakeTable()
  store._table = fake  # Bypass client construction.
  return store, fake


def _text_record(role: str, text: str) -> _record.TurnRecord:
  return _record.content_to_record(
      types.Content(role=role, parts=[types.Part(text=text)])
  )


def _meta(chat_id: str, user_id=None, created_at_us=1_000) -> ChatMeta:
  return ChatMeta(
      chat_id=chat_id,
      user_id=user_id,
      model='gemini-2.5-pro',
      created_at_us=created_at_us,
      updated_at_us=created_at_us,
      turn_count=0,
  )


async def test_write_and_read_turns_round_trip():
  store, fake = _store_with_fake()
  records = [
      _text_record('user', 'hello'),
      _text_record('model', 'hi there'),
      _text_record('user', 'bye'),
      _text_record('model', 'later'),
  ]
  await store.write_turns(_meta('chat1'), 0, records[:2])
  await store.write_turns(_meta('chat1'), 2, records[2:])

  restored = await store.read_turns('chat1')
  assert restored == records
  # Row keys exist under the expected scheme.
  assert b't#chat1#000000000000' in fake.rows
  assert b't#chat1#000000000003' in fake.rows
  assert b'c#chat1' in fake.rows


async def test_read_turns_respects_start_index():
  store, _ = _store_with_fake()
  records = [_text_record('user', f'm{i}') for i in range(5)]
  await store.write_turns(_meta('chat1'), 0, records)
  tail = await store.read_turns('chat1', start_index=3)
  assert tail == records[3:]


async def test_turns_do_not_leak_across_chats():
  store, _ = _store_with_fake()
  await store.write_turns(_meta('chat1'), 0, [_text_record('user', 'a')])
  await store.write_turns(_meta('chat10'), 0, [_text_record('user', 'b')])
  assert len(await store.read_turns('chat1')) == 1
  assert len(await store.read_turns('chat10')) == 1


async def test_read_meta_round_trip_and_missing():
  store, _ = _store_with_fake()
  meta = _meta('chat1', user_id='u1')
  meta.turn_count = 4
  await store.write_turns(meta, 0, [_text_record('user', 'x')])
  restored = await store.read_meta('chat1')
  assert restored == meta
  assert await store.read_meta('nope') is None


async def test_list_chats_by_user_newest_first():
  store, _ = _store_with_fake()
  await store.write_turns(
      _meta('old_chat', user_id='u1', created_at_us=1_000),
      0,
      [_text_record('user', 'x')],
  )
  await store.write_turns(
      _meta('new_chat', user_id='u1', created_at_us=2_000),
      0,
      [_text_record('user', 'y')],
  )
  await store.write_turns(
      _meta('other_users', user_id='u2', created_at_us=3_000),
      0,
      [_text_record('user', 'z')],
  )
  listed = await store.list_chats(user_id='u1')
  assert [m.chat_id for m in listed] == ['new_chat', 'old_chat']

  all_chats = await store.list_chats()
  assert [m.chat_id for m in all_chats] == [
      'other_users',
      'new_chat',
      'old_chat',
  ]


async def test_index_row_stable_across_updates():
  store, fake = _store_with_fake()
  meta = _meta('chat1', user_id='u1', created_at_us=1_000)
  await store.write_turns(meta, 0, [_text_record('user', 'a')])
  meta.updated_at_us = 9_999
  meta.turn_count = 2
  await store.write_turns(meta, 1, [_text_record('model', 'b')])
  index_keys = [k for k in fake.rows if k.startswith(b'm#u1#')]
  assert len(index_keys) == 1  # Updated in place, not duplicated.


async def test_delete_chat_removes_turns_meta_and_index():
  store, fake = _store_with_fake()
  meta = _meta('chat1', user_id='u1')
  await store.write_turns(meta, 0, [_text_record('user', 'a')] * 3)
  await store.write_turns(_meta('chat2'), 0, [_text_record('user', 'keep')])

  await store.delete_chat('chat1')
  assert all(not k.startswith(b't#chat1#') for k in fake.rows)
  assert b'c#chat1' not in fake.rows
  assert all(not k.startswith(b'm#u1#') for k in fake.rows)
  # Other chats untouched.
  assert len(await store.read_turns('chat2')) == 1


async def test_ensure_provisioned_skips_when_disabled(monkeypatch):
  store, _ = _store_with_fake()
  calls = []
  monkeypatch.setattr(
      store, '_provision_sync', lambda: calls.append(1), raising=True
  )
  await store.ensure_provisioned()
  assert calls == []  # auto_provision=False


async def test_ensure_provisioned_runs_once(monkeypatch):
  store = BigtableChatHistoryStore(
      BigtableConfig(project_id='proj', instance_id='inst')
  )
  calls = []
  monkeypatch.setattr(
      store, '_provision_sync', lambda: calls.append(1), raising=True
  )
  await store.ensure_provisioned()
  await store.ensure_provisioned()
  assert calls == [1]
