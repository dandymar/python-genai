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

"""Cloud Bigtable implementation of ``ChatHistoryStore``.

Uses the async data client (``google.cloud.bigtable.data``) for all reads
and writes, and the admin client once for idempotent table provisioning.
One shared table holds three row types distinguished by key prefix (see
``_keys.py``). Requires ``pip install google-genai[bigtable]``. Respects
``BIGTABLE_EMULATOR_HOST``.
"""

import asyncio
import json
import time
from typing import Any, Optional, Sequence

from ._config import BigtableConfig
from ._errors import ChatHistorySetupError
from ._keys import (
    chat_meta_row_key,
    prefix_end,
    turn_prefix,
    turn_row_key,
    user_index_prefix,
    user_index_row_key,
)
from ._record import TurnRecord
from ._store import ChatHistoryStore, ChatMeta

_TURN_FAMILY = 'turn'
_META_FAMILY = 'meta'
_CONTENT_QUALIFIER = b'content'
_ROLE_QUALIFIER = b'role'
_TS_QUALIFIER = b'ts'
_META_QUALIFIER = b'meta'

_MISSING_DEP_MESSAGE = (
    'Chat history persistence on Bigtable requires the google-cloud-bigtable'
    ' package. Install it with: pip install "google-genai[bigtable]"'
)


def _import_data():  # type: ignore[no-untyped-def]
  try:
    from google.cloud.bigtable import data as bigtable_data
  except ImportError as exc:
    raise ChatHistorySetupError(_MISSING_DEP_MESSAGE) from exc
  return bigtable_data


class BigtableChatHistoryStore(ChatHistoryStore):
  """Chat history persistence on Cloud Bigtable."""

  def __init__(self, config: BigtableConfig):
    self._config = config
    self._client: Optional[Any] = None
    self._table: Optional[Any] = None
    self._provision_lock = asyncio.Lock()
    self._provisioned = False

  async def _get_table(self) -> Any:
    """Lazily creates the async data client on the recorder loop."""
    if self._table is None:
      bigtable_data = _import_data()
      self._client = bigtable_data.BigtableDataClientAsync(
          project=self._config.project_id
      )
      kwargs = {}
      if self._config.app_profile_id:
        kwargs['app_profile_id'] = self._config.app_profile_id
      self._table = self._client.get_table(
          self._config.instance_id, self._config.table_id, **kwargs
      )
    return self._table

  def _provision_sync(self) -> None:
    """Creates the table and column families via the admin client."""
    try:
      from google.api_core import exceptions as api_exceptions
      from google.cloud import bigtable as bigtable_admin
      from google.cloud.bigtable import column_family
    except ImportError as exc:
      raise ChatHistorySetupError(_MISSING_DEP_MESSAGE) from exc

    admin_client = bigtable_admin.Client(
        project=self._config.project_id, admin=True
    )
    try:
      instance = admin_client.instance(self._config.instance_id)
      table = instance.table(self._config.table_id)

      gc_rule: Any = column_family.MaxVersionsGCRule(1)
      if self._config.retention is not None:
        gc_rule = column_family.GCRuleUnion(
            rules=[gc_rule, column_family.MaxAgeGCRule(self._config.retention)]
        )

      try:
        table.create(
            column_families={_TURN_FAMILY: gc_rule, _META_FAMILY: gc_rule}
        )
      except api_exceptions.Conflict:
        pass  # Another process provisioned first; that is success.
      except api_exceptions.NotFound as exc:
        raise ChatHistorySetupError(
            f'Bigtable instance {self._config.instance_id!r} was not found'
            f' in project {self._config.project_id!r}. Create it first, for'
            ' example: gcloud bigtable instances create'
            f' {self._config.instance_id} --display-name=chat-history'
            ' --cluster-config=id=chat-history-c1,zone=us-central1-b,nodes=1'
        ) from exc
      except api_exceptions.PermissionDenied as exc:
        raise ChatHistorySetupError(
            'Missing permission to create the history table. Either grant'
            ' table-creation rights, or pre-create the table and set'
            ' auto_provision=False. Pre-create with: cbt -project'
            f' {self._config.project_id} -instance'
            f' {self._config.instance_id} createtable'
            f' {self._config.table_id} families={_TURN_FAMILY},{_META_FAMILY}'
        ) from exc
    finally:
      admin_client.close()

  async def ensure_provisioned(self) -> None:
    if self._provisioned:
      return
    async with self._provision_lock:
      if self._provisioned:
        return
      if self._config.auto_provision:
        await asyncio.to_thread(self._provision_sync)
      self._provisioned = True

  async def write_turns(
      self, meta: ChatMeta, base_index: int, records: Sequence[TurnRecord]
  ) -> None:
    bigtable_data = _import_data()
    table = await self._get_table()
    now_us = time.time_ns() // 1_000

    entries = []
    for offset, record in enumerate(records):
      entries.append(
          bigtable_data.RowMutationEntry(
              turn_row_key(meta.chat_id, base_index + offset),
              [
                  bigtable_data.SetCell(
                      _TURN_FAMILY, _CONTENT_QUALIFIER, record.to_json_bytes()
                  ),
                  bigtable_data.SetCell(
                      _TURN_FAMILY,
                      _ROLE_QUALIFIER,
                      (record.role or '').encode('utf-8'),
                  ),
                  bigtable_data.SetCell(
                      _TURN_FAMILY, _TS_QUALIFIER, str(now_us).encode('utf-8')
                  ),
              ],
          )
      )

    meta_bytes = meta.model_dump_json(exclude_none=True).encode('utf-8')
    entries.append(
        bigtable_data.RowMutationEntry(
            chat_meta_row_key(meta.chat_id),
            [bigtable_data.SetCell(_META_FAMILY, _META_QUALIFIER, meta_bytes)],
        )
    )
    if meta.user_id:
      # Keyed by created_at (stable per chat), so updates overwrite the same
      # index row instead of accumulating one per turn.
      entries.append(
          bigtable_data.RowMutationEntry(
              user_index_row_key(
                  meta.user_id, meta.created_at_us, meta.chat_id
              ),
              [
                  bigtable_data.SetCell(
                      _META_FAMILY, _META_QUALIFIER, meta_bytes
                  )
              ],
          )
      )

    await table.bulk_mutate_rows(entries)

  async def read_turns(
      self, chat_id: str, *, start_index: int = 0
  ) -> list[TurnRecord]:
    bigtable_data = _import_data()
    table = await self._get_table()
    prefix = turn_prefix(chat_id)
    query = bigtable_data.ReadRowsQuery(
        row_ranges=bigtable_data.RowRange(
            start_key=turn_row_key(chat_id, start_index),
            end_key=prefix_end(prefix),
            end_is_inclusive=False,
        )
    )
    records = []
    for row in await table.read_rows(query):
      cells = row.get_cells(family=_TURN_FAMILY, qualifier=_CONTENT_QUALIFIER)
      if cells:
        records.append(TurnRecord.from_json_bytes(cells[0].value))
    return records

  async def read_meta(self, chat_id: str) -> Optional[ChatMeta]:
    table = await self._get_table()
    row = await table.read_row(chat_meta_row_key(chat_id))
    if row is None:
      return None
    cells = row.get_cells(family=_META_FAMILY, qualifier=_META_QUALIFIER)
    if not cells:
      return None
    return ChatMeta.model_validate(json.loads(cells[0].value.decode('utf-8')))

  async def list_chats(
      self, *, user_id: Optional[str] = None
  ) -> list[ChatMeta]:
    bigtable_data = _import_data()
    table = await self._get_table()
    if user_id is not None:
      prefix = user_index_prefix(user_id)
    else:
      prefix = chat_meta_row_key('')
    query = bigtable_data.ReadRowsQuery(
        row_ranges=bigtable_data.RowRange(
            start_key=prefix,
            end_key=prefix_end(prefix),
            end_is_inclusive=False,
        )
    )
    metas = []
    for row in await table.read_rows(query):
      cells = row.get_cells(family=_META_FAMILY, qualifier=_META_QUALIFIER)
      if cells:
        metas.append(
            ChatMeta.model_validate(json.loads(cells[0].value.decode('utf-8')))
        )
    if user_id is None:
      # The c# scan is keyed by chat id; order it newest-created-first to
      # match the user-index scan's natural order.
      metas.sort(key=lambda m: m.created_at_us, reverse=True)
    return metas

  async def delete_chat(self, chat_id: str) -> None:
    bigtable_data = _import_data()
    table = await self._get_table()

    meta = await self.read_meta(chat_id)

    prefix = turn_prefix(chat_id)
    query = bigtable_data.ReadRowsQuery(
        row_ranges=bigtable_data.RowRange(
            start_key=prefix,
            end_key=prefix_end(prefix),
            end_is_inclusive=False,
        )
    )
    delete_keys = [row.row_key for row in await table.read_rows(query)]
    delete_keys.append(chat_meta_row_key(chat_id))
    if meta is not None and meta.user_id:
      delete_keys.append(
          user_index_row_key(meta.user_id, meta.created_at_us, chat_id)
      )

    entries = [
        bigtable_data.RowMutationEntry(
            key, [bigtable_data.DeleteAllFromRow()]
        )
        for key in delete_keys
    ]
    if entries:
      await table.bulk_mutate_rows(entries)

  async def aclose(self) -> None:
    if self._table is not None:
      await self._table.close()
      self._table = None
    if self._client is not None:
      await self._client.close()
      self._client = None
