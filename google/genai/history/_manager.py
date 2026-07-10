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

"""Orchestration between chat sessions and the history store."""

import json
import time
import uuid
from typing import Any, Awaitable, Optional, Sequence, Union

from .. import types
from ._config import BigtableConfig, ChatHistoryConfig
from ._errors import ChatHistoryPersistenceError, ChatNotFoundError
from ._keys import validate_id
from ._record import TurnRecord, content_to_record, record_to_content
from ._recorder import HistoryRecorder
from ._store import ChatHistoryStore, ChatMeta


def _now_us() -> int:
  return time.time_ns() // 1_000


def _dump_config(
    config: Optional[types.GenerateContentConfigOrDict],
) -> Optional[dict[str, Any]]:
  """Best-effort JSON-safe dump of a chat config for later resume.

  Configs holding non-serializable values (e.g. Python callables as tools)
  are stored as None; resume() then requires an explicit config.
  """
  if config is None:
    return None
  try:
    if isinstance(config, dict):
      dumped = types.GenerateContentConfig.model_validate(config).model_dump(
          mode='json', exclude_none=True
      )
    else:
      dumped = config.model_dump(mode='json', exclude_none=True)
    json.dumps(dumped)
    return dumped
  except Exception:  # noqa: BLE001 - undumpable configs degrade gracefully.
    return None


class _ChatHistorySession:
  """Binds one live chat to the store: ids, turn counter, failure state."""

  def __init__(
      self,
      manager: 'ChatHistoryManager',
      meta: ChatMeta,
      *,
      next_index: int = 0,
  ):
    self._manager = manager
    self._meta = meta
    self._next_index = next_index
    self._persist_error: Optional[Exception] = None

  @property
  def chat_id(self) -> str:
    return self._meta.chat_id

  def on_history_appended(
      self,
      input_contents: Sequence[types.Content],
      output_contents: Sequence[types.Content],
      is_valid: bool,
  ) -> None:
    """Called by the chat after new history entries are appended."""
    if (
        self._manager.failure_mode == 'closed'
        and self._persist_error is not None
    ):
      error = self._persist_error
      raise ChatHistoryPersistenceError(
          f'A prior turn of chat {self.chat_id!r} failed to persist and'
          f' failure_mode is "closed": {error}',
          chat_id=self.chat_id,
      ) from error

    try:
      records = [
          content_to_record(content, is_valid=is_valid)
          for content in list(input_contents) + list(output_contents)
      ]
    except Exception as exc:  # noqa: BLE001 - never break an open-mode chat.
      self._manager.recorder.report_failure(exc, self._on_persist_failure)
      if self._manager.failure_mode == 'closed':
        raise ChatHistoryPersistenceError(
            f'Failed to serialize turn {self._next_index} of chat'
            f' {self.chat_id!r}: {exc}',
            chat_id=self.chat_id,
            turn_index=self._next_index,
        ) from exc
      return
    if not records:
      return
    base_index = self._next_index
    self._next_index += len(records)

    now = _now_us()
    if self._meta.created_at_us == 0:
      self._meta.created_at_us = now
    self._meta.updated_at_us = now
    self._meta.turn_count = self._next_index

    self._manager.recorder.submit(
        self._manager.store.write_turns(
            self._meta.model_copy(deep=True), base_index, records
        ),
        on_failure=self._on_persist_failure,
    )

    if self._manager.failure_mode == 'closed':
      # A conversation must not advance past an unpersisted turn: wait for
      # the write (and everything before it) to land before returning.
      if not self._manager.recorder.flush(timeout=60.0):
        self._persist_error = self._persist_error or TimeoutError(
            'Timed out waiting for history writes to flush.'
        )
      if self._persist_error is not None:
        error = self._persist_error
        raise ChatHistoryPersistenceError(
            f'Failed to persist turn {base_index} of chat'
            f' {self.chat_id!r}: {error}',
            chat_id=self.chat_id,
            turn_index=base_index,
        ) from error

  def _on_persist_failure(self, exc: Exception) -> None:
    self._persist_error = exc


class ChatHistoryManager:
  """Owns the store and recorder for one ``genai.Client``."""

  def __init__(self, config: ChatHistoryConfig):
    self._config = config
    self.store = self._build_store(config.store)
    self.recorder = HistoryRecorder(
        max_pending=config.max_pending_writes,
        on_error=config.on_error,
    )
    self._provisioned = False

  @staticmethod
  def _build_store(
      store_config: Union[BigtableConfig, ChatHistoryStore],
  ) -> ChatHistoryStore:
    if isinstance(store_config, ChatHistoryStore):
      return store_config
    if isinstance(store_config, BigtableConfig):
      from ._bigtable import BigtableChatHistoryStore

      return BigtableChatHistoryStore(store_config)
    raise TypeError(
        'ChatHistoryConfig.store must be a BigtableConfig or a'
        f' ChatHistoryStore, got {type(store_config)}.'
    )

  @property
  def failure_mode(self) -> str:
    return self._config.failure_mode

  def _ensure_provisioned(self) -> None:
    if not self._provisioned:
      self.recorder.run_sync(self.store.ensure_provisioned())
      self._provisioned = True

  async def _ensure_provisioned_async(self) -> None:
    if not self._provisioned:
      await self.recorder.run_async(self.store.ensure_provisioned())
      self._provisioned = True

  def create_session(
      self,
      *,
      model: str,
      config: Optional[types.GenerateContentConfigOrDict] = None,
      chat_id: Optional[str] = None,
      user_id: Optional[str] = None,
  ) -> _ChatHistorySession:
    """Creates the session binding for a new chat."""
    chat_id = (
        validate_id(chat_id, 'chat_id') if chat_id else uuid.uuid4().hex
    )
    if user_id is not None:
      validate_id(user_id, 'user_id')
    self._ensure_provisioned()
    meta = ChatMeta(
        chat_id=chat_id,
        user_id=user_id,
        model=model,
        config=_dump_config(config),
    )
    return _ChatHistorySession(self, meta)

  def _load(self, chat_id: str) -> tuple[ChatMeta, list[TurnRecord]]:
    async def _read() -> tuple[Optional[ChatMeta], list[TurnRecord]]:
      meta = await self.store.read_meta(chat_id)
      turns = await self.store.read_turns(chat_id)
      return meta, turns

    self._ensure_provisioned()
    meta, turns = self.recorder.run_sync(_read())
    if meta is None:
      raise ChatNotFoundError(
          f'No stored chat with id {chat_id!r}.', chat_id=chat_id
      )
    return meta, turns

  def load_chat(
      self, chat_id: str
  ) -> tuple[ChatMeta, list[types.Content], _ChatHistorySession]:
    """Loads meta + contents and a continuation session for resume()."""
    meta, turns = self._load(chat_id)
    contents = [record_to_content(record) for record in turns]
    session = _ChatHistorySession(self, meta, next_index=len(turns))
    return meta, contents, session

  def get_history(self, chat_id: str) -> list[types.Content]:
    _, turns = self._load(chat_id)
    return [record_to_content(record) for record in turns]

  def list_chats(self, *, user_id: Optional[str] = None) -> list[ChatMeta]:
    self._ensure_provisioned()
    return self.recorder.run_sync(self.store.list_chats(user_id=user_id))

  def delete_chat(self, chat_id: str) -> None:
    self._ensure_provisioned()
    self.recorder.run_sync(self.store.delete_chat(chat_id))

  # Async twins, awaitable from the caller's own event loop.

  async def load_chat_async(
      self, chat_id: str
  ) -> tuple[ChatMeta, list[types.Content], _ChatHistorySession]:
    await self._ensure_provisioned_async()
    meta = await self.recorder.run_async(self.store.read_meta(chat_id))
    if meta is None:
      raise ChatNotFoundError(
          f'No stored chat with id {chat_id!r}.', chat_id=chat_id
      )
    turns = await self.recorder.run_async(self.store.read_turns(chat_id))
    contents = [record_to_content(record) for record in turns]
    session = _ChatHistorySession(self, meta, next_index=len(turns))
    return meta, contents, session

  async def get_history_async(self, chat_id: str) -> list[types.Content]:
    _, contents, _ = await self.load_chat_async(chat_id)
    return contents

  async def list_chats_async(
      self, *, user_id: Optional[str] = None
  ) -> list[ChatMeta]:
    await self._ensure_provisioned_async()
    return await self.recorder.run_async(
        self.store.list_chats(user_id=user_id)
    )

  async def delete_chat_async(self, chat_id: str) -> None:
    await self._ensure_provisioned_async()
    await self.recorder.run_async(self.store.delete_chat(chat_id))

  def flush(self, *, timeout: Optional[float] = None) -> bool:
    """Blocks until queued history writes have been persisted."""
    return self.recorder.flush(timeout=timeout)

  def close(self) -> None:
    """Flushes pending writes and releases store resources."""
    self.recorder.run_sync(self.store.aclose())
    self.recorder.close()
