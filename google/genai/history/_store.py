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

"""Storage interface for chat history, plus an in-memory implementation.

``ChatHistoryStore`` is the storage seam: the SDK only talks to this
interface. ``BigtableChatHistoryStore`` (see ``_bigtable.py``) is the
production implementation; ``InMemoryChatHistoryStore`` backs tests and
local prototyping. All methods are coroutines and are only ever invoked on
the history recorder's event loop.
"""

import abc
import copy
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from ._record import TurnRecord


class ChatMeta(BaseModel):
  """Stored metadata about one chat."""

  chat_id: str
  user_id: Optional[str] = None
  model: Optional[str] = None
  config: Optional[dict[str, Any]] = None
  """JSON-safe dump of the chat's GenerateContentConfig, when dumpable."""
  created_at_us: int = 0
  updated_at_us: int = 0
  turn_count: int = 0
  title: Optional[str] = None


class ChatHistoryStore(abc.ABC):
  """Abstract storage backend for chat history."""

  @abc.abstractmethod
  async def ensure_provisioned(self) -> None:
    """Creates or verifies backing storage. Idempotent."""

  @abc.abstractmethod
  async def write_turns(
      self, meta: ChatMeta, base_index: int, records: Sequence[TurnRecord]
  ) -> None:
    """Appends turn records starting at ``base_index`` and upserts meta."""

  @abc.abstractmethod
  async def read_turns(
      self, chat_id: str, *, start_index: int = 0
  ) -> list[TurnRecord]:
    """Returns a chat's turns in chronological order."""

  @abc.abstractmethod
  async def read_meta(self, chat_id: str) -> Optional[ChatMeta]:
    """Returns a chat's metadata, or None if unknown."""

  @abc.abstractmethod
  async def list_chats(
      self, *, user_id: Optional[str] = None
  ) -> list[ChatMeta]:
    """Lists chats, newest-created-first when ``user_id`` is given."""

  @abc.abstractmethod
  async def delete_chat(self, chat_id: str) -> None:
    """Deletes a chat's turns, metadata, and index entries."""

  async def aclose(self) -> None:
    """Releases backend resources. Default: no-op."""


class InMemoryChatHistoryStore(ChatHistoryStore):
  """Dict-backed store for tests and local prototyping."""

  def __init__(self) -> None:
    self.provision_calls = 0
    self._turns: dict[str, dict[int, TurnRecord]] = {}
    self._metas: dict[str, ChatMeta] = {}

  async def ensure_provisioned(self) -> None:
    self.provision_calls += 1

  async def write_turns(
      self, meta: ChatMeta, base_index: int, records: Sequence[TurnRecord]
  ) -> None:
    chat_turns = self._turns.setdefault(meta.chat_id, {})
    for offset, record in enumerate(records):
      chat_turns[base_index + offset] = copy.deepcopy(record)
    self._metas[meta.chat_id] = meta.model_copy(deep=True)

  async def read_turns(
      self, chat_id: str, *, start_index: int = 0
  ) -> list[TurnRecord]:
    chat_turns = self._turns.get(chat_id, {})
    return [
        copy.deepcopy(chat_turns[i])
        for i in sorted(chat_turns)
        if i >= start_index
    ]

  async def read_meta(self, chat_id: str) -> Optional[ChatMeta]:
    meta = self._metas.get(chat_id)
    return meta.model_copy(deep=True) if meta else None

  async def list_chats(
      self, *, user_id: Optional[str] = None
  ) -> list[ChatMeta]:
    metas = [
        meta.model_copy(deep=True)
        for meta in self._metas.values()
        if user_id is None or meta.user_id == user_id
    ]
    metas.sort(key=lambda m: m.created_at_us, reverse=True)
    return metas

  async def delete_chat(self, chat_id: str) -> None:
    self._turns.pop(chat_id, None)
    self._metas.pop(chat_id, None)
