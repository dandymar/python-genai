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

"""Configuration types for chat history persistence."""

import datetime
from typing import Any, Callable, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict

DEFAULT_TABLE_ID = 'gemini_chat_history'


class BigtableConfig(BaseModel):
  """Configuration for the Cloud Bigtable history store.

  Requires the ``bigtable`` extra: ``pip install google-genai[bigtable]``.
  Credentials come from Application Default Credentials; the data path needs
  ``roles/bigtable.user`` and auto-provisioning additionally needs table
  creation rights on the instance.
  """

  model_config = ConfigDict(extra='forbid')

  project_id: str
  instance_id: str
  table_id: str = DEFAULT_TABLE_ID
  app_profile_id: Optional[str] = None
  auto_provision: bool = True
  retention: Optional[datetime.timedelta] = None
  """If set, applied as a max-age GC policy on the table at provisioning."""


class ChatHistoryConfig(BaseModel):
  """Enables automatic chat history persistence on a ``genai.Client``.

  Attributes:
    store: Where history is written. Either a ``BigtableConfig`` or any
      object implementing ``ChatHistoryStore`` (custom backends, tests).
    failure_mode: ``"open"`` (default) — persistence failures never raise
      into the chat call path; they are reported through ``on_error``.
      ``"closed"`` — a conversation cannot advance past an unpersisted turn:
      the next ``send_message`` on the affected chat raises
      ``ChatHistoryPersistenceError``.
    on_error: Optional callback invoked with a ``ChatHistoryError`` when a
      persistence operation ultimately fails. Called from a background
      thread; must not raise.
    max_pending_writes: Bound on queued background writes before new writes
      are rejected (routed to ``on_error`` in open mode).
  """

  model_config = ConfigDict(arbitrary_types_allowed=True, extra='forbid')

  store: Union[BigtableConfig, Any]
  failure_mode: Literal['open', 'closed'] = 'open'
  on_error: Optional[Callable[[Exception], None]] = None
  max_pending_writes: int = 1024
