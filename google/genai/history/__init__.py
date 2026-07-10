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

"""Automatic chat history persistence for the Gemini API SDK (Preview).

Enable by passing ``chat_history=ChatHistoryConfig(...)`` to
``genai.Client``. See ``ChatHistoryConfig`` and ``BigtableConfig``.
"""

from ._config import BigtableConfig, ChatHistoryConfig, DEFAULT_TABLE_ID
from ._errors import (
    ChatHistoryError,
    ChatHistoryPersistenceError,
    ChatHistorySetupError,
    ChatNotFoundError,
)
from ._record import SCHEMA_VERSION, TurnRecord, content_to_record, record_to_content
from ._store import ChatHistoryStore, ChatMeta, InMemoryChatHistoryStore

__all__ = [
    'BigtableConfig',
    'ChatHistoryConfig',
    'ChatHistoryError',
    'ChatHistoryPersistenceError',
    'ChatHistorySetupError',
    'ChatHistoryStore',
    'ChatMeta',
    'ChatNotFoundError',
    'DEFAULT_TABLE_ID',
    'InMemoryChatHistoryStore',
    'SCHEMA_VERSION',
    'TurnRecord',
    'content_to_record',
    'record_to_content',
]
