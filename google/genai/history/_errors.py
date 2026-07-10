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

"""Errors raised by the chat history persistence feature."""

from typing import Optional


class ChatHistoryError(Exception):
  """Base error for chat history persistence.

  Attributes:
    chat_id: The chat the error relates to, if known.
    turn_index: The first turn index of the failed write, if applicable.
  """

  def __init__(
      self,
      message: str,
      *,
      chat_id: Optional[str] = None,
      turn_index: Optional[int] = None,
  ):
    super().__init__(message)
    self.chat_id = chat_id
    self.turn_index = turn_index


class ChatHistorySetupError(ChatHistoryError):
  """Raised when the history store is missing, misconfigured, or unusable."""


class ChatHistoryPersistenceError(ChatHistoryError):
  """Raised in ``failure_mode="closed"`` when a turn could not be persisted."""


class ChatNotFoundError(ChatHistoryError):
  """Raised when a chat id has no stored history."""
