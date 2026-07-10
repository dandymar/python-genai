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

"""Row-key construction and parsing for the chat history table.

Key scheme (all keys are UTF-8 bytes):

* Turn rows:       ``t#{chat_id}#{turn_index:012d}``
* Chat meta rows:  ``c#{chat_id}``
* User index rows: ``m#{user_id}#{reverse_created_us:020d}#{chat_id}``

A prefix scan on ``t#{chat_id}#`` returns a conversation's turns in
chronological order. A prefix scan on ``m#{user_id}#`` returns the user's
chats newest-created-first (the timestamp is stored reversed). The ``#``
separator is reserved and rejected in ids.
"""

from typing import Tuple

TURN_PREFIX = 't#'
CHAT_META_PREFIX = 'c#'
USER_INDEX_PREFIX = 'm#'

TURN_INDEX_WIDTH = 12
_REVERSE_TS_WIDTH = 20
_MAX_TIMESTAMP_US = 2**63 - 1
_SEPARATOR = '#'


def validate_id(value: str, name: str) -> str:
  """Validates a chat/user id for use inside a row key."""
  if not value:
    raise ValueError(f'{name} must be a non-empty string.')
  if _SEPARATOR in value:
    raise ValueError(f'{name} must not contain "{_SEPARATOR}", got: {value!r}')
  return value


def turn_row_key(chat_id: str, turn_index: int) -> bytes:
  if turn_index < 0:
    raise ValueError(f'turn_index must be >= 0, got {turn_index}')
  return (
      f'{TURN_PREFIX}{chat_id}{_SEPARATOR}{turn_index:0{TURN_INDEX_WIDTH}d}'
  ).encode('utf-8')


def turn_prefix(chat_id: str) -> bytes:
  return f'{TURN_PREFIX}{chat_id}{_SEPARATOR}'.encode('utf-8')


def parse_turn_row_key(key: bytes) -> Tuple[str, int]:
  """Returns (chat_id, turn_index) for a turn row key."""
  text = key.decode('utf-8')
  if not text.startswith(TURN_PREFIX):
    raise ValueError(f'Not a turn row key: {text!r}')
  chat_id, _, index_text = text[len(TURN_PREFIX) :].rpartition(_SEPARATOR)
  if not chat_id:
    raise ValueError(f'Not a turn row key: {text!r}')
  return chat_id, int(index_text)


def chat_meta_row_key(chat_id: str) -> bytes:
  return f'{CHAT_META_PREFIX}{chat_id}'.encode('utf-8')


def user_index_row_key(
    user_id: str, created_at_us: int, chat_id: str
) -> bytes:
  """Key for the per-user chat listing index, newest-created-first."""
  reverse_ts = _MAX_TIMESTAMP_US - created_at_us
  return (
      f'{USER_INDEX_PREFIX}{user_id}{_SEPARATOR}'
      f'{reverse_ts:0{_REVERSE_TS_WIDTH}d}{_SEPARATOR}{chat_id}'
  ).encode('utf-8')


def user_index_prefix(user_id: str) -> bytes:
  return f'{USER_INDEX_PREFIX}{user_id}{_SEPARATOR}'.encode('utf-8')


def parse_user_index_row_key(key: bytes) -> Tuple[str, int, str]:
  """Returns (user_id, created_at_us, chat_id) for a user index row key."""
  text = key.decode('utf-8')
  if not text.startswith(USER_INDEX_PREFIX):
    raise ValueError(f'Not a user index row key: {text!r}')
  user_id, _, rest = text[len(USER_INDEX_PREFIX) :].partition(_SEPARATOR)
  reverse_ts_text, _, chat_id = rest.partition(_SEPARATOR)
  if not user_id or not reverse_ts_text or not chat_id:
    raise ValueError(f'Not a user index row key: {text!r}')
  return user_id, _MAX_TIMESTAMP_US - int(reverse_ts_text), chat_id


def prefix_end(prefix: bytes) -> bytes:
  """Smallest key greater than every key with the given prefix.

  Used to turn a prefix into a (start, end) row range. Trailing 0xff bytes
  cannot be incremented and are dropped.
  """
  out = bytearray(prefix)
  while out and out[-1] == 0xFF:
    out.pop()
  if not out:
    return b''  # Scan to end of table.
  out[-1] += 1
  return bytes(out)
