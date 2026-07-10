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

"""Tests for history row-key construction and parsing."""

import pytest

from ...history import _keys


def test_turn_row_key_round_trip():
  key = _keys.turn_row_key('chat1', 42)
  assert key == b't#chat1#000000000042'
  assert _keys.parse_turn_row_key(key) == ('chat1', 42)


def test_turn_keys_sort_chronologically():
  keys = [_keys.turn_row_key('chat1', i) for i in (0, 1, 9, 10, 11, 100, 999)]
  assert keys == sorted(keys)


def test_turn_prefix_covers_only_that_chat():
  prefix = _keys.turn_prefix('chat1')
  assert _keys.turn_row_key('chat1', 0).startswith(prefix)
  assert not _keys.turn_row_key('chat10', 0).startswith(prefix)


def test_chat_meta_row_key():
  assert _keys.chat_meta_row_key('abc') == b'c#abc'


def test_user_index_round_trip_and_ordering():
  older = _keys.user_index_row_key('u1', 1_000, 'chat_old')
  newer = _keys.user_index_row_key('u1', 2_000, 'chat_new')
  # Reverse timestamps: newer chats sort first.
  assert newer < older
  assert _keys.parse_user_index_row_key(older) == ('u1', 1_000, 'chat_old')
  assert _keys.parse_user_index_row_key(newer) == ('u1', 2_000, 'chat_new')


def test_user_index_prefix_isolates_users():
  prefix = _keys.user_index_prefix('u1')
  assert _keys.user_index_row_key('u1', 5, 'c').startswith(prefix)
  assert not _keys.user_index_row_key('u10', 5, 'c').startswith(prefix)


def test_validate_id_rejects_separator_and_empty():
  with pytest.raises(ValueError):
    _keys.validate_id('a#b', 'chat_id')
  with pytest.raises(ValueError):
    _keys.validate_id('', 'chat_id')
  assert _keys.validate_id('ok-id_1', 'chat_id') == 'ok-id_1'


def test_prefix_end():
  assert _keys.prefix_end(b'abc') == b'abd'
  assert _keys.prefix_end(b'ab\xff') == b'ac'
  assert _keys.prefix_end(b'\xff\xff') == b''
  prefix = _keys.turn_prefix('chat1')
  end = _keys.prefix_end(prefix)
  assert prefix < _keys.turn_row_key('chat1', 10**11) < end
