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

"""End-to-end persistence tests through real Chat objects.

The model backend is faked (no network); the persistence path — the
``record_history`` hook, session, recorder, and store — is real, using the
in-memory store. This is the mocked-integration analog of the emulator
tests planned for CI.
"""

import collections

import pytest

from ... import types
from ...chats import AsyncChats, Chats
from ...history import (
    ChatHistoryConfig,
    ChatHistoryPersistenceError,
    ChatNotFoundError,
    InMemoryChatHistoryStore,
)
from ...history._manager import ChatHistoryManager
from ...models import AsyncModels, Models


def _dump(contents):
  """Class-insensitive comparison form (UserContent vs Content)."""
  return [c.model_dump(mode='json', exclude_none=True) for c in contents]


def _response(
    text=None, *, parts=None, finish_reason='STOP', afc_history=None
):
  content = types.Content(
      role='model',
      parts=parts if parts is not None else [types.Part(text=text)],
  )
  return types.GenerateContentResponse(
      candidates=[
          types.Candidate(content=content, finish_reason=finish_reason)
      ],
      automatic_function_calling_history=afc_history,
  )


class _FakeModels(Models):
  """Canned-response stand-in; must be a Models instance for isinstance
  checks on the streaming path."""

  def __init__(self, responses):
    # Deliberately skips Models.__init__: no api client is needed.
    self._responses = collections.deque(responses)

  def generate_content(self, *, model, contents, config=None):
    return self._responses.popleft()

  def generate_content_stream(self, *, model, contents, config=None):
    chunks = self._responses.popleft()
    yield from chunks


class _FakeAsyncModels(AsyncModels):

  def __init__(self, responses):
    self._responses = collections.deque(responses)

  async def generate_content(self, *, model, contents, config=None):
    return self._responses.popleft()

  async def generate_content_stream(self, *, model, contents, config=None):
    chunks = self._responses.popleft()

    async def gen():
      for chunk in chunks:
        yield chunk

    return gen()


class _FailingStore(InMemoryChatHistoryStore):

  async def write_turns(self, meta, base_index, records):
    raise ConnectionError('bigtable unavailable')


def _make_chats(responses, *, store=None, **config_kwargs):
  store = store if store is not None else InMemoryChatHistoryStore()
  manager = ChatHistoryManager(
      ChatHistoryConfig(store=store, **config_kwargs)
  )
  chats = Chats(modules=_FakeModels(responses), history_manager=manager)
  return chats, manager, store


def test_send_message_persists_turns():
  chats, manager, store = _make_chats(
      [_response('hi!'), _response('a story...')]
  )
  chat = chats.create(model='gemini-2.5-pro', user_id='user-42')
  chat.send_message('hello')
  chat.send_message('tell me a story')
  assert manager.flush(timeout=5.0)

  saved = chats.get_history(chat.id)
  assert _dump(saved) == _dump(chat.get_history())
  assert [c.role for c in saved] == ['user', 'model', 'user', 'model']
  assert saved[1].parts[0].text == 'hi!'

  meta = manager.recorder.run_sync(store.read_meta(chat.id))
  assert meta.turn_count == 4
  assert meta.user_id == 'user-42'
  assert meta.model == 'gemini-2.5-pro'


def test_streaming_persists_aggregated_turns():
  chunks = [
      _response('once ', finish_reason=None),
      _response('upon a time', finish_reason='STOP'),
  ]
  chats, manager, _ = _make_chats([chunks])
  chat = chats.create(model='gemini-2.5-pro')
  consumed = list(chat.send_message_stream('story please'))
  assert len(consumed) == 2
  assert manager.flush(timeout=5.0)

  saved = chats.get_history(chat.id)
  # Persisted history mirrors the in-memory comprehensive history exactly
  # (user turn + one content per streamed chunk).
  assert _dump(saved) == _dump(chat.get_history())
  assert [c.role for c in saved] == ['user', 'model', 'model']


def test_automatic_function_calling_turns_persisted():
  user_turn = types.Content(role='user', parts=[types.Part(text='weather?')])
  fc_turn = types.Content(
      role='model',
      parts=[
          types.Part(
              function_call=types.FunctionCall(name='get_weather', args={})
          )
      ],
  )
  fr_turn = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='get_weather', response={'temp': 55}
              )
          )
      ],
  )
  chats, manager, _ = _make_chats(
      [_response('55 and raining', afc_history=[user_turn, fc_turn, fr_turn])]
  )
  chat = chats.create(model='gemini-2.5-pro')
  chat.send_message('weather?')
  assert manager.flush(timeout=5.0)

  saved = chats.get_history(chat.id)
  assert _dump(saved) == _dump(chat.get_history())
  # All AFC intermediate turns are persisted, in order.
  assert [c.role for c in saved] == ['user', 'model', 'user', 'model']
  assert saved[1].parts[0].function_call.name == 'get_weather'
  assert saved[2].parts[0].function_response.name == 'get_weather'


def test_resume_restores_history_and_continues_indexing():
  chats, manager, store = _make_chats(
      [_response('hi!'), _response('welcome back')]
  )
  chat = chats.create(model='gemini-2.5-pro', user_id='u1')
  chat.send_message('hello')
  assert manager.flush(timeout=5.0)
  chat_id = chat.id

  # Fresh Chats facade over the same store: simulates a new process.
  chats2 = Chats(
      modules=_FakeModels([_response('welcome back')]),
      history_manager=manager,
  )
  resumed = chats2.resume(chat_id)
  assert resumed.id == chat_id
  assert _dump(resumed.get_history()) == _dump(chat.get_history())

  resumed.send_message('I am back')
  assert manager.flush(timeout=5.0)
  saved = chats2.get_history(chat_id)
  assert len(saved) == 4  # Appended after the restored turns, no overlap.
  meta = manager.recorder.run_sync(store.read_meta(chat_id))
  assert meta.turn_count == 4


def test_resume_unknown_chat_raises():
  chats, _, _ = _make_chats([])
  with pytest.raises(ChatNotFoundError):
    chats.resume('does-not-exist')


def test_invalid_model_turn_persisted_and_curated_on_resume():
  # Empty candidates -> invalid turn recorded as empty model content.
  invalid = types.GenerateContentResponse(candidates=[])
  chats, manager, _ = _make_chats([invalid, _response('recovered')])
  chat = chats.create(model='gemini-2.5-pro')
  chat.send_message('first')
  chat.send_message('second')
  assert manager.flush(timeout=5.0)

  resumed = Chats(
      modules=_FakeModels([]), history_manager=manager
  ).resume(chat.id)
  assert _dump(resumed.get_history()) == _dump(chat.get_history())
  # Curated history re-derivation drops the invalid turn and its input.
  assert _dump(resumed.get_history(curated=True)) == _dump(
      chat.get_history(curated=True)
  )
  assert len(resumed.get_history(curated=True)) == 2


def test_list_and_delete():
  chats, manager, _ = _make_chats([_response('a'), _response('b')])
  chat_a = chats.create(model='gemini-2.5-pro', user_id='u1')
  chat_a.send_message('x')
  chat_b = chats.create(model='gemini-2.5-pro', user_id='u1')
  chat_b.send_message('y')
  assert manager.flush(timeout=5.0)

  listed = chats.list(user_id='u1')
  assert {m.chat_id for m in listed} == {chat_a.id, chat_b.id}

  chats.delete(chat_a.id)
  assert [m.chat_id for m in chats.list(user_id='u1')] == [chat_b.id]
  with pytest.raises(ChatNotFoundError):
    chats.get_history(chat_a.id)


def test_fail_open_never_breaks_the_chat():
  errors = []
  chats, manager, _ = _make_chats(
      [_response('still works'), _response('again')],
      store=_FailingStore(),
      on_error=errors.append,
  )
  chat = chats.create(model='gemini-2.5-pro')
  response = chat.send_message('hello')  # Must not raise.
  assert response.candidates[0].content.parts[0].text == 'still works'
  manager.flush(timeout=5.0)
  assert errors and isinstance(errors[0], ConnectionError)
  # Conversation continues in memory despite the dead store.
  chat.send_message('more')
  assert len(chat.get_history()) == 4


def test_fail_closed_raises_on_unpersisted_turn():
  chats, _, _ = _make_chats(
      [_response('never persisted')],
      store=_FailingStore(),
      failure_mode='closed',
  )
  chat = chats.create(model='gemini-2.5-pro')
  with pytest.raises(ChatHistoryPersistenceError):
    chat.send_message('hello')


def test_fail_closed_passes_when_store_healthy():
  chats, manager, _ = _make_chats(
      [_response('persisted')], failure_mode='closed'
  )
  chat = chats.create(model='gemini-2.5-pro')
  chat.send_message('hello')
  # Closed mode flushes inline, so the write has already landed.
  assert len(chats.get_history(chat.id)) == 2


def test_developer_supplied_chat_id():
  chats, manager, _ = _make_chats([_response('hi')])
  chat = chats.create(model='gemini-2.5-pro', chat_id='ticket-1234')
  chat.send_message('hello')
  assert manager.flush(timeout=5.0)
  assert chat.id == 'ticket-1234'
  assert len(chats.get_history('ticket-1234')) == 2


def test_chat_without_persistence_unaffected():
  chats = Chats(modules=_FakeModels([_response('plain')]))
  chat = chats.create(model='gemini-2.5-pro')
  chat.send_message('hello')
  assert chat.id is None
  assert len(chat.get_history()) == 2


async def test_async_chat_persists_and_resumes():
  store = InMemoryChatHistoryStore()
  manager = ChatHistoryManager(ChatHistoryConfig(store=store))
  chats = AsyncChats(
      modules=_FakeAsyncModels([_response('hi!'), _response('again')]),
      history_manager=manager,
  )
  chat = chats.create(model='gemini-2.5-pro', user_id='u1')
  await chat.send_message('hello')
  assert manager.flush(timeout=5.0)

  saved = await chats.get_history(chat.id)
  assert _dump(saved) == _dump(chat.get_history())
  assert [c.role for c in saved] == ['user', 'model']

  resumed = await chats.resume(chat.id)
  assert _dump(resumed.get_history()) == _dump(chat.get_history())
  await resumed.send_message('back')
  assert manager.flush(timeout=5.0)
  assert len(await chats.get_history(chat.id)) == 4

  listed = await chats.list(user_id='u1')
  assert [m.chat_id for m in listed] == [chat.id]
  await chats.delete(chat.id)
  with pytest.raises(ChatNotFoundError):
    await chats.get_history(chat.id)


async def test_async_streaming_persists():
  store = InMemoryChatHistoryStore()
  manager = ChatHistoryManager(ChatHistoryConfig(store=store))
  chunks = [
      _response('part one ', finish_reason=None),
      _response('part two', finish_reason='STOP'),
  ]
  chats = AsyncChats(
      modules=_FakeAsyncModels([chunks]), history_manager=manager
  )
  chat = chats.create(model='gemini-2.5-pro')
  consumed = []
  async for chunk in await chat.send_message_stream('go'):
    consumed.append(chunk)
  assert len(consumed) == 2
  assert manager.flush(timeout=5.0)
  saved = await chats.get_history(chat.id)
  assert _dump(saved) == _dump(chat.get_history())
