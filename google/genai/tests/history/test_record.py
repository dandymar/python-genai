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

"""Round-trip tests for the vendor-neutral turn record."""

import pytest

from ... import types
from ...history import _record


def _round_trip(content: types.Content) -> types.Content:
  record = _record.content_to_record(content)
  # Through the stored byte form, as the store would.
  restored_record = _record.TurnRecord.from_json_bytes(record.to_json_bytes())
  return _record.record_to_content(restored_record)


def test_text_round_trip():
  content = types.Content(role='user', parts=[types.Part(text='hello')])
  assert _round_trip(content) == content
  record = _record.content_to_record(content)
  assert record.parts[0]['type'] == 'text'


def test_multi_part_text_round_trip():
  content = types.Content(
      role='model',
      parts=[types.Part(text='one'), types.Part(text='two')],
  )
  assert _round_trip(content) == content


def test_function_call_round_trip():
  content = types.Content(
      role='model',
      parts=[
          types.Part(
              function_call=types.FunctionCall(
                  name='get_weather', args={'city': 'Kirkland', 'days': 3}
              )
          )
      ],
  )
  assert _round_trip(content) == content
  record = _record.content_to_record(content)
  assert record.parts[0]['type'] == 'function_call'


def test_function_response_round_trip():
  content = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='get_weather', response={'temp_f': 55, 'rain': True}
              )
          )
      ],
  )
  assert _round_trip(content) == content
  record = _record.content_to_record(content)
  assert record.parts[0]['type'] == 'function_response'


def test_file_data_round_trip_as_blob_ref():
  content = types.Content(
      role='user',
      parts=[
          types.Part(
              file_data=types.FileData(
                  file_uri='gs://bucket/cat.png', mime_type='image/png'
              )
          )
      ],
  )
  assert _round_trip(content) == content
  record = _record.content_to_record(content)
  assert record.parts[0]['type'] == 'blob_ref'
  # Cross-vendor readers get the uri without knowing Gemini's field names.
  assert record.parts[0]['uri'] == 'gs://bucket/cat.png'


def test_small_inline_data_round_trip():
  content = types.Content(
      role='user',
      parts=[
          types.Part(
              inline_data=types.Blob(data=b'tiny-bytes', mime_type='image/png')
          )
      ],
  )
  restored = _round_trip(content)
  assert restored.parts[0].inline_data.data == b'tiny-bytes'
  assert restored.parts[0].inline_data.mime_type == 'image/png'


def test_oversized_inline_data_becomes_placeholder():
  big = b'x' * (_record.INLINE_BYTES_LIMIT + 1)
  content = types.Content(
      role='user',
      parts=[types.Part(inline_data=types.Blob(data=big, mime_type='video/mp4'))],
  )
  record = _record.content_to_record(content)
  part = record.parts[0]
  assert part['type'] == 'blob_placeholder'
  assert part['byte_len'] == len(big)
  assert part['mime_type'] == 'video/mp4'
  restored = _record.record_to_content(record)
  assert restored.parts[0].file_data.file_uri.startswith(
      'genai-history-omitted://sha256/'
  )


def test_thought_part_round_trips_via_vendor_ext():
  content = types.Content(
      role='model', parts=[types.Part(text='thinking...', thought=True)]
  )
  record = _record.content_to_record(content)
  assert record.parts[0]['type'] == 'vendor_ext'
  assert _record.record_to_content(record) == content


def test_executable_code_round_trips_via_vendor_ext():
  content = types.Content(
      role='model',
      parts=[
          types.Part(
              executable_code=types.ExecutableCode(
                  code='print(1)', language='PYTHON'
              )
          )
      ],
  )
  record = _record.content_to_record(content)
  assert record.parts[0]['type'] == 'vendor_ext'
  assert _round_trip(content) == content


def test_empty_model_content_round_trip():
  # The chat appends an empty model turn when the model returns nothing.
  content = types.Content(role='model', parts=[])
  assert _round_trip(content) == content


def test_is_valid_flag_stored():
  content = types.Content(role='model', parts=[types.Part(text='x')])
  record = _record.content_to_record(content, is_valid=False)
  assert record.vendor_metadata['is_valid'] is False


def test_newer_schema_version_rejected():
  record = _record.TurnRecord(
      schema_version=_record.SCHEMA_VERSION + 1, role='user', parts=[]
  )
  with pytest.raises(ValueError, match='schema_version'):
    _record.record_to_content(record)


def test_foreign_vendor_ext_rejected():
  record = _record.TurnRecord(
      role='assistant',
      parts=[{'type': 'vendor_ext', 'vendor': 'acme', 'payload': {}}],
  )
  with pytest.raises(ValueError, match='vendor'):
    _record.record_to_content(record)
