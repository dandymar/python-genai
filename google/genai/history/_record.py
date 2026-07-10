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

"""Vendor-neutral serialization of conversation turns.

A ``TurnRecord`` is the stored form of one ``types.Content``. Parts with a
clean vendor-neutral mapping (text, function calls/responses, file
references, small inline blobs) are stored as typed part records; everything
else round-trips losslessly through a ``vendor_ext`` part that carries the
raw Gemini part dump. ``schema_version`` is the forward-compatibility
contract for readers outside this SDK (including cross-language ports).
"""

import base64
import hashlib
import json
from typing import Any, Optional

from pydantic import BaseModel, Field

from .. import types

SCHEMA_VERSION = 1
VENDOR_GEMINI = 'gemini'

# Inline blobs above this raw size are not stored inline (Bigtable cells
# should stay well under ~10 MB; large media belongs in GCS by reference).
INLINE_BYTES_LIMIT = 1_000_000

_PLACEHOLDER_URI_SCHEME = 'genai-history-omitted'


class TurnRecord(BaseModel):
  """The stored, vendor-neutral form of a single conversation turn."""

  schema_version: int = SCHEMA_VERSION
  vendor: str = VENDOR_GEMINI
  role: Optional[str] = None
  parts: list[dict[str, Any]] = Field(default_factory=list)
  vendor_metadata: dict[str, Any] = Field(default_factory=dict)

  def to_json_bytes(self) -> bytes:
    return self.model_dump_json(exclude_none=True).encode('utf-8')

  @classmethod
  def from_json_bytes(cls, data: bytes) -> 'TurnRecord':
    return cls.model_validate(json.loads(data.decode('utf-8')))


def _part_to_record(part: types.Part) -> dict[str, Any]:
  """Maps one Gemini part to its stored form."""
  dump = part.model_dump(mode='json', exclude_none=True)
  keys = set(dump)

  if keys == {'text'}:
    return {'type': 'text', 'text': dump['text']}

  if keys == {'function_call'}:
    return {'type': 'function_call', 'function_call': dump['function_call']}

  if keys == {'function_response'}:
    return {
        'type': 'function_response',
        'function_response': dump['function_response'],
    }

  if keys == {'file_data'}:
    file_data = dump['file_data']
    return {
        'type': 'blob_ref',
        'uri': file_data.get('file_uri'),
        'mime_type': file_data.get('mime_type'),
        'file_data': file_data,
    }

  if keys == {'inline_data'}:
    inline = dump['inline_data']
    data_b64 = inline.get('data', '')
    raw = base64.b64decode(data_b64) if data_b64 else b''
    if len(raw) > INLINE_BYTES_LIMIT:
      # Oversized inline media is replaced with a typed marker rather than
      # silently truncated; GCS offload via blob_bucket is the follow-up.
      return {
          'type': 'blob_placeholder',
          'mime_type': inline.get('mime_type'),
          'byte_len': len(raw),
          'sha256': hashlib.sha256(raw).hexdigest(),
      }
    return {
        'type': 'inline',
        'mime_type': inline.get('mime_type'),
        'inline_data': inline,
    }

  # No clean vendor-neutral mapping (thoughts, executable code, multi-field
  # parts, ...): keep the raw dump so the same vendor round-trips exactly.
  return {'type': 'vendor_ext', 'vendor': VENDOR_GEMINI, 'payload': dump}


def _record_to_part(record: dict[str, Any]) -> types.Part:
  """Reconstructs a Gemini part from its stored form."""
  part_type = record.get('type')

  if part_type == 'text':
    return types.Part.model_validate({'text': record['text']})
  if part_type == 'function_call':
    return types.Part.model_validate({
        'function_call': record['function_call']
    })
  if part_type == 'function_response':
    return types.Part.model_validate({
        'function_response': record['function_response']
    })
  if part_type == 'blob_ref':
    file_data = record.get('file_data') or {
        'file_uri': record.get('uri'),
        'mime_type': record.get('mime_type'),
    }
    return types.Part.model_validate({'file_data': file_data})
  if part_type == 'inline':
    return types.Part.model_validate({'inline_data': record['inline_data']})
  if part_type == 'blob_placeholder':
    return types.Part.model_validate({
        'file_data': {
            'file_uri': (
                f'{_PLACEHOLDER_URI_SCHEME}://sha256/{record.get("sha256")}'
            ),
            'mime_type': record.get('mime_type'),
        }
    })
  if part_type == 'vendor_ext':
    if record.get('vendor') != VENDOR_GEMINI:
      raise ValueError(
          'Cannot reconstruct a Gemini part from vendor_ext payload of'
          f' vendor {record.get("vendor")!r}.'
      )
    return types.Part.model_validate(record['payload'])

  raise ValueError(f'Unknown stored part type: {part_type!r}')


def content_to_record(
    content: types.Content, *, is_valid: bool = True
) -> TurnRecord:
  """Serializes a ``types.Content`` into a ``TurnRecord``."""
  parts = [_part_to_record(part) for part in content.parts or []]
  return TurnRecord(
      role=content.role,
      parts=parts,
      vendor_metadata={'is_valid': is_valid},
  )


def record_to_content(record: TurnRecord) -> types.Content:
  """Reconstructs a ``types.Content`` from a ``TurnRecord``."""
  if record.schema_version > SCHEMA_VERSION:
    raise ValueError(
        f'Stored record has schema_version {record.schema_version}, newer'
        f' than this SDK supports ({SCHEMA_VERSION}). Upgrade google-genai.'
    )
  return types.Content(
      role=record.role,
      parts=[_record_to_part(part) for part in record.parts],
  )
